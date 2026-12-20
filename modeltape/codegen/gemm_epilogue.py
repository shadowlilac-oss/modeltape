"""Composable SM121A codegen-pluggable block-scaled GEMM epilogue functors & Split-K reducers.

Lowers ANY pointwise `expr_ir` DAG (`SubOp`s) into a zero-spill `EpiFunctor` compiled directly into
`mt_gemm_blockscaled_impl<MODE, TILE_M, USE_TMA_EPI, false, EpiFunctor, EpiParams>`:
  - Unary / scalar / `row1d` bias/scale epilogues (e.g. `+ bias`, logit softcap `c * tanh(y / c)`,
    activations, clamps) preserve full `UTMASTG.2D` TMA stores (`USE_TMA_EPI = true`) in FP32!
  - Multi-input `[M, N]` residual / skip / gate epilogues (e.g. `0.7*x0 + 0.3*x1 + y + bias`)
    use 128-bit coalesced `ld_global_128_ef` + `st_global_128_na_hint` in warp-private SMEM.
  - Parallel Split-K shapes reuse the pre-compiled FP32 Split-K GEMM and fuse the epilogue into a
    dedicated 2D coalesced `mt_splitk_reduce_epi_<hash>` kernel.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from modeltape.codegen.elemwise.expr_ir import cuda_ptr_type, emit_pointwise_fwd
from modeltape.ir.passes.fuse_elemwise import SubOp


@dataclass(frozen=True)
class GemmEpilogueSpec:
    """Architecture-agnostic descriptor for a fused block-scaled GEMM pointwise epilogue."""

    sub_ops: tuple[SubOp, ...]
    gemm_slot: int
    out_slot: int
    extra_slots: tuple[int, ...]
    extra_kinds: tuple[str, ...]
    extra_dtypes: tuple[str, ...]

    @property
    def needs_stg_coalesced(self) -> bool:
        return any(k == "full" for k in self.extra_kinds)

    def sig_hash(self) -> str:
        sig = (
            f"gepi_v1_g{self.gemm_slot}_o{self.out_slot}_"
            + "_".join(f"{s}:{k}:{dt}" for s, k, dt in zip(self.extra_slots, self.extra_kinds, self.extra_dtypes))
            + "_"
            + "_".join(f"{op.op.name}{op.in_slots}{sorted(op.attrs.items())}" for op in self.sub_ops)
        )
        return hashlib.sha256(sig.encode()).hexdigest()[:10]


@dataclass(frozen=True)
class GeneratedGemmEpilogue:
    kname: str
    cuda_source: str
    use_tma_epi: bool


def _emit_epi_structs(spec: GemmEpilogueSpec, tag: str) -> tuple[str, str, str]:
    """Emit (params_struct_and_functor_code, kernel_extra_params, params_ctor_args)."""
    extra_slots = spec.extra_slots
    extra_kinds = spec.extra_kinds
    extra_dtypes = spec.extra_dtypes
    needs_stg = spec.needs_stg_coalesced

    if extra_slots:
        struct_fields = "\n".join(
            f"    {cuda_ptr_type(dt, True)} in{s};" for s, dt in zip(extra_slots, extra_dtypes)
        )
        kernel_extra_params = "".join(
            f",\n    {cuda_ptr_type(dt, True)} epi_in{s}" for s, dt in zip(extra_slots, extra_dtypes)
        )
        ctor_args = ", ".join(f"epi_in{s}" for s in extra_slots)
    else:
        struct_fields = "    int _dummy;"
        kernel_extra_params = ""
        ctor_args = "0"

    eval_args = ", ".join([f"float v{spec.gemm_slot}"] + [f"float v{s}" for s in extra_slots])
    eval_body = "\n".join(f"        {emit_pointwise_fwd(op, 0)}" for op in spec.sub_ops)

    # 1. apply_pair (for !NEEDS_STG_COALESCED: unary / scalar / row1d, preserves UTMASTG.2D in FP32!)
    if not needs_stg:
        pair_loads: list[str] = []
        a0_args = ["v0"]
        a1_args = ["v1"]
        for s, kd, dt in zip(extra_slots, extra_kinds, extra_dtypes):
            if kd == "scalar":
                ex = f"p.in{s}[0]" if dt == "f32" else f"__bfloat162float(p.in{s}[0])"
                pair_loads.append(f"        float e{s} = {ex};")
                a0_args.append(f"e{s}")
                a1_args.append(f"e{s}")
            else:  # row1d
                if dt == "bf16":
                    pair_loads.append(
                        f"        float e{s}_0 = 0.0f, e{s}_1 = 0.0f;\n"
                        f"        if (c + 1 < N && ((c & 1) == 0)) {{\n"
                        f"            bf16x2_to_f32x2(*reinterpret_cast<const uint32_t*>(p.in{s} + c), e{s}_0, e{s}_1);\n"
                        f"        }} else {{\n"
                        f"            if (c < N) e{s}_0 = __bfloat162float(p.in{s}[c]);\n"
                        f"            if (c + 1 < N) e{s}_1 = __bfloat162float(p.in{s}[c + 1]);\n"
                        f"        }}"
                    )
                else:
                    pair_loads.append(
                        f"        float e{s}_0 = (c < N) ? p.in{s}[c] : 0.0f;\n"
                        f"        float e{s}_1 = (c + 1 < N) ? p.in{s}[c + 1] : 0.0f;"
                    )
                a0_args.append(f"e{s}_0")
                a1_args.append(f"e{s}_1")
        apply_pair_body = (
            "\n".join(pair_loads)
            + ( "\n" if pair_loads else "" )
            + f"        v0 = eval_one({', '.join(a0_args)});\n"
            + f"        v1 = eval_one({', '.join(a1_args)});"
        )
        apply_stg8_body = "        (void)q0; (void)q1; (void)q2; (void)q3; (void)g_row; (void)g_col; (void)M; (void)N; (void)p;"
        apply_scalar_body = "        (void)g_row; (void)g_col; (void)M; (void)N; (void)p;\n        return v;"
    else:
        apply_pair_body = "        (void)v0; (void)v1; (void)r; (void)c; (void)M; (void)N; (void)p;"
        stg_loads: list[str] = []
        for s, kd, dt in zip(extra_slots, extra_kinds, extra_dtypes):
            if kd == "scalar":
                ex = f"p.in{s}[0]" if dt == "f32" else f"__bfloat162float(p.in{s}[0])"
                stg_loads.append(f"        float sc_{s} = {ex};")
            else:
                ptr_expr = f"(p.in{s} + g_col)" if kd == "row1d" else f"(p.in{s} + static_cast<int64_t>(g_row) * N + g_col)"
                if dt == "bf16":
                    stg_loads.append(
                        f"        const __nv_bfloat16* _p{s} = {ptr_expr};\n"
                        f"        u32x4 pk_{s};\n"
                        f"        if ((reinterpret_cast<uintptr_t>(_p{s}) & 15u) == 0u) {{\n"
                        f"            pk_{s} = ld_global_128_ef(_p{s});\n"
                        f"        }} else {{\n"
                        f"            const uint16_t* _u{s} = reinterpret_cast<const uint16_t*>(_p{s});\n"
                        f"            pk_{s}.x0 = (uint32_t)_u{s}[0] | ((uint32_t)_u{s}[1] << 16);\n"
                        f"            pk_{s}.x1 = (uint32_t)_u{s}[2] | ((uint32_t)_u{s}[3] << 16);\n"
                        f"            pk_{s}.x2 = (uint32_t)_u{s}[4] | ((uint32_t)_u{s}[5] << 16);\n"
                        f"            pk_{s}.x3 = (uint32_t)_u{s}[6] | ((uint32_t)_u{s}[7] << 16);\n"
                        f"        }}"
                    )
                else:
                    stg_loads.append(
                        f"        const float* _p{s} = {ptr_expr};\n"
                        f"        float fl_{s}[8];\n"
                        f"        if ((reinterpret_cast<uintptr_t>(_p{s}) & 15u) == 0u) {{\n"
                        f"            u32x4 _a{s} = ld_global_128_ef(_p{s});\n"
                        f"            u32x4 _b{s} = ld_global_128_ef(_p{s} + 4);\n"
                        f"            fl_{s}[0] = __uint_as_float(_a{s}.x0); fl_{s}[1] = __uint_as_float(_a{s}.x1);\n"
                        f"            fl_{s}[2] = __uint_as_float(_a{s}.x2); fl_{s}[3] = __uint_as_float(_a{s}.x3);\n"
                        f"            fl_{s}[4] = __uint_as_float(_b{s}.x0); fl_{s}[5] = __uint_as_float(_b{s}.x1);\n"
                        f"            fl_{s}[6] = __uint_as_float(_b{s}.x2); fl_{s}[7] = __uint_as_float(_b{s}.x3);\n"
                        f"        }} else {{\n"
                        f"            #pragma unroll\n"
                        f"            for (int _j = 0; _j < 8; ++_j) fl_{s}[_j] = _p{s}[_j];\n"
                        f"        }}"
                    )

        pair_blocks: list[str] = []
        for idx in range(4):
            fld = f"x{idx}"
            i0, i1 = 2 * idx, 2 * idx + 1
            unp: list[str] = [f"            float _a, _b; bf16x2_to_f32x2(q{idx}, _a, _b);"]
            aa = ["_a"]
            ab = ["_b"]
            for s, kd, dt in zip(extra_slots, extra_kinds, extra_dtypes):
                if kd == "scalar":
                    aa.append(f"sc_{s}")
                    ab.append(f"sc_{s}")
                elif dt == "bf16":
                    unp.append(f"            float e{s}_0, e{s}_1; bf16x2_to_f32x2(pk_{s}.{fld}, e{s}_0, e{s}_1);")
                    aa.append(f"e{s}_0")
                    ab.append(f"e{s}_1")
                else:
                    aa.append(f"fl_{s}[{i0}]")
                    ab.append(f"fl_{s}[{i1}]")
            unp.append(f"            _a = eval_one({', '.join(aa)});")
            unp.append(f"            _b = eval_one({', '.join(ab)});")
            unp.append(f"            q{idx} = f32x2_to_bf16x2(_a, _b);")
            pair_blocks.append("        {\n" + "\n".join(unp) + "\n        }")
        apply_stg8_body = "(void)M;\n" + "\n".join(stg_loads) + "\n" + "\n".join(pair_blocks)

        sc_loads: list[str] = []
        sc_args = ["v"]
        for s, kd, dt in zip(extra_slots, extra_kinds, extra_dtypes):
            if kd == "scalar":
                ex = f"p.in{s}[0]" if dt == "f32" else f"__bfloat162float(p.in{s}[0])"
            elif kd == "row1d":
                ex = f"p.in{s}[g_col]" if dt == "f32" else f"__bfloat162float(p.in{s}[g_col])"
            else:
                idx_e = "static_cast<int64_t>(g_row) * N + g_col"
                ex = f"p.in{s}[{idx_e}]" if dt == "f32" else f"__bfloat162float(p.in{s}[{idx_e}])"
            sc_loads.append(f"        float e{s} = {ex};")
            sc_args.append(f"e{s}")
        apply_scalar_body = (
            "        (void)M;\n"
            + "\n".join(sc_loads)
            + ("\n" if sc_loads else "")
            + f"        return eval_one({', '.join(sc_args)});"
        )

    code = f"""struct EpiParams_{tag} {{
{struct_fields}
}};

struct EpiFunctor_{tag} {{
    static constexpr bool IS_IDENTITY = false;
    static constexpr bool NEEDS_STG_COALESCED = {'true' if needs_stg else 'false'};

    __device__ __forceinline__ static float eval_one({eval_args}) {{
{eval_body}
        return v{spec.out_slot};
    }}

    __device__ __forceinline__ static void apply_pair(
        float& v0, float& v1, int r, int c, int M, int N, const EpiParams_{tag}& p
    ) {{
        (void)r; (void)M;
{apply_pair_body}
    }}

    __device__ __forceinline__ static void apply_stg8(
        uint32_t& q0, uint32_t& q1, uint32_t& q2, uint32_t& q3,
        int g_row, int g_col, int M, int N, const EpiParams_{tag}& p
    ) {{
{apply_stg8_body}
    }}

    __device__ __forceinline__ static float apply_scalar(
        float v, int g_row, int g_col, int M, int N, const EpiParams_{tag}& p
    ) {{
{apply_scalar_body}
    }}
}};
"""
    return code, kernel_extra_params, ctor_args


def generate_gemm_epilogue_kernel(
    spec: GemmEpilogueSpec,
    mode: int,
    tile_m: int,
    use_tma_epi: bool,
) -> GeneratedGemmEpilogue:
    """Emit a single-variant 0-spill persistent block-scaled GEMM kernel with fused epilogue."""
    actual_tma = bool(use_tma_epi and (not spec.needs_stg_coalesced))
    h = spec.sig_hash()
    tma_str = "tma" if actual_tma else "stg"
    tag = f"{h}_m{mode}_tm{tile_m}_{tma_str}"
    kname = f"mt_gemm_epi_{tag}"
    epi_structs, kernel_extra_params, ctor_args = _emit_epi_structs(spec, tag)

    src = f"""#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
#include "common/ptx/ptx_math.cuh"
#include "gemm/gemm_blockscaled_template.cuh"

{epi_structs}

extern "C" __global__ __launch_bounds__(384, 1) void {kname}(
    const __grid_constant__ PtxTensorMap tmap_a,
    const __grid_constant__ PtxTensorMap tmap_b,
    const __grid_constant__ PtxTensorMap tmap_c,
    const uint8_t* __restrict__ gSFA,
    const uint8_t* __restrict__ gSFB,
    const uint32_t* __restrict__ gE,
    __nv_bfloat16* __restrict__ gC,
    const float* __restrict__ sA_pair,
    const float* __restrict__ sB_pair,
    float outer_scale_const,
    int M, int N, int num_k_tiles,
    int k_start, int k_end,
    int num_m_tiles, int num_n_tiles, int total_tiles,
    int swz_grp, int sweep_m, int pol_flags, int accum_c{kernel_extra_params}
) {{
    EpiParams_{tag} epi_params{{{ctor_args}}};
    mt_gemm_blockscaled_impl<{mode}, {tile_m}, {'true' if actual_tma else 'false'}, false, EpiFunctor_{tag}, EpiParams_{tag}>(
        &tmap_a, &tmap_b, &tmap_c, gSFA, gSFB, gE, gC, sA_pair, sB_pair, outer_scale_const,
        M, N, num_k_tiles, k_start, k_end, num_m_tiles, num_n_tiles, total_tiles,
        swz_grp, sweep_m, pol_flags, accum_c, nullptr, epi_params
    );
}}
"""
    return GeneratedGemmEpilogue(kname=kname, cuda_source=src, use_tma_epi=actual_tma)


def generate_splitk_epilogue_reducer(spec: GemmEpilogueSpec) -> tuple[str, str]:
    """Emit companion 2D coalesced FP32 Split-K reducer + fused epilogue -> BF16 kernel."""
    h = spec.sig_hash()
    kname = f"mt_splitk_reduce_epi_{h}"
    extra_slots = spec.extra_slots
    extra_kinds = spec.extra_kinds
    extra_dtypes = spec.extra_dtypes

    kernel_extra_params = "".join(
        f",\n    {cuda_ptr_type(dt, True)} epi_in{s}" for s, dt in zip(extra_slots, extra_dtypes)
    )
    eval_args = ", ".join([f"float v{spec.gemm_slot}"] + [f"float v{s}" for s in extra_slots])
    eval_body = "\n".join(f"    {emit_pointwise_fwd(op, 0)}" for op in spec.sub_ops)

    def _load_extra_scalar(c_expr: str, pos_expr: str, indent: str) -> tuple[list[str], list[str]]:
        lines: list[str] = []
        args: list[str] = []
        for s, kd, dt in zip(extra_slots, extra_kinds, extra_dtypes):
            if kd == "scalar":
                ex = f"epi_in{s}[0]" if dt == "f32" else f"__bfloat162float(epi_in{s}[0])"
            elif kd == "row1d":
                ex = f"epi_in{s}[{c_expr}]" if dt == "f32" else f"__bfloat162float(epi_in{s}[{c_expr}])"
            else:
                ex = f"epi_in{s}[{pos_expr}]" if dt == "f32" else f"__bfloat162float(epi_in{s}[{pos_expr}])"
            lines.append(f"{indent}float _e{s} = {ex};")
            args.append(f"_e{s}")
        return lines, args

    v_lines: list[str] = []
    for j in range(4):
        ls, a_list = _load_extra_scalar(f"g_col0 + {j}", f"row_off + g_col0 + {j}", "        ")
        v_lines.append("        {")
        v_lines.extend("    " + ln for ln in ls)
        v_lines.append(f"            s[{j}] = _epi_eval_{h}({', '.join([f's[{j}]'] + a_list)});")
        v_lines.append("        }")

    sc_ls, sc_a = _load_extra_scalar("c", "row_off + c", "            ")

    src = f"""#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_barrier.cuh"
#include "common/ptx/ptx_quant.cuh"

__device__ __forceinline__ float _epi_eval_{h}({eval_args}) {{
{eval_body}
    return v{spec.out_slot};
}}

extern "C" __global__ void {kname}(
    const float* __restrict__ partials,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int split_k{kernel_extra_params}
) {{
    ptx_pdl_wait();
    int g_row = static_cast<int>(blockIdx.x);
    if (g_row >= M) {{ ptx_pdl_launch_dependents(); return; }}
    int g_col0 = (static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x)) * 4;
    if (g_col0 >= N) {{ ptx_pdl_launch_dependents(); return; }}
    int64_t MN = static_cast<int64_t>(M) * static_cast<int64_t>(N);
    int64_t row_off = static_cast<int64_t>(g_row) * static_cast<int64_t>(N);

    if (g_col0 + 3 < N && ((N & 3) == 0)) {{
        int64_t pos0 = row_off + g_col0;
        float s[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
        for (int k = 0; k < split_k; ++k) {{
            float4 v = *reinterpret_cast<const float4*>(partials + static_cast<int64_t>(k) * MN + pos0);
            s[0] += v.x; s[1] += v.y; s[2] += v.z; s[3] += v.w;
        }}
{chr(10).join(v_lines)}
        uint2 dst_v;
        dst_v.x = f32x2_to_bf16x2(s[0], s[1]);
        dst_v.y = f32x2_to_bf16x2(s[2], s[3]);
        *reinterpret_cast<uint2*>(out + pos0) = dst_v;
    }} else {{
        for (int j = 0; j < 4; ++j) {{
            int c = g_col0 + j;
            if (c >= N) break;
            int64_t pos = row_off + c;
            float s = 0.0f;
            for (int k = 0; k < split_k; ++k) s += partials[static_cast<int64_t>(k) * MN + pos];
{chr(10).join(sc_ls)}
            out[pos] = __float2bfloat16(_epi_eval_{h}({', '.join(['s'] + sc_a)}));
        }}
    }}
    ptx_pdl_launch_dependents();
}}
"""
    return kname, src
