"""Backward 2D 128x128 dual-dy QuantSink CUDA codegen for FUSED_ELEMWISE_BWD / BWD_LAYERNORM / BWD_RMSNORM."""

from __future__ import annotations

from typing import Sequence

from modeltape.codegen.elemwise.emit_bwd import build_bwd_input_metadata
from modeltape.codegen.elemwise.emit_bwd_row import BwdSpec, _build_rn_bwd_bodies
from modeltape.codegen.elemwise.emit_quant_sink.common import (
    _QUANT_EW_HEADER,
    GeneratedQuantSinkKernel,
    _hash_sig,
    _synth_norm_sub_ops,
    build_bwd_extra_grad_snippets,
    build_bwd_pair_chunks,
    build_hoisted_input_loads,
)
from modeltape.codegen.elemwise.expr_ir import (
    cuda_load_scalar_expr,
    cuda_ptr_type,
    dy_unpack,
    dy_vec_decl,
    emit_dot_pairs,
    emit_sq_pairs,
    emit_two_lane_eval,
    f32_lit,
    unpack_pair_lines,
    vec_load_decl,
)
from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind


def _emit_bwd_stats_kernel(
    kname: str,
    spec: BwdSpec,
    is_ln: bool,
    eps: float,
    rn_x: str,
    pre_fwd_lines: list[str],
    dot_body: list[str],
    full_bwd_body: list[str],
) -> str:
    """Emit persistent-CTA backward stats + 1D weight-grad kernel for row-reduce FUSED_ELEMWISE_BWD / BWD_LAYERNORM."""
    all_in_idx = spec.all_in_idx
    n_1d = len(spec.row1d_grads)
    smem_decl = "    extern __shared__ __align__(16) float s_g1d[];" if n_1d > 0 else ""
    smem_zero = (
        f"""    if (use_smem_dw) {{
        for (int i = tid; i < {n_1d} * D; i += 256) s_g1d[i] = 0.0f;
        __syncthreads();
    }}"""
        if n_1d > 0
        else ""
    )
    tma_flush = (
        "    if (use_smem_dw) {\n"
        + "\n".join(
            f"        ew_tma_reduce_add_f32_cta(grad_{k}, s_g1d + {si} * D, (uint32_t)D * sizeof(float));"
            for si, k in enumerate(spec.row1d_grads)
        )
        + "\n    }"
        if n_1d > 0
        else ""
    )
    out_1d_params = "".join(f", float* __restrict__ grad_{k}" for k in spec.row1d_grads)
    stat_params = (
        ", float* __restrict__ out_rstd, float* __restrict__ out_mdot"
        + (", float* __restrict__ out_mu, float* __restrict__ out_mgw" if is_ln else "")
    )

    gen_sq_loads = "\n".join(
        vec_load_decl(i, spec.in_dtypes[i], spec.in_kinds[i], "pos0", "c0", "            ") for i in all_in_idx
    )
    gen_sq_pairs = emit_sq_pairs(
        all_in_idx, spec.in_dtypes, spec.in_kinds, pre_fwd_lines, rn_x, "            ", is_ln=is_ln
    )
    gen_dot_loads = "\n".join(
        [dy_vec_decl(spec.dy_dtype, "pos0", "            ")]
        + [vec_load_decl(i, spec.in_dtypes[i], spec.in_kinds[i], "pos0", "c0", "            ") for i in all_in_idx]
    )
    gen_dot_pairs = emit_dot_pairs(
        all_in_idx, spec.in_dtypes, spec.in_kinds, spec.dy_dtype, dot_body, "            ", is_ln=is_ln
    )

    sc_loads = "\n".join(
        f"            float v{i} = {cuda_load_scalar_expr(i, spec.in_dtypes[i], spec.in_kinds[i])};"
        for i in all_in_idx
    )
    sc_pre = "\n".join("            " + ln for ln in pre_fwd_lines)
    sc_dot = "\n".join([f"            float _dy_v = {spec.dy_scalar_load};"] + ["            " + ln for ln in dot_body])
    s1_d = "        float s1 = 0.0f;\n" if is_ln else ""
    sc_s1 = f"            s1 += {rn_x};\n" if is_ln else ""
    stat_red = (
        f"        float mu = block_reduce_sum_256(s1) / (float)D;\n"
        f"        sq = block_reduce_sum_256(sq);\n"
        f"        float rstd = fast_rsqrt_f32(fmaxf(sq / (float)D - mu * mu, 0.0f) + {f32_lit(eps)});"
        if is_ln
        else f"        sq = block_reduce_sum_256(sq);\n        float rstd = fast_rsqrt_f32(sq / (float)D + {f32_lit(eps)});"
    )
    dgw_d = "        float dot_gw = 0.0f;\n" if is_ln else ""
    sc_dgw = "            dot_gw += _gw_term;\n" if is_ln else ""
    dgw_r = "        float mean_gw = block_reduce_sum_256(dot_gw) / (float)D;\n" if is_ln else ""
    stat_write = (
        "        if (tid == 0) { out_rstd[row] = rstd; out_mdot[row] = mean_dot; out_mu[row] = mu; out_mgw[row] = mean_gw; }"
        if is_ln
        else "        if (tid == 0) { out_rstd[row] = rstd; out_mdot[row] = mean_dot; }"
    )

    # Optional Pass 3 ONLY when there are row1d_grads to accumulate (dw, db, bias grads)
    p3_block = _emit_bwd_stats_p3(spec, full_bwd_body, sc_loads) if n_1d > 0 else ""

    return f"""{_QUANT_EW_HEADER}
extern "C" __global__ void {kname}({spec.in_params}{out_1d_params}{stat_params}, int64_t rows, int D, int use_smem_dw) {{
    ptx_pdl_wait();
{smem_decl}
    int tid = threadIdx.x;
    int n_blk = D >> 4;
    int rem_start = n_blk << 4;
{smem_zero}
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {{
        int64_t row_off = row * (int64_t)D;
{s1_d}        float sq = 0.0f;
        for (int blk = tid; blk < n_blk; blk += 256) {{
            int c0 = blk << 4;
            int64_t pos0 = row_off + c0;
{gen_sq_loads}
{chr(10).join(gen_sq_pairs)}
        }}
        for (int c = rem_start + tid; c < D; c += 256) {{
            int64_t pos = row_off + c;
{sc_loads}
{sc_pre}
{sc_s1}            sq = __fmaf_rn({rn_x}, {rn_x}, sq);
        }}
{stat_red}
{dgw_d}        float dot = 0.0f;
        for (int blk = tid; blk < n_blk; blk += 256) {{
            int c0 = blk << 4;
            int64_t pos0 = row_off + c0;
{gen_dot_loads}
{chr(10).join(gen_dot_pairs)}
        }}
        for (int c = rem_start + tid; c < D; c += 256) {{
            int64_t pos = row_off + c;
{sc_loads}
{sc_dot}
{sc_dgw}            dot += _dot_term;
        }}
{dgw_r}        dot = block_reduce_sum_256(dot);
        float mean_dot = dot / (float)D;
{stat_write}
{p3_block}
        __syncthreads();
    }}
{tma_flush}
    ptx_pdl_launch_dependents();
}}
"""


def _emit_bwd_stats_p3(spec: BwdSpec, full_bwd_body: list[str], sc_loads: str) -> str:
    """Emit Pass 3 of backward stats kernel to accumulate 1D parameter gradients."""
    all_in_idx = spec.all_in_idx
    p3_lines: list[str] = [dy_vec_decl(spec.dy_dtype, "pos0", "            ")]
    for i in all_in_idx:
        p3_lines.append(vec_load_decl(i, spec.in_dtypes[i], spec.in_kinds[i], "pos0", "c0", "            "))
    for k in spec.row1d_grads:
        p3_lines.append(f"            float f_g1d_{k}[16];")
    for p in range(8):
        fld = f"x{p}"
        i0, i1 = 2 * p, 2 * p + 1
        p3_lines.append("            {")
        p3_lines.append(dy_unpack(spec.dy_dtype, fld, i0, i1, "                "))
        p3_lines.extend(unpack_pair_lines(all_in_idx, spec.in_dtypes, spec.in_kinds, fld, i0, i1, "                "))
        for k in spec.row1d_grads:
            p3_lines.append(f"                float _ga{k}, _gb{k};")
        caps = [(f"g{k}", f"_ga{k}", f"_gb{k}") for k in spec.row1d_grads]
        p3_lines.extend(
            emit_two_lane_eval(
                all_in_idx,
                full_bwd_body,
                caps,
                "                ",
                extra_a=["float _dy_v = _dya;"],
                extra_b=["float _dy_v = _dyb;"],
            )
        )
        for k in spec.row1d_grads:
            p3_lines.append(f"                f_g1d_{k}[{i0}] = _ga{k}; f_g1d_{k}[{i1}] = _gb{k};")
        p3_lines.append("            }")
    for si, k in enumerate(spec.row1d_grads):
        p3_lines.append(
            f"""            if (use_smem_dw) {{
                float* _sp = s_g1d + {si} * D + c0;
                #pragma unroll
                for (int _q = 0; _q < 16; ++_q) _sp[_q] += f_g1d_{k}[_q];
            }} else {{
                float* _gp = grad_{k} + c0;
                red_global_add_f32x4(_gp + 0,  f_g1d_{k}[0],  f_g1d_{k}[1],  f_g1d_{k}[2],  f_g1d_{k}[3]);
                red_global_add_f32x4(_gp + 4,  f_g1d_{k}[4],  f_g1d_{k}[5],  f_g1d_{k}[6],  f_g1d_{k}[7]);
                red_global_add_f32x4(_gp + 8,  f_g1d_{k}[8],  f_g1d_{k}[9],  f_g1d_{k}[10], f_g1d_{k}[11]);
                red_global_add_f32x4(_gp + 12, f_g1d_{k}[12], f_g1d_{k}[13], f_g1d_{k}[14], f_g1d_{k}[15]);
            }}"""
        )
    sc_p3 = "\n".join([f"            float _dy_v = {spec.dy_scalar_load};"] + ["            " + ln for ln in full_bwd_body])
    sc_1d_st = "\n".join(
        f"            if (use_smem_dw) s_g1d[{si} * D + c] += g{k}; else atomicAdd(&grad_{k}[c], g{k});"
        for si, k in enumerate(spec.row1d_grads)
    )
    return f"""        for (int blk = tid; blk < n_blk; blk += 256) {{
            int c0 = blk << 4;
            int64_t pos0 = row_off + c0;
{chr(10).join(p3_lines)}
        }}
        for (int c = rem_start + tid; c < D; c += 256) {{
            int64_t pos = row_off + c;
{sc_loads}
{sc_p3}
{sc_1d_st}
        }}"""


def _emit_bwd_dual_sink_pass(
    sinks: Sequence[tuple],
    spec: BwdSpec,
    full_bwd_body: list[str],
    bf16_full_grads: list[int],
    inline_1d: list[int],
    rn_row_load: str,
    vec_full_loads: str,
    sc_loads: str,
    sc_body: str,
) -> str:
    """Single-DRAM-read dual-SMEM path when len(sinks) == 2 (68 KB SMEM <= 99 KB, 1 CTA/SM)."""
    q_k0, dx_m0, dw_m0 = int(sinks[0][1]), int(sinks[0][3]), int(sinks[0][4])
    q_k1, dx_m1, dw_m1 = int(sinks[1][1]), int(sinks[1][3]), int(sinks[1][4])
    cap_ks = [q_k0, q_k1] + bf16_full_grads + inline_1d

    pair_chunks_2 = build_bwd_pair_chunks(
        spec.all_in_idx,
        spec.in_dtypes,
        spec.in_kinds,
        spec.dy_dtype,
        full_bwd_body,
        cap_ks,
        [("pk_q0", q_k0), ("pk_q1", q_k1)],
        bf16_full_grads,
        inline_1d,
        emit_extras=True,
    )
    extra_decls, extra_vec_stores, extra_sc_stores = build_bwd_extra_grad_snippets(
        bf16_full_grads, inline_1d, spec.in_dtypes
    )
    return f"""    uint16_t* sTile1 = sTile + 128 * 136;
    #pragma unroll 1
    for (int it = 0; it < 4; ++it) {{
        int r_loc = (tid >> 3) + it * 32;
        int g_row = r_blk * 128 + r_loc;
        uint32_t* st32_0 = reinterpret_cast<uint32_t*>(sTile  + r_loc * 136 + c_loc0);
        uint32_t* st32_1 = reinterpret_cast<uint32_t*>(sTile1 + r_loc * 136 + c_loc0);
{rn_row_load}        if (g_row < M && col16_ok) {{
            int64_t pos0 = static_cast<int64_t>(g_row) * K + g_col0;
{vec_full_loads}
            u32x8 pk_q0, pk_q1;
{extra_decls}
{chr(10).join(pair_chunks_2)}
            st32_0[0] = pk_q0.x0; st32_0[1] = pk_q0.x1; st32_0[2] = pk_q0.x2; st32_0[3] = pk_q0.x3;
            st32_0[4] = pk_q0.x4; st32_0[5] = pk_q0.x5; st32_0[6] = pk_q0.x6; st32_0[7] = pk_q0.x7;
            st32_1[0] = pk_q1.x0; st32_1[1] = pk_q1.x1; st32_1[2] = pk_q1.x2; st32_1[3] = pk_q1.x3;
            st32_1[4] = pk_q1.x4; st32_1[5] = pk_q1.x5; st32_1[6] = pk_q1.x6; st32_1[7] = pk_q1.x7;
{extra_vec_stores}
        }} else {{
            #pragma unroll
            for (int j = 0; j < 16; ++j) {{
                int c = g_col0 + j;
                if (g_row < M && c < K) {{
                    int64_t pos = static_cast<int64_t>(g_row) * K + c;
{sc_loads}
{sc_body}
                    sTile[r_loc * 136 + c_loc0 + j]  = ptx_f32_to_bf16_u16(g{q_k0});
                    sTile1[r_loc * 136 + c_loc0 + j] = ptx_f32_to_bf16_u16(g{q_k1});
{extra_sc_stores}
                }} else {{
                    sTile[r_loc * 136 + c_loc0 + j]  = 0u;
                    sTile1[r_loc * 136 + c_loc0 + j] = 0u;
                }}
            }}
        }}
    }}
    __syncthreads();
    dual_emit_dx_row<{dx_m0}, true>(sTile,  dx_q_0, dx_sf_0, nullptr, nullptr, mp_dx_0, kp_dx_0, tm_dx_0, r_blk, c_blk, seed_dx_0, step_t, nullptr);
    dual_emit_dw_col<{dw_m0}, true>(sTile,  dw_q_0, dw_sf_0, nullptr, nullptr, mp_dw_0, kp_dw_0, tm_dw_0, r_blk, c_blk, seed_dw_0, step_t);
    dual_emit_dx_row<{dx_m1}, true>(sTile1, dx_q_1, dx_sf_1, nullptr, nullptr, mp_dx_1, kp_dx_1, tm_dx_1, r_blk, c_blk, seed_dx_1, step_t, nullptr);
    dual_emit_dw_col<{dw_m1}, true>(sTile1, dw_q_1, dw_sf_1, nullptr, nullptr, mp_dw_1, kp_dw_1, tm_dw_1, r_blk, c_blk, seed_dw_1, step_t);"""


def _emit_bwd_serial_sink_passes(
    sinks: Sequence[tuple],
    spec: BwdSpec,
    full_bwd_body: list[str],
    bf16_full_grads: list[int],
    inline_1d: list[int],
    full_idx: list[int],
    rn_row_load: str,
    vec_full_loads: str,
    sc_loads: str,
    sc_body: str,
) -> list[str]:
    """Emit serial single-SMEM tile passes for 1 or >=3 QuantSinks."""
    pass_blocks: list[str] = []
    for qi, sink in enumerate(sinks):
        q_k = int(sink[1])
        dx_m = int(sink[3])
        dw_m = int(sink[4])
        is_first = qi == 0
        cap_ks = [q_k] + (bf16_full_grads + inline_1d if is_first else [])

        pair_chunks = build_bwd_pair_chunks(
            spec.all_in_idx,
            spec.in_dtypes,
            spec.in_kinds,
            spec.dy_dtype,
            full_bwd_body,
            cap_ks,
            [("pk_q", q_k)],
            bf16_full_grads,
            inline_1d,
            emit_extras=is_first,
        )
        if is_first:
            extra_decls, extra_vec_stores, extra_sc_stores = build_bwd_extra_grad_snippets(
                bf16_full_grads, inline_1d, spec.in_dtypes
            )
        else:
            extra_decls, extra_vec_stores, extra_sc_stores = "", "", ""

        pre_sync = "    __syncthreads();\n" if qi > 0 else ""
        bwd_unroll = (
            "#pragma unroll 1"
            if (len(sinks) >= 2 or len(inline_1d) >= 1 or len(full_idx) >= 3 or len(bf16_full_grads) >= 1)
            else "#pragma unroll"
        )
        pass_blocks.append(
            f"""{pre_sync}    {bwd_unroll}
    for (int it = 0; it < 4; ++it) {{
        int r_loc = (tid >> 3) + it * 32;
        int g_row = r_blk * 128 + r_loc;
        uint32_t* st32 = reinterpret_cast<uint32_t*>(sTile + r_loc * 136 + c_loc0);
{rn_row_load}        if (g_row < M && col16_ok) {{
            int64_t pos0 = static_cast<int64_t>(g_row) * K + g_col0;
{vec_full_loads}
            u32x8 pk_q;
{extra_decls}
{chr(10).join(pair_chunks)}
            st32[0] = pk_q.x0; st32[1] = pk_q.x1; st32[2] = pk_q.x2; st32[3] = pk_q.x3;
            st32[4] = pk_q.x4; st32[5] = pk_q.x5; st32[6] = pk_q.x6; st32[7] = pk_q.x7;
{extra_vec_stores}
        }} else {{
            #pragma unroll
            for (int j = 0; j < 16; ++j) {{
                int c = g_col0 + j;
                if (g_row < M && c < K) {{
                    int64_t pos = static_cast<int64_t>(g_row) * K + c;
{sc_loads}
{sc_body}
                    sTile[r_loc * 136 + c_loc0 + j] = ptx_f32_to_bf16_u16(g{q_k});
{extra_sc_stores}
                }} else {{
                    sTile[r_loc * 136 + c_loc0 + j] = 0u;
                }}
            }}
        }}
    }}
    __syncthreads();
    dual_emit_dx_row<{dx_m}, true>(sTile, dx_q_{qi}, dx_sf_{qi}, nullptr, nullptr, mp_dx_{qi}, kp_dx_{qi}, tm_dx_{qi}, r_blk, c_blk, seed_dx_{qi}, step_t, nullptr);
    dual_emit_dw_col<{dw_m}, true>(sTile, dw_q_{qi}, dw_sf_{qi}, nullptr, nullptr, mp_dw_{qi}, kp_dw_{qi}, tm_dw_{qi}, r_blk, c_blk, seed_dw_{qi}, step_t);"""
        )
    return pass_blocks


def _emit_inline_1d_flush(inline_1d: Sequence[int]) -> str:
    """Emit warp-shuffle 4-row reduction + red.global.add flush for non-RN row1d gradients."""
    if not inline_1d:
        return ""
    fl: list[str] = ["    {", "        int lane = tid & 31;"]
    for rk in inline_1d:
        fl.append("        #pragma unroll")
        fl.append("        for (int _j = 0; _j < 16; ++_j) {")
        fl.append(f"            acc1d_{rk}[_j] += __shfl_down_sync(0xffffffffu, acc1d_{rk}[_j], 16);")
        fl.append(f"            acc1d_{rk}[_j] += __shfl_down_sync(0xffffffffu, acc1d_{rk}[_j], 8);")
        fl.append("        }")
        fl.append("        if (col16_ok && (lane >> 3) == 0) {")
        fl.append(f"            float* _gp = grad_{rk} + g_col0;")
        fl.append(f"            red_global_add_f32x4(_gp + 0,  acc1d_{rk}[0],  acc1d_{rk}[1],  acc1d_{rk}[2],  acc1d_{rk}[3]);")
        fl.append(f"            red_global_add_f32x4(_gp + 4,  acc1d_{rk}[4],  acc1d_{rk}[5],  acc1d_{rk}[6],  acc1d_{rk}[7]);")
        fl.append(f"            red_global_add_f32x4(_gp + 8,  acc1d_{rk}[8],  acc1d_{rk}[9],  acc1d_{rk}[10], acc1d_{rk}[11]);")
        fl.append(f"            red_global_add_f32x4(_gp + 12, acc1d_{rk}[12], acc1d_{rk}[13], acc1d_{rk}[14], acc1d_{rk}[15]);")
        fl.append("        }")
    fl.append("    }")
    return "\n".join(fl)


def generate_fused_elemwise_bwd_quant(node: Node) -> GeneratedQuantSinkKernel:
    """Emit universal 2D 128x128 dual-dy QuantSink backward kernel(s) for ANY FUSED_ELEMWISE_BWD / BWD_LAYERNORM."""
    sub_ops, out_slot, fwd_ins = _synth_norm_sub_ops(node)
    sinks = node.attrs["_fused_ew_bwd_dy"]
    # Each sink: (out_idx, in_k, slot_id, dx_m, dw_m, tm_dx, tm_dw, seed_id)
    dy_val = node.inputs[0]
    diff_indices: list[int] = [int(k) for k in node.attrs["diff_indices"]]
    in_kinds, in_dtypes, kept_in_idx, needed_sub_idx, out_recon, in_param_list, n_slots, extra_tag = (
        build_bwd_input_metadata(node, sub_ops, fwd_ins, dy_val)
    )
    has_rn = any(s.op in (OpKind.RMSNORM, OpKind.LAYERNORM) for s in sub_ops)
    is_ln = any(s.op == OpKind.LAYERNORM for s in sub_ops)
    row1d_grads = [k for k in diff_indices if in_kinds[k] == "row1d"]
    q_in_set = {int(s[1]) for s in sinks}
    bf16_full_grads = [k for k in diff_indices if in_kinds[k] != "row1d" and k not in q_in_set]

    in_params = ", ".join([f"{cuda_ptr_type(dy_val.dtype, True)} dy"] + in_param_list)
    spec = BwdSpec(
        kname="",
        in_params=in_params,
        out_params="",
        dy_dtype=dy_val.dtype,
        sub_ops=sub_ops,
        out_slot=out_slot,
        has_rn=has_rn,
        has_dropout=False,
        diff_indices=diff_indices,
        in_kinds=in_kinds,
        in_dtypes=in_dtypes,
        full_grads=bf16_full_grads,
        row1d_grads=row1d_grads,
        g_init_lines=[f"float g{s} = 0.0f;" for s in range(n_slots)],
        kept_in_idx=kept_in_idx,
        needed_sub_idx=needed_sub_idx,
        out_recon=out_recon,
    )
    is_ln, eps, rn_x, pre_fwd_lines, dot_body, full_bwd_body = _build_rn_bwd_bodies(spec)

    sink_sig = [(int(s[1]), int(s[3]), int(s[4])) for s in sinks]
    sig = (
        f"ewbq_v4_{int(has_rn)}_{int(is_ln)}_{dy_val.dtype}_{diff_indices}_{sink_sig}_{extra_tag}_"
        + "_".join(f"{k}:{dt}" for k, dt in zip(in_kinds, in_dtypes))
        + "_"
        + "_".join(f"{s.op.name}{s.in_slots}{sorted(s.attrs.items())}" for s in sub_ops)
    )
    h = _hash_sig(sig)

    stats_kname: str | None = None
    stats_source: str | None = None
    if has_rn:
        stats_kname = f"mt_ew_bq_stats_{h}"
        stats_source = _emit_bwd_stats_kernel(
            stats_kname, spec, is_ln, eps, rn_x, pre_fwd_lines, dot_body, full_bwd_body
        )

    # Build 2D 128x128 tile backward kernel (34.8 KB SMEM -> 2 CTAs/SM, 0 spills for 1..N QuantSinks!)
    all_in_idx = spec.all_in_idx
    hoisted_idx = [i for i in all_in_idx if in_kinds[i] in ("scalar", "row1d")]
    full_idx = [i for i in all_in_idx if in_kinds[i] == "full"]
    hoist_decls, hoist_loads = build_hoisted_input_loads(hoisted_idx, in_kinds, in_dtypes)

    # Non-RN row1d grads are reduced directly inside Stage 2 (4 rows/thread + warp shuffle across 4 rows = 16x fewer atomics!)
    inline_1d = row1d_grads if (not has_rn) else []
    acc1d_decls = "\n".join(
        f"    float acc1d_{k}[16] = {{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}};" for k in inline_1d
    )

    rn_stat_args = ""
    rn_row_load = ""
    if has_rn:
        rn_stat_args = ", const float* __restrict__ g_rstd, const float* __restrict__ g_mdot" + (
            ", const float* __restrict__ g_mu, const float* __restrict__ g_mgw" if is_ln else ""
        )
        rn_row_load = (
            "        float rstd = (g_row < M) ? g_rstd[g_row] : 0.0f;\n"
            "        float mean_dot = (g_row < M) ? g_mdot[g_row] : 0.0f;\n"
        )
        if is_ln:
            rn_row_load += (
                "        float mu = (g_row < M) ? g_mu[g_row] : 0.0f;\n"
                "        float mean_gw = (g_row < M) ? g_mgw[g_row] : 0.0f;\n"
            )

    bf16_out_args = "".join(
        f", {cuda_ptr_type(in_dtypes[k], False)} grad_{k}" for k in bf16_full_grads
    )
    inline_1d_args = "".join(f", float* __restrict__ grad_{k}" for k in inline_1d)
    sink_args = ", " + ", ".join(
        f"uint8_t* __restrict__ dx_q_{qi}, uint8_t* __restrict__ dx_sf_{qi}, "
        f"uint8_t* __restrict__ dw_q_{qi}, uint8_t* __restrict__ dw_sf_{qi}, "
        f"int mp_dx_{qi}, int kp_dx_{qi}, int tm_dx_{qi}, "
        f"int mp_dw_{qi}, int kp_dw_{qi}, int tm_dw_{qi}, "
        f"uint32_t seed_dx_{qi}, uint32_t seed_dw_{qi}"
        for qi in range(len(sinks))
    )

    vec_full_loads = "\n".join(
        [dy_vec_decl(spec.dy_dtype, "pos0", "            ")]
        + [vec_load_decl(i, in_dtypes[i], "full", "pos0", "g_col0", "            ") for i in full_idx]
    )
    sc_loads = "\n".join(
        [f"                    float _dy_v = {spec.dy_scalar_load};"]
        + [
            f"                    float v{i} = {cuda_load_scalar_expr(i, in_dtypes[i], in_kinds[i])};"
            for i in all_in_idx
        ]
    )
    sc_body = "\n".join("                    " + ln for ln in full_bwd_body)

    if len(sinks) == 2:
        pass_blocks = [
            _emit_bwd_dual_sink_pass(
                sinks, spec, full_bwd_body, bf16_full_grads, inline_1d, rn_row_load, vec_full_loads, sc_loads, sc_body
            )
        ]
    else:
        pass_blocks = _emit_bwd_serial_sink_passes(
            sinks, spec, full_bwd_body, bf16_full_grads, inline_1d, full_idx, rn_row_load, vec_full_loads, sc_loads, sc_body
        )

    inline_1d_flush = _emit_inline_1d_flush(inline_1d)
    heavy_bwd = (len(sinks) >= 2) or (len(inline_1d) >= 1) or (len(full_idx) >= 3) or (len(bf16_full_grads) >= 1)
    bwd_lb = "__launch_bounds__(256, 1)" if heavy_bwd else "__launch_bounds__(256, 2)"
    tile_kname = f"mt_ew_bq2d_{h}"
    tile_source = f"""{_QUANT_EW_HEADER}
extern "C" __global__ {bwd_lb} void {tile_kname}(
    {spec.in_params}{rn_stat_args}{bf16_out_args}{inline_1d_args}{sink_args},
    int M, int K, const uint32_t* __restrict__ rng_state
) {{
    ptx_pdl_wait();
    extern __shared__ __align__(16) uint16_t sTile[];
    int tid = threadIdx.x;
    int c_blk = static_cast<int>(blockIdx.x);
    int r_blk = static_cast<int>(blockIdx.y);
    int lane_c = tid & 7;
    int c_loc0 = lane_c * 16;
    int g_col0 = c_blk * 128 + c_loc0;
    bool col16_ok = (g_col0 + 16 <= K);
    uint32_t step_t = rng_state ? rng_state[0] : 0u;
{chr(10).join(hoist_decls)}
{acc1d_decls}
    if (col16_ok) {{
{chr(10).join(hoist_loads)}
    }}
{chr(10).join(pass_blocks)}
{inline_1d_flush}
    ptx_pdl_launch_dependents();
}}
"""
    return GeneratedQuantSinkKernel(
        stats_kname=stats_kname,
        stats_source=stats_source,
        tile_kname=tile_kname,
        tile_source=tile_source,
        has_rn=has_rn,
        is_ln=is_ln,
        has_dropout=False,
    )
