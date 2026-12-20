"""Row-reduction persistent-CTA CUDA backward emitter (RMSNorm & 1D broadcast weight grads)."""

from __future__ import annotations

from dataclasses import dataclass

from modeltape.codegen.elemwise.compile import COMMON_EW_HELPERS, GeneratedElemwiseKernel, dropout_base_salt
from modeltape.codegen.elemwise.expr_ir import (
    cuda_load_scalar_expr,
    dy_unpack,
    dy_vec_decl,
    emit_dot_pairs,
    emit_pointwise_bwd,
    emit_pointwise_fwd,
    emit_sq_pairs,
    emit_two_lane_eval,
    f32_lit,
    unpack_pair_lines,
    vec_load_decl,
)
from modeltape.ir.passes.fuse_elemwise import SubOp
from modeltape.ir.ops import OpKind


@dataclass(frozen=True)
class BwdSpec:
    kname: str
    in_params: str
    out_params: str
    dy_dtype: str
    sub_ops: list[SubOp]
    out_slot: int
    has_rn: bool
    has_dropout: bool
    diff_indices: list[int]
    in_kinds: list[str]
    in_dtypes: list[str]
    full_grads: list[int]
    row1d_grads: list[int]
    g_init_lines: list[str]
    kept_in_idx: tuple[int, ...] | None = None
    needed_sub_idx: tuple[int, ...] | None = None
    out_recon: tuple[int, float, str, int] | None = None  # (recon_slot, inv_scale, op_name, fwd_out_in_idx)

    @property
    def all_in_idx(self) -> list[int]:
        if self.kept_in_idx is not None:
            return list(self.kept_in_idx)
        return list(range(len(self.in_kinds)))

    @property
    def dy_scalar_load(self) -> str:
        return "dy[pos]" if self.dy_dtype == "f32" else "__bfloat162float(dy[pos])"


def emit_non_rn_bwd_body(spec: BwdSpec, bs: int) -> list[str]:
    """Emit forward-recompute (pruned or output-reconstructed) + reverse-mode body for non-norm bwd."""
    if spec.out_recon is not None:
        r_slot, inv_sc, op_name, fout_idx = spec.out_recon
        if inv_sc == 1.0:
            fwd_lines = [f"float v{r_slot} = v{fout_idx};"]
        elif inv_sc == -1.0:
            fwd_lines = [f"float v{r_slot} = -v{fout_idx};"]
        else:
            fwd_lines = [f"float v{r_slot} = v{fout_idx} * {f32_lit(inv_sc)};"]
        relu_slot = r_slot if op_name == "RELU" else None
    elif spec.needed_sub_idx is not None:
        fwd_lines = [emit_pointwise_fwd(spec.sub_ops[i], bs) for i in spec.needed_sub_idx]
        relu_slot = None
    else:
        fwd_lines = [emit_pointwise_fwd(s, bs) for s in spec.sub_ops]
        relu_slot = None
    return (
        fwd_lines
        + spec.g_init_lines
        + [f"g{spec.out_slot} = _dy_v;"]
        + [ln for s in reversed(spec.sub_ops) for ln in emit_pointwise_bwd(s, bs, relu_use_out_slot=relu_slot)]
    )


def _build_rn_bwd_bodies(
    spec: BwdSpec,
) -> tuple[bool, float, str, list[str], list[str], list[str]]:
    """Build (is_ln, eps, rn_x, pre_fwd_lines, dot_body, full_bwd_body) for row-reduction backward."""
    bs = dropout_base_salt(spec.sub_ops)
    if not spec.has_rn:
        return False, 1e-6, "", [], [], emit_non_rn_bwd_body(spec, bs)

    rn_idx = next(i for i, s in enumerate(spec.sub_ops) if s.op in (OpKind.RMSNORM, OpKind.LAYERNORM))
    pre_ops = spec.sub_ops[:rn_idx]
    rn_op = spec.sub_ops[rn_idx]
    post_ops = spec.sub_ops[rn_idx + 1 :]
    is_ln = rn_op.op == OpKind.LAYERNORM
    eps = float(rn_op.attrs.get("eps", 1e-5 if is_ln else 1e-6))
    w_off = 0.0 if is_ln else float(rn_op.attrs.get("w_offset", 0.0))
    rn_x = f"v{rn_op.in_slots[0]}"
    rn_w = (
        f"(v{rn_op.in_slots[1]} + {f32_lit(w_off)})"
        if (len(rn_op.in_slots) > 1 and w_off != 0.0)
        else (f"v{rn_op.in_slots[1]}" if len(rn_op.in_slots) > 1 else "1.0f")
    )
    rn_b = f"v{rn_op.in_slots[2]}" if (is_ln and len(rn_op.in_slots) > 2) else "0.0f"
    rn_out = f"v{rn_op.out_slot}"
    pre_fwd_lines = [emit_pointwise_fwd(s, bs) for s in pre_ops]
    post_fwd_lines = [emit_pointwise_fwd(s, bs) for s in post_ops]
    post_bwd_lines = [ln for s in reversed(post_ops) for ln in emit_pointwise_bwd(s, bs)]
    pre_bwd_lines = [ln for s in reversed(pre_ops) for ln in emit_pointwise_bwd(s, bs)]
    xhat = f"(({rn_x} - mu) * rstd)" if is_ln else f"({rn_x} * rstd)"
    rn_fwd_line = f"float {rn_out} = {xhat} * {rn_w} + {rn_b};" if is_ln else f"float {rn_out} = {rn_x} * rstd * {rn_w};"
    rn_w_grad_line = [f"g{rn_op.in_slots[1]} += g{rn_op.out_slot} * {xhat};"] if len(rn_op.in_slots) > 1 else []
    rn_b_grad_line = [f"g{rn_op.in_slots[2]} += g{rn_op.out_slot};"] if (is_ln and len(rn_op.in_slots) > 2) else []
    dot_terms = (
        [
            f"float _gw_term = g{rn_op.out_slot} * {rn_w};",
            f"float _dot_term = _gw_term * {xhat};",
        ]
        if is_ln
        else [f"float _dot_term = (g{rn_op.out_slot} * {rn_w}) * ({rn_x} * rstd);"]
    )
    dot_body = (
        pre_fwd_lines
        + [rn_fwd_line]
        + post_fwd_lines
        + spec.g_init_lines
        + [f"g{spec.out_slot} = _dy_v;"]
        + post_bwd_lines
        + dot_terms
    )
    gx_line = (
        f"g{rn_op.in_slots[0]} += rstd * (g{rn_op.out_slot} * {rn_w} - mean_gw - {xhat} * mean_dot);"
        if is_ln
        else f"g{rn_op.in_slots[0]} += rstd * (g{rn_op.out_slot} * {rn_w} - ({rn_x} * rstd) * mean_dot);"
    )
    full_bwd_body = (
        pre_fwd_lines
        + [rn_fwd_line]
        + post_fwd_lines
        + spec.g_init_lines
        + [f"g{spec.out_slot} = _dy_v;"]
        + post_bwd_lines
        + [gx_line]
        + rn_w_grad_line
        + rn_b_grad_line
        + pre_bwd_lines
    )
    return is_ln, eps, rn_x, pre_fwd_lines, dot_body, full_bwd_body


def _emit_1d_vec_accum(k: int, slot_i: int, col_var: str, indent: str) -> str:
    return f"""{indent}if (use_smem_dw) {{
{indent}    float* _sp = s_g1d + {slot_i} * D + {col_var};
{indent}    #pragma unroll
{indent}    for (int _q = 0; _q < 16; ++_q) _sp[_q] += f_g1d_{k}[_q];
{indent}}} else {{
{indent}    float* _gp = grad_{k} + {col_var};
{indent}    red_global_add_f32x4(_gp + 0,  f_g1d_{k}[0],  f_g1d_{k}[1],  f_g1d_{k}[2],  f_g1d_{k}[3]);
{indent}    red_global_add_f32x4(_gp + 4,  f_g1d_{k}[4],  f_g1d_{k}[5],  f_g1d_{k}[6],  f_g1d_{k}[7]);
{indent}    red_global_add_f32x4(_gp + 8,  f_g1d_{k}[8],  f_g1d_{k}[9],  f_g1d_{k}[10], f_g1d_{k}[11]);
{indent}    red_global_add_f32x4(_gp + 12, f_g1d_{k}[12], f_g1d_{k}[13], f_g1d_{k}[14], f_g1d_{k}[15]);
{indent}}}"""


def _emit_bwd_vec_block(
    spec: BwdSpec,
    full_bwd_body: list[str],
    indent: str,
    load_all: bool,
    row1d_preloaded: bool,
    col_var: str,
    pos_var: str,
    reg_accum_1d: bool = False,
) -> str:
    """Emit a 16-lane backward evaluation, store, and 1D weight-grad accumulation block."""
    all_in_idx = spec.all_in_idx
    lines: list[str] = []
    if load_all:
        lines.append(dy_vec_decl(spec.dy_dtype, pos_var, indent))
        for i in all_in_idx:
            if row1d_preloaded and spec.in_kinds[i] == "row1d":
                continue
            lines.append(vec_load_decl(i, spec.in_dtypes[i], spec.in_kinds[i], pos_var, col_var, indent))
    for k in spec.full_grads:
        lines.append(f"{indent}float f_g{k}[16];" if spec.in_dtypes[k] == "f32" else f"{indent}u32x8 pk_g{k};")
    if not reg_accum_1d:
        for k in spec.row1d_grads:
            lines.append(f"{indent}float f_g1d_{k}[16];")
    for p in range(8):
        fld = f"x{p}"
        i0, i1 = 2 * p, 2 * p + 1
        lines.append(f"{indent}{{")
        lines.append(dy_unpack(spec.dy_dtype, fld, i0, i1, indent + "    "))
        lines.extend(unpack_pair_lines(all_in_idx, spec.in_dtypes, spec.in_kinds, fld, i0, i1, indent + "    "))
        for k in spec.diff_indices:
            lines.append(f"{indent}    float _ga{k}, _gb{k};")
        caps = [(f"g{k}", f"_ga{k}", f"_gb{k}") for k in spec.diff_indices]
        ea = ["float _dy_v = _dya;"] + ([f"int64_t _ew_pos = {pos_var} + {i0};"] if spec.has_dropout else [])
        eb = ["float _dy_v = _dyb;"] + ([f"int64_t _ew_pos = {pos_var} + {i1};"] if spec.has_dropout else [])
        lines.extend(
            emit_two_lane_eval(
                all_in_idx,
                full_bwd_body,
                caps,
                indent + "    ",
                extra_a=ea,
                extra_b=eb,
            )
        )
        for k in spec.full_grads:
            if spec.in_dtypes[k] == "f32":
                lines.append(f"{indent}    f_g{k}[{i0}] = _ga{k}; f_g{k}[{i1}] = _gb{k};")
            else:
                lines.append(f"{indent}    pk_g{k}.{fld} = f32x2_to_bf16x2(_ga{k}, _gb{k});")
        for k in spec.row1d_grads:
            if reg_accum_1d:
                lines.append(f"{indent}    r_g1d_{k}[{i0}] += _ga{k}; r_g1d_{k}[{i1}] += _gb{k};")
            else:
                lines.append(f"{indent}    f_g1d_{k}[{i0}] = _ga{k}; f_g1d_{k}[{i1}] = _gb{k};")
        lines.append(f"{indent}}}")
    for k in spec.full_grads:
        if spec.in_dtypes[k] == "f32":
            lines.append(f"{indent}ew_store_f32_16(grad_{k} + {pos_var}, f_g{k});")
        else:
            lines.append(f"{indent}ew_store_bf16_16_pk(grad_{k} + {pos_var}, pk_g{k});")
    if not reg_accum_1d:
        for slot_i, k in enumerate(spec.row1d_grads):
            lines.append(_emit_1d_vec_accum(k, slot_i, col_var, indent))
    return "\n".join(lines)


def _emit_row_reg_cache_bwd(
    spec: BwdSpec,
    is_ln: bool,
    eps: float,
    rn_x: str,
    pre_fwd_lines: list[str],
    dot_body: list[str],
    full_bwd_body: list[str],
    smem_flush: str,
) -> str:
    """Emit 1-pass register-cached persistent CTA backward path for D <= 16 * bdim (D % 16 == 0)."""
    all_in_idx = spec.all_in_idx
    full_ins = [i for i in all_in_idx if spec.in_kinds[i] == "full"]
    row1d_ins = [i for i in all_in_idx if spec.in_kinds[i] == "row1d"]
    scalar_ins = [i for i in all_in_idx if spec.in_kinds[i] == "scalar"]
    can_bwd_reg_cache = (
        spec.dy_dtype == "bf16"
        and all(spec.in_dtypes[i] == "bf16" for i in full_ins)
        and all(spec.in_dtypes[i] == "bf16" for i in row1d_ins)
        and len(full_ins) <= 4
        and len(row1d_ins) <= 3
    )
    if not can_bwd_reg_cache:
        return ""

    # Accumulate 1D weight grads in per-thread registers when <= 2 row1d grads (ZERO per-row atomics/SMEM!)
    reg_accum_1d = 0 < len(spec.row1d_grads) <= 2

    # Load row1d and scalar inputs ONCE outside persistent row loop!
    outer_in_decls = []
    outer_in_loads = []
    for i in scalar_ins:
        expr = f"in{i}[0]" if spec.in_dtypes[i] == "f32" else f"__bfloat162float(in{i}[0])"
        outer_in_decls.append(f"        float s_in{i} = {expr};")
    for i in row1d_ins:
        outer_in_decls.append(f"        u32x8 pk_in{i};")
        outer_in_loads.append(f"            pk_in{i} = ew_load_bf16_16_pk(in{i} + (tid << 4));")
    if reg_accum_1d:
        for k in spec.row1d_grads:
            outer_in_decls.append(f"        float r_g1d_{k}[16] = {{0.0f}};")

    row_decls = ["            u32x8 pk_dy;"] + [f"            u32x8 pk_in{i};" for i in full_ins]
    row_loads = ["                pk_dy = ew_load_bf16_16_pk(dy + pos0);"] + [
        f"                pk_in{i} = ew_load_bf16_16_pk(in{i} + pos0);" for i in full_ins
    ]

    if spec.has_rn:
        sq_pairs = emit_sq_pairs(
            all_in_idx, spec.in_dtypes, spec.in_kinds, pre_fwd_lines, rn_x, "                ",
            is_ln=is_ln, has_dropout=spec.has_dropout,
        )
        dot_pairs = emit_dot_pairs(
            all_in_idx, spec.in_dtypes, spec.in_kinds, spec.dy_dtype, dot_body, "                ",
            is_ln=is_ln, has_dropout=spec.has_dropout,
        )
        s1_d = "            float s1 = 0.0f;\n" if is_ln else ""
        stat_red = (
            f"            float mu = block_reduce_sum_1bar(s1) / (float)D;\n"
            f"            if (bdim > 32) __syncthreads();\n"
            f"            sq = block_reduce_sum_1bar(sq);\n"
            f"            if (bdim > 32) __syncthreads();\n"
            f"            float rstd = fast_rsqrt_f32(fmaxf(sq / (float)D - mu * mu, 0.0f) + {f32_lit(eps)});"
            if is_ln
            else (
                f"            sq = block_reduce_sum_1bar(sq);\n"
                f"            if (bdim > 32) __syncthreads();\n"
                f"            float rstd = fast_rsqrt_f32(sq / (float)D + {f32_lit(eps)});"
            )
        )
        dgw_d = "            float dot_gw = 0.0f;\n" if is_ln else ""
        dgw_r = (
            "            float mean_gw = block_reduce_sum_1bar(dot_gw) / (float)D;\n"
            "            if (bdim > 32) __syncthreads();\n"
            if is_ln
            else ""
        )
        rn_reg_passes = f"""{s1_d}            float sq = 0.0f;
            if (tid < n_blk) {{
{chr(10).join(sq_pairs)}
            }}
{stat_red}

{dgw_d}            float dot = 0.0f;
            if (tid < n_blk) {{
{chr(10).join(dot_pairs)}
            }}
{dgw_r}            dot = block_reduce_sum_1bar(dot);
            if (bdim > 32) __syncthreads();
            float mean_dot = dot / (float)D;
"""
    else:
        rn_reg_passes = ""

    p3_body = _emit_bwd_vec_block(
        spec, full_bwd_body, "                ", load_all=False, row1d_preloaded=True, col_var="c0", pos_var="pos0",
        reg_accum_1d=reg_accum_1d,
    )
    if reg_accum_1d:
        flush_lines = ["        if (tid < n_blk) {"]
        flush_lines.append("            int _fc0 = tid << 4;")
        for k in spec.row1d_grads:
            flush_lines.append(f"            float* _gp_{k} = grad_{k} + _fc0;")
            flush_lines.append(f"            red_global_add_f32x4(_gp_{k} + 0,  r_g1d_{k}[0],  r_g1d_{k}[1],  r_g1d_{k}[2],  r_g1d_{k}[3]);")
            flush_lines.append(f"            red_global_add_f32x4(_gp_{k} + 4,  r_g1d_{k}[4],  r_g1d_{k}[5],  r_g1d_{k}[6],  r_g1d_{k}[7]);")
            flush_lines.append(f"            red_global_add_f32x4(_gp_{k} + 8,  r_g1d_{k}[8],  r_g1d_{k}[9],  r_g1d_{k}[10], r_g1d_{k}[11]);")
            flush_lines.append(f"            red_global_add_f32x4(_gp_{k} + 12, r_g1d_{k}[12], r_g1d_{k}[13], r_g1d_{k}[14], r_g1d_{k}[15]);")
        flush_lines.append("        }")
        end_flush = "\n".join(flush_lines)
    else:
        end_flush = smem_flush

    return f"""    if (n_blk <= bdim && rem_start == D) {{
{chr(10).join(outer_in_decls)}
        if (tid < n_blk) {{
{chr(10).join(outer_in_loads)}
        }}
        for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {{
            int64_t row_off = row * (int64_t)D;
            int c0 = tid << 4;
            int64_t pos0 = row_off + c0;
{chr(10).join(row_decls)}
            if (tid < n_blk) {{
{chr(10).join(row_loads)}
            }}
{rn_reg_passes}            if (tid < n_blk) {{
{p3_body}
            }}
        }}
{end_flush}
        return;
    }}
"""


def _emit_row_general_rn_passes(
    spec: BwdSpec,
    is_ln: bool,
    eps: float,
    rn_x: str,
    pre_fwd_lines: list[str],
    dot_body: list[str],
    sc_loads_all: str,
) -> str:
    """Emit general streaming rstd + mean_dot passes for rows where D > 16 * bdim or D % 16 != 0."""
    if not spec.has_rn:
        return ""
    all_in_idx = spec.all_in_idx
    gen_sq_loads = "\n".join(
        vec_load_decl(i, spec.in_dtypes[i], spec.in_kinds[i], "pos0", "c0", "            ") for i in all_in_idx
    )
    gen_sq_pairs = emit_sq_pairs(
        all_in_idx, spec.in_dtypes, spec.in_kinds, pre_fwd_lines, rn_x, "            ",
        is_ln=is_ln, has_dropout=spec.has_dropout,
    )

    gen_dot_loads = "\n".join(
        [dy_vec_decl(spec.dy_dtype, "pos0", "            ")]
        + [vec_load_decl(i, spec.in_dtypes[i], spec.in_kinds[i], "pos0", "c0", "            ") for i in all_in_idx]
    )
    gen_dot_pairs = emit_dot_pairs(
        all_in_idx, spec.in_dtypes, spec.in_kinds, spec.dy_dtype, dot_body, "            ",
        is_ln=is_ln, has_dropout=spec.has_dropout,
    )

    sc_pos = ["            int64_t _ew_pos = pos;"] if spec.has_dropout else []
    sc_pre_lines = "\n".join(sc_pos + ["            " + ln for ln in pre_fwd_lines])
    sc_dot_lines = "\n".join(
        [f"            float _dy_v = {spec.dy_scalar_load};"] + sc_pos + ["            " + ln for ln in dot_body]
    )
    s1_d = "        float s1 = 0.0f;\n" if is_ln else ""
    sc_s1 = f"            s1 += {rn_x};\n" if is_ln else ""
    stat_red = (
        f"        float mu = block_reduce_sum_1bar(s1) / (float)D;\n"
        f"        if (bdim > 32) __syncthreads();\n"
        f"        sq = block_reduce_sum_1bar(sq);\n"
        f"        if (bdim > 32) __syncthreads();\n"
        f"        float rstd = fast_rsqrt_f32(fmaxf(sq / (float)D - mu * mu, 0.0f) + {f32_lit(eps)});"
        if is_ln
        else (
            f"        sq = block_reduce_sum_1bar(sq);\n"
            f"        if (bdim > 32) __syncthreads();\n"
            f"        float rstd = fast_rsqrt_f32(sq / (float)D + {f32_lit(eps)});"
        )
    )
    dgw_d = "        float dot_gw = 0.0f;\n" if is_ln else ""
    sc_dgw = "            dot_gw += _gw_term;\n" if is_ln else ""
    dgw_r = (
        "        float mean_gw = block_reduce_sum_1bar(dot_gw) / (float)D;\n"
        "        if (bdim > 32) __syncthreads();\n"
        if is_ln
        else ""
    )
    return f"""{s1_d}        float sq = 0.0f;
        for (int blk = tid; blk < n_blk; blk += bdim) {{
            int c0 = blk << 4;
            int64_t pos0 = row_off + c0;
{gen_sq_loads}
{chr(10).join(gen_sq_pairs)}
        }}
        for (int c = rem_start + tid; c < D; c += bdim) {{
            int64_t pos = row_off + c;
{sc_loads_all}
{sc_pre_lines}
{sc_s1}            sq = __fmaf_rn({rn_x}, {rn_x}, sq);
        }}
{stat_red}

{dgw_d}        float dot = 0.0f;
        for (int blk = tid; blk < n_blk; blk += bdim) {{
            int c0 = blk << 4;
            int64_t pos0 = row_off + c0;
{gen_dot_loads}
{chr(10).join(gen_dot_pairs)}
        }}
        for (int c = rem_start + tid; c < D; c += bdim) {{
            int64_t pos = row_off + c;
{sc_loads_all}
{sc_dot_lines}
{sc_dgw}            dot += _dot_term;
        }}
{dgw_r}        dot = block_reduce_sum_1bar(dot);
        if (bdim > 32) __syncthreads();
        float mean_dot = dot / (float)D;
"""


def emit_row_reduce_bwd(spec: BwdSpec) -> GeneratedElemwiseKernel:
    """Persistent CTA row-reduction backward with SMEM + PTX 9.5 TMA UBLKRED / register-cached 1D accum."""
    is_ln, eps, rn_x, pre_fwd_lines, dot_body, full_bwd_body = _build_rn_bwd_bodies(spec)
    n_1d = len(spec.row1d_grads)

    smem_decl = "    extern __shared__ __align__(16) float s_g1d[];" if n_1d > 0 else ""
    smem_zero = (
        f"""    if (use_smem_dw) {{
        for (int i = tid; i < {n_1d} * D; i += bdim) s_g1d[i] = 0.0f;
        __syncthreads();
    }}"""
        if n_1d > 0
        else ""
    )
    tma_flush_lines = [
        f"        ew_tma_reduce_add_f32_cta(grad_{k}, s_g1d + {slot_i} * D, (uint32_t)D * sizeof(float));"
        for slot_i, k in enumerate(spec.row1d_grads)
    ]
    smem_flush = (
        f"""    if (use_smem_dw) {{
{chr(10).join(tma_flush_lines)}
    }}"""
        if n_1d > 0
        else ""
    )

    reg_accum_1d = 0 < len(spec.row1d_grads) <= 2
    reg_cache_bwd_code = _emit_row_reg_cache_bwd(
        spec, is_ln, eps, rn_x, pre_fwd_lines, dot_body, full_bwd_body, smem_flush
    )
    smem_zero_pre = smem_zero if (not reg_accum_1d) else ""
    smem_zero_post = smem_zero if reg_accum_1d else ""

    sc_loads_all = "\n".join(
        f"            float v{i} = {cuda_load_scalar_expr(i, spec.in_dtypes[i], spec.in_kinds[i])};"
        for i in spec.all_in_idx
    )
    sc_stores_all = []
    for k in spec.full_grads:
        if spec.in_dtypes[k] == "f32":
            sc_stores_all.append(f"            grad_{k}[pos] = g{k};")
        else:
            sc_stores_all.append(f"            grad_{k}[pos] = __float2bfloat16(g{k});")
    for slot_i, k in enumerate(spec.row1d_grads):
        sc_stores_all.append(
            f"            if (use_smem_dw) s_g1d[{slot_i} * D + c] += g{k}; else atomicAdd(&grad_{k}[c], g{k});"
        )

    gen_rn_passes = _emit_row_general_rn_passes(spec, is_ln, eps, rn_x, pre_fwd_lines, dot_body, sc_loads_all)
    gen_p3_vec = _emit_bwd_vec_block(
        spec, full_bwd_body, "            ", load_all=True, row1d_preloaded=False, col_var="c0", pos_var="pos0"
    )
    sc_pos = ["            int64_t _ew_pos = pos;"] if spec.has_dropout else []
    sc_p3_lines = "\n".join(
        [f"            float _dy_v = {spec.dy_scalar_load};"] + sc_pos + ["            " + ln for ln in full_bwd_body]
    )

    src = f"""{COMMON_EW_HELPERS}
extern "C" __global__ void {spec.kname}({spec.in_params}, {spec.out_params}, int64_t rows, int D, int use_smem_dw) {{
{smem_decl}
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int n_blk = D >> 4;
    int rem_start = n_blk << 4;
{smem_zero_pre}
{reg_cache_bwd_code}{smem_zero_post}
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {{
        int64_t row_off = row * (int64_t)D;
{gen_rn_passes}        for (int blk = tid; blk < n_blk; blk += bdim) {{
            int c0 = blk << 4;
            int64_t pos0 = row_off + c0;
{gen_p3_vec}
        }}
        for (int c = rem_start + tid; c < D; c += bdim) {{
            int64_t pos = row_off + c;
{sc_loads_all}
{sc_p3_lines}
{chr(10).join(sc_stores_all)}
        }}
        __syncthreads();
    }}
{smem_flush}
}}
"""
    return GeneratedElemwiseKernel(spec.kname, src, is_row_reduce=True, has_dropout=spec.has_dropout)
