"""Forward 2D 128x128 tiled QuantSink CUDA codegen for FUSED_ELEMWISE / LAYERNORM / RMSNORM."""

from __future__ import annotations

from modeltape.codegen.elemwise.emit_quant_sink.common import (
    _QUANT_EW_HEADER,
    GeneratedQuantSinkKernel,
    _hash_sig,
    _synth_norm_sub_ops,
    build_hoisted_input_loads,
)
from modeltape.codegen.elemwise.expr_ir import (
    analyze_rmsnorm_fwd,
    classify_inputs,
    cuda_load_scalar_expr,
    cuda_ptr_type,
    emit_pointwise_fwd,
    emit_sq_pairs,
    emit_two_lane_eval,
    f32_lit,
    unpack_pair_lines,
    vec_load_decl,
)
from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind
from modeltape.ir.passes.fuse_elemwise import SubOp


def _emit_fwd_stats_kernel(
    kname: str,
    params: str,
    sub_ops: list[SubOp],
    in_kinds: list[str],
    in_dtypes: list[str],
) -> tuple[str, bool]:
    """Emit 0-SMEM row-stats kernel writing per-row `rstd` (and `mu` if LayerNorm) for 2D tile quant."""
    n_ext = len(in_kinds)
    plan = analyze_rmsnorm_fwd(sub_ops, n_ext, in_dtypes, in_kinds)
    pre_active_lines = [emit_pointwise_fwd(s, 0) for s in plan.pre_ops_active]

    gen_p1_loads = "\n".join(
        vec_load_decl(i, in_dtypes[i], in_kinds[i], "pos0", "c0", "        ") for i in plan.pre_ext_ins
    )
    gen_p1_pairs = emit_sq_pairs(
        plan.pre_ext_ins,
        in_dtypes,
        in_kinds,
        pre_active_lines,
        f"v{plan.rn_x_slot}",
        "        ",
        is_ln=plan.is_ln,
        has_dropout=False,
    )
    sc_p1_loads = "\n".join(
        f"        float v{i} = {cuda_load_scalar_expr(i, in_dtypes[i], in_kinds[i])};" for i in plan.pre_ext_ins
    )
    sc_p1_body = "\n".join("        " + ln for ln in pre_active_lines)
    s1_decl = "    float s1 = 0.0f;\n" if plan.is_ln else ""
    sc_s1 = f"        s1 += v{plan.rn_x_slot};\n" if plan.is_ln else ""
    stat_store = (
        f"    float mu = block_reduce_sum_256(s1) / (float)D;\n"
        f"    sq = block_reduce_sum_256(sq);\n"
        f"    float rstd = fast_rsqrt_f32(fmaxf(sq / (float)D - mu * mu, 0.0f) + {f32_lit(plan.eps)});\n"
        f"    if (tid == 0) {{ out_rstd[row] = rstd; out_mu[row] = mu; }}"
        if plan.is_ln
        else f"    sq = block_reduce_sum_256(sq);\n"
        f"    float rstd = fast_rsqrt_f32(sq / (float)D + {f32_lit(plan.eps)});\n"
        f"    if (tid == 0) out_rstd[row] = rstd;"
    )
    mu_arg = ", float* __restrict__ out_mu" if plan.is_ln else ""
    src = f"""{_QUANT_EW_HEADER}
extern "C" __global__ void {kname}({params}, float* __restrict__ out_rstd{mu_arg}, int64_t rows, int D) {{
    ptx_pdl_wait();
    int64_t row = blockIdx.x;
    if (row >= rows) {{ ptx_pdl_launch_dependents(); return; }}
    int tid = threadIdx.x;
    int64_t row_off = row * (int64_t)D;
    int n_blk = D >> 4;
    int rem_start = n_blk << 4;
{s1_decl}    float sq = 0.0f;
    for (int blk = tid; blk < n_blk; blk += 256) {{
        int c0 = blk << 4;
        int64_t pos0 = row_off + c0;
{gen_p1_loads}
{chr(10).join(gen_p1_pairs)}
    }}
    for (int c = rem_start + tid; c < D; c += 256) {{
        int64_t pos = row_off + c;
{sc_p1_loads}
{sc_p1_body}
{sc_s1}        sq = __fmaf_rn(v{plan.rn_x_slot}, v{plan.rn_x_slot}, sq);
    }}
{stat_store}
    ptx_pdl_launch_dependents();
}}
"""
    return src, plan.is_ln


def generate_fused_elemwise_fwd_quant(node: Node) -> GeneratedQuantSinkKernel:
    """Emit universal 2D 128x128 tiled QuantSink forward kernel(s) for FUSED_ELEMWISE / LAYERNORM / RMSNORM."""
    sub_ops, out_slot, fwd_ins = _synth_norm_sub_ops(node)
    _, mode, _, _, _, need_bf16, emit_dwx = node.attrs["_fused_ew_fwd_q"]
    mode = int(mode)
    need_bf16 = bool(need_bf16)
    emit_dwx = bool(emit_dwx)

    anchor_shape = node.outputs[0].shape
    in_kinds, in_dtypes = classify_inputs(fwd_ins, anchor_shape)
    n_ext = len(in_kinds)
    all_in_idx = list(range(n_ext))
    has_rn = any(s.op in (OpKind.RMSNORM, OpKind.LAYERNORM) for s in sub_ops)
    is_ln = any(s.op == OpKind.LAYERNORM for s in sub_ops)

    sig = (
        f"ewfq_v2_{mode}_{int(need_bf16)}_{int(emit_dwx)}_{int(has_rn)}_{int(is_ln)}_"
        + "_".join(f"{k}:{v.dtype}" for k, v in zip(in_kinds, fwd_ins))
        + "_"
        + "_".join(f"{s.op.name}{s.in_slots}{sorted(s.attrs.items())}" for s in sub_ops)
    )
    h = _hash_sig(sig)
    params = ", ".join(f"{cuda_ptr_type(iv.dtype, True)} in{i}" for i, iv in enumerate(fwd_ins))

    stats_kname: str | None = None
    stats_source: str | None = None
    if has_rn:
        stats_kname = f"mt_ew_fq_stats_{h}"
        stats_source, is_ln = _emit_fwd_stats_kernel(stats_kname, params, sub_ops, in_kinds, in_dtypes)

    # Build full per-element forward evaluation body (using precomputed rstd / mu if has_rn!)
    if has_rn:
        plan = analyze_rmsnorm_fwd(sub_ops, n_ext, in_dtypes, in_kinds)
        rn_w_expr = (
            f"(v{plan.rn_w_slot} + {f32_lit(plan.w_offset)})"
            if (plan.rn_w_slot is not None and plan.w_offset != 0.0)
            else (f"v{plan.rn_w_slot}" if plan.rn_w_slot is not None else "1.0f")
        )
        rn_b_expr = f"v{plan.rn_b_slot}" if plan.rn_b_slot is not None else "0.0f"
        norm_line = (
            f"float v{plan.rn_out_slot} = ((v{plan.rn_x_slot} - _mu) * _rstd) * {rn_w_expr} + {rn_b_expr};"
            if plan.is_ln
            else f"float v{plan.rn_out_slot} = v{plan.rn_x_slot} * _rstd * {rn_w_expr};"
        )
        body_lines = (
            [emit_pointwise_fwd(s, 0) for s in plan.pre_ops]
            + [norm_line]
            + [emit_pointwise_fwd(s, 0) for s in plan.post_ops]
        )
    else:
        body_lines = [emit_pointwise_fwd(s, 0) for s in sub_ops]

    hoisted_idx = [i for i in all_in_idx if in_kinds[i] in ("scalar", "row1d")]
    full_idx = [i for i in all_in_idx if in_kinds[i] == "full"]
    hoist_decls, hoist_loads = build_hoisted_input_loads(hoisted_idx, in_kinds, in_dtypes)

    vec_full_loads = "\n".join(
        vec_load_decl(i, in_dtypes[i], "full", "pos0", "g_col0", "            ") for i in full_idx
    )
    pair_chunks: list[str] = []
    for p in range(8):
        fld = f"x{p}"
        i0, i1 = 2 * p, 2 * p + 1
        blk = ["            {"]
        blk.extend(unpack_pair_lines(all_in_idx, in_dtypes, in_kinds, fld, i0, i1, "                "))
        blk.append("                float _o0, _o1;")
        blk.extend(emit_two_lane_eval(all_in_idx, body_lines, [(f"v{out_slot}", "_o0", "_o1")], "                "))
        blk.append(f"                pk_out.{fld} = f32x2_to_bf16x2(_o0, _o1);")
        blk.append("            }")
        pair_chunks.append("\n".join(blk))

    sc_loads = "\n".join(
        f"                    float v{i} = {cuda_load_scalar_expr(i, in_dtypes[i], in_kinds[i])};"
        for i in all_in_idx
    )
    sc_body = "\n".join("                    " + ln for ln in body_lines)

    rn_args = ""
    if has_rn:
        rn_args = ", const float* __restrict__ g_rstd" + (", const float* __restrict__ g_mu" if is_ln else "")
    rn_row_load = ""
    if has_rn:
        rn_row_load = "        float _rstd = (g_row < M) ? g_rstd[g_row] : 0.0f;\n"
        if is_ln:
            rn_row_load += "        float _mu = (g_row < M) ? g_mu[g_row] : 0.0f;\n"

    bf16_arg = ", __nv_bfloat16* __restrict__ out_bf16" if need_bf16 else ""
    bf16_vec_st = "            ew_store_bf16_16_pk(out_bf16 + pos0, pk_out);" if need_bf16 else ""
    bf16_sc_st = f"                    out_bf16[pos] = __float2bfloat16(v{out_slot});" if need_bf16 else ""

    dwx_args = (
        ", uint8_t* __restrict__ dwx_q, uint8_t* __restrict__ dwx_sf, int K_pad_b, int M_pad_b"
        if emit_dwx
        else ""
    )
    dwx_call = (
        f"    dual_emit_dw_col<{mode}, false>(sTile, dwx_q, dwx_sf, nullptr, nullptr, K_pad_b, M_pad_b, 128, r_blk, c_blk, 0u, 0u);\n"
        if emit_dwx
        else ""
    )

    heavy_fwd = (len(full_idx) >= 3) or (len(hoisted_idx) >= 3) or (len(body_lines) >= 12)
    fwd_lb = "__launch_bounds__(256, 1)" if heavy_fwd else "__launch_bounds__(256, 2)"
    fwd_unroll = "#pragma unroll 1" if heavy_fwd else "#pragma unroll"

    tile_kname = f"mt_ew_fq2d_{h}"
    tile_source = f"""{_QUANT_EW_HEADER}
extern "C" __global__ {fwd_lb} void {tile_kname}(
    {params}{rn_args}{bf16_arg},
    uint8_t* __restrict__ fwd_q, uint8_t* __restrict__ fwd_sf{dwx_args},
    int M, int K, int M_pad_f, int K_pad_f, int tm_f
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
{chr(10).join(hoist_decls)}
    if (col16_ok) {{
{chr(10).join(hoist_loads)}
    }}
    {fwd_unroll}
    for (int it = 0; it < 4; ++it) {{
        int r_loc = (tid >> 3) + it * 32;
        int g_row = r_blk * 128 + r_loc;
        uint32_t* st32 = reinterpret_cast<uint32_t*>(sTile + r_loc * 136 + c_loc0);
{rn_row_load}        if (g_row < M && col16_ok) {{
            int64_t pos0 = static_cast<int64_t>(g_row) * K + g_col0;
{vec_full_loads}
            u32x8 pk_out;
{chr(10).join(pair_chunks)}
            st32[0] = pk_out.x0; st32[1] = pk_out.x1; st32[2] = pk_out.x2; st32[3] = pk_out.x3;
            st32[4] = pk_out.x4; st32[5] = pk_out.x5; st32[6] = pk_out.x6; st32[7] = pk_out.x7;
{bf16_vec_st}
        }} else {{
            #pragma unroll
            for (int j = 0; j < 16; ++j) {{
                int c = g_col0 + j;
                if (g_row < M && c < K) {{
                    int64_t pos = static_cast<int64_t>(g_row) * K + c;
{sc_loads}
{sc_body}
                    sTile[r_loc * 136 + c_loc0 + j] = ptx_f32_to_bf16_u16(v{out_slot});
{bf16_sc_st}
                }} else {{
                    sTile[r_loc * 136 + c_loc0 + j] = 0u;
                }}
            }}
        }}
    }}
    __syncthreads();
    dual_emit_dx_row<{mode}, false>(sTile, fwd_q, fwd_sf, nullptr, nullptr, M_pad_f, K_pad_f, tm_f, r_blk, c_blk, 0u, 0u, nullptr);
{dwx_call}    ptx_pdl_launch_dependents();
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
