"""Forward CUDA kernel emitters for FUSED_ELEMWISE subgraphs (flat 256-bit & 1-pass RMSNorm)."""

from __future__ import annotations

from modeltape.codegen.elemwise.compile import (
    COMMON_EW_HELPERS,
    GeneratedElemwiseKernel,
    make_fwd_kernel_name,
)
from modeltape.codegen.elemwise.expr_ir import (
    RmsNormFwdPlan,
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
from modeltape.ir.passes.fuse_elemwise import SubOp
from modeltape.ir.graph import Node


def _emit_flat_fwd(
    kname: str,
    params: str,
    out_ptr: str,
    out_dt: str,
    out_slot: int,
    sub_ops: list[SubOp],
    in_kinds: list[str],
    in_dtypes: list[str],
) -> GeneratedElemwiseKernel:
    """Emit flat 256-bit streaming forward kernel without row reductions."""
    all_in_idx = list(range(len(in_kinds)))
    has_row1d = any(k == "row1d" for k in in_kinds)
    vec_cond = "bi < n_blk" if not has_row1d else "(bi < n_blk) && ((D & 15) == 0)"
    vec_loads = "\n".join(vec_load_decl(i, in_dtypes[i], in_kinds[i], "pos0", "c0", "        ") for i in all_in_idx)
    out_decl = "        float f_out[16];" if out_dt == "f32" else "        u32x8 pk_out;"
    fwd_ops_lines = [emit_pointwise_fwd(s) for s in sub_ops]

    pair_chunks: list[str] = []
    for p in range(8):
        fld = f"x{p}"
        i0, i1 = 2 * p, 2 * p + 1
        blk: list[str] = ["        {"]
        blk.extend(unpack_pair_lines(all_in_idx, in_dtypes, in_kinds, fld, i0, i1, "            "))
        blk.append("            float _o0, _o1;")
        blk.extend(emit_two_lane_eval(all_in_idx, fwd_ops_lines, [(f"v{out_slot}", "_o0", "_o1")], "            "))
        if out_dt == "f32":
            blk.append(f"            f_out[{i0}] = _o0; f_out[{i1}] = _o1;")
        else:
            blk.append(f"            pk_out.{fld} = f32x2_to_bf16x2(_o0, _o1);")
        blk.append("        }")
        pair_chunks.append("\n".join(blk))

    vec_store = (
        "        ew_store_f32_16(out + pos0, f_out);"
        if out_dt == "f32"
        else "        ew_store_bf16_16_pk(out + pos0, pk_out);"
    )

    scalar_loads = "\n".join(
        f"        float v{i} = {cuda_load_scalar_expr(i, in_dtypes[i], in_kinds[i])};" for i in all_in_idx
    )
    scalar_body = "\n".join("        " + ln for ln in fwd_ops_lines)
    scalar_store = (
        f"        out[pos] = v{out_slot};"
        if out_dt == "f32"
        else f"        out[pos] = __float2bfloat16(v{out_slot});"
    )

    tail_block = (
        f"""    }} else if (bi == n_blk) {{
        for (int64_t pos = n_blk << 4; pos < N; ++pos) {{
            int c = (int)(pos % D);
{scalar_loads}
{scalar_body}
{scalar_store}
        }}
    }}"""
        if not has_row1d
        else f"""    }} else {{
        int64_t base = bi << 4;
        for (int k = 0; k < 16; ++k) {{
            int64_t pos = base + k;
            if (pos >= N) return;
            int c = (int)(pos % D);
{scalar_loads}
{scalar_body}
{scalar_store}
        }}
    }}"""
    )

    src = f"""{COMMON_EW_HELPERS}
extern "C" __global__ void {kname}({params}, {out_ptr} out, int64_t N, int D) {{
    int64_t n_blk = N >> 4;
    int64_t bi = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if ({vec_cond}) {{
        int64_t pos0 = bi << 4;
        int c0 = (int)(pos0 % D);
{vec_loads}
{out_decl}
{chr(10).join(pair_chunks)}
{vec_store}
{tail_block}
}}
"""
    return GeneratedElemwiseKernel(kname, src, is_row_reduce=False)


def _emit_rmsnorm_reg_cache_fwd(
    plan: RmsNormFwdPlan,
    out_dt: str,
    out_slot: int,
    in_kinds: list[str],
    in_dtypes: list[str],
    pre_active_lines: list[str],
    post_ops_lines: list[str],
    rn_w_expr: str,
) -> str:
    """Emit 1-pass register-cached RMSNorm path (D <= 4096 && D % 16 == 0 -> ZERO double DRAM reads!)."""
    if not plan.can_1pass_reg:
        return ""

    # Declare shared external inputs outside tid<n_blk so they survive across block_reduce_sum_256!
    shared_decls = []
    for i in plan.shared_ext_ins:
        if in_kinds[i] == "scalar":
            shared_decls.append(f"        float s_in{i} = 0.0f;")
        else:
            shared_decls.append(f"        u32x8 pk_in{i};")
    rnx_decls = "        float " + ", ".join(f"_rnx{k} = 0.0f" for k in range(16)) + ";"

    p1_loads = []
    for i in plan.pre_ext_ins:
        if i in plan.shared_ext_ins:
            if in_kinds[i] == "scalar":
                expr = f"in{i}[0]" if in_dtypes[i] == "f32" else f"__bfloat162float(in{i}[0])"
                p1_loads.append(f"            s_in{i} = {expr};")
            else:
                ptr_e = f"in{i} + c0" if in_kinds[i] == "row1d" else f"in{i} + pos0"
                p1_loads.append(f"            pk_in{i} = ew_load_bf16_16_pk({ptr_e});")
        else:
            p1_loads.append(vec_load_decl(i, in_dtypes[i], in_kinds[i], "pos0", "c0", "            "))

    p1_pairs = []
    for p in range(8):
        fld = f"x{p}"
        i0, i1 = 2 * p, 2 * p + 1
        blk = ["            {"]
        blk.extend(unpack_pair_lines(plan.pre_ext_ins, in_dtypes, in_kinds, fld, i0, i1, "                "))
        blk.extend(
            emit_two_lane_eval(
                plan.pre_ext_ins, pre_active_lines, [(f"v{plan.rn_x_slot}", f"_rnx{i0}", f"_rnx{i1}")], "                "
            )
        )
        blk.append(f"                sq = __fmaf_rn(_rnx{i0}, _rnx{i0}, __fmaf_rn(_rnx{i1}, _rnx{i1}, sq));")
        blk.append("            }")
        p1_pairs.append("\n".join(blk))

    p2_loads = [
        vec_load_decl(i, in_dtypes[i], in_kinds[i], "pos0", "c0", "            ") for i in plan.post_only_ext_ins
    ]
    p2_out_decl = "            float f_out[16];" if out_dt == "f32" else "            u32x8 pk_out;"
    p2_pairs = []
    for p in range(8):
        fld = f"x{p}"
        i0, i1 = 2 * p, 2 * p + 1
        blk = ["            {"]
        blk.extend(unpack_pair_lines(plan.post_ext_ins, in_dtypes, in_kinds, fld, i0, i1, "                "))
        blk.append("                float _o0, _o1;")
        rn_line_a = [f"float v{plan.rn_out_slot} = _rnx{i0} * rstd * {rn_w_expr};"]
        rn_line_b = [f"float v{plan.rn_out_slot} = _rnx{i1} * rstd * {rn_w_expr};"]
        blk.extend(
            emit_two_lane_eval(
                plan.post_ext_ins,
                post_ops_lines,
                [(f"v{out_slot}", "_o0", "_o1")],
                "                ",
                extra_a=rn_line_a,
                extra_b=rn_line_b,
            )
        )
        if out_dt == "f32":
            blk.append(f"                f_out[{i0}] = _o0; f_out[{i1}] = _o1;")
        else:
            blk.append(f"                pk_out.{fld} = f32x2_to_bf16x2(_o0, _o1);")
        blk.append("            }")
        p2_pairs.append("\n".join(blk))

    p2_store = (
        "            ew_store_f32_16(out + pos0, f_out);"
        if out_dt == "f32"
        else "            ew_store_bf16_16_pk(out + pos0, pk_out);"
    )

    return f"""    if (n_blk <= 256 && rem_start == D) {{
{chr(10).join(shared_decls)}
{rnx_decls}
        float sq = 0.0f;
        if (tid < n_blk) {{
            int c0 = tid << 4;
            int64_t pos0 = row_off + c0;
{chr(10).join(p1_loads)}
{chr(10).join(p1_pairs)}
        }}
        sq = block_reduce_sum_256(sq);
        float rstd = fast_rsqrt_f32(sq / (float)D + {f32_lit(plan.eps)});
        if (tid < n_blk) {{
            int c0 = tid << 4;
            int64_t pos0 = row_off + c0;
{chr(10).join(p2_loads)}
{p2_out_decl}
{chr(10).join(p2_pairs)}
{p2_store}
        }}
        return;
    }}
"""


def _emit_rmsnorm_fwd(
    kname: str,
    params: str,
    out_ptr: str,
    out_dt: str,
    out_slot: int,
    sub_ops: list[SubOp],
    in_kinds: list[str],
    in_dtypes: list[str],
) -> GeneratedElemwiseKernel:
    """Emit row-reduction fused forward kernel (1-pass register cache + general 256-bit streaming)."""
    n_ext = len(in_kinds)
    all_in_idx = list(range(n_ext))
    plan = analyze_rmsnorm_fwd(sub_ops, n_ext, in_dtypes, in_kinds)

    pre_active_lines = [emit_pointwise_fwd(s) for s in plan.pre_ops_active]
    post_ops_lines = [emit_pointwise_fwd(s) for s in (plan.pre_ops_deferred + plan.post_ops)]
    rn_w_expr = f"v{plan.rn_w_slot}" if plan.rn_w_slot is not None else "1.0f"

    reg_cache_code = _emit_rmsnorm_reg_cache_fwd(
        plan, out_dt, out_slot, in_kinds, in_dtypes, pre_active_lines, post_ops_lines, rn_w_expr
    )

    # General 256-bit streaming + predicated tail path (for D > 4096 or D % 16 != 0)
    gen_p1_loads = "\n".join(
        vec_load_decl(i, in_dtypes[i], in_kinds[i], "pos0", "c0", "        ") for i in plan.pre_ext_ins
    )
    gen_p1_pairs = emit_sq_pairs(
        plan.pre_ext_ins, in_dtypes, in_kinds, pre_active_lines, f"v{plan.rn_x_slot}", "        "
    )

    gen_p2_loads = "\n".join(vec_load_decl(i, in_dtypes[i], in_kinds[i], "pos0", "c0", "        ") for i in all_in_idx)
    gen_p2_out_decl = "        float f_out[16];" if out_dt == "f32" else "        u32x8 pk_out;"
    all_pre_lines = [emit_pointwise_fwd(s) for s in plan.pre_ops]
    all_post_lines = [emit_pointwise_fwd(s) for s in plan.post_ops]
    full_p2_body = (
        all_pre_lines
        + [f"float v{plan.rn_out_slot} = v{plan.rn_x_slot} * rstd * {rn_w_expr};"]
        + all_post_lines
    )
    gen_p2_pairs = []
    for p in range(8):
        fld = f"x{p}"
        i0, i1 = 2 * p, 2 * p + 1
        blk = ["        {"]
        blk.extend(unpack_pair_lines(all_in_idx, in_dtypes, in_kinds, fld, i0, i1, "            "))
        blk.append("            float _o0, _o1;")
        blk.extend(emit_two_lane_eval(all_in_idx, full_p2_body, [(f"v{out_slot}", "_o0", "_o1")], "            "))
        if out_dt == "f32":
            blk.append(f"            f_out[{i0}] = _o0; f_out[{i1}] = _o1;")
        else:
            blk.append(f"            pk_out.{fld} = f32x2_to_bf16x2(_o0, _o1);")
        blk.append("        }")
        gen_p2_pairs.append("\n".join(blk))
    gen_p2_store = (
        "        ew_store_f32_16(out + pos0, f_out);"
        if out_dt == "f32"
        else "        ew_store_bf16_16_pk(out + pos0, pk_out);"
    )

    sc_p1_loads = "\n".join(
        f"        float v{i} = {cuda_load_scalar_expr(i, in_dtypes[i], in_kinds[i])};" for i in plan.pre_ext_ins
    )
    sc_p1_body = "\n".join("        " + ln for ln in pre_active_lines)
    sc_p2_loads = "\n".join(
        f"        float v{i} = {cuda_load_scalar_expr(i, in_dtypes[i], in_kinds[i])};" for i in all_in_idx
    )
    sc_p2_body = "\n".join("        " + ln for ln in full_p2_body)
    sc_p2_store = (
        f"        out[pos] = v{out_slot};" if out_dt == "f32" else f"        out[pos] = __float2bfloat16(v{out_slot});"
    )

    src = f"""{COMMON_EW_HELPERS}
extern "C" __global__ void {kname}({params}, {out_ptr} out, int64_t rows, int D) {{
    int64_t row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    int64_t row_off = row * (int64_t)D;
    int n_blk = D >> 4;
    int rem_start = n_blk << 4;

{reg_cache_code}    float sq = 0.0f;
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
        sq = __fmaf_rn(v{plan.rn_x_slot}, v{plan.rn_x_slot}, sq);
    }}
    sq = block_reduce_sum_256(sq);
    float rstd = fast_rsqrt_f32(sq / (float)D + {f32_lit(plan.eps)});

    for (int blk = tid; blk < n_blk; blk += 256) {{
        int c0 = blk << 4;
        int64_t pos0 = row_off + c0;
{gen_p2_loads}
{gen_p2_out_decl}
{chr(10).join(gen_p2_pairs)}
{gen_p2_store}
    }}
    for (int c = rem_start + tid; c < D; c += 256) {{
        int64_t pos = row_off + c;
{sc_p2_loads}
{sc_p2_body}
{sc_p2_store}
    }}
}}
"""
    return GeneratedElemwiseKernel(kname, src, is_row_reduce=True)


def generate_fused_elemwise_fwd(node: Node) -> GeneratedElemwiseKernel:
    """Emit a single-pass 256-bit SM121A CUDA kernel for an arbitrary FUSED_ELEMWISE forward subgraph."""
    sub_ops: list[SubOp] = node.attrs["sub_ops"]
    out_slot: int = node.attrs["out_slot"]
    has_rn: bool = bool(node.attrs.get("has_rmsnorm", False))
    anchor_shape = node.outputs[0].shape
    out_dt = node.outputs[0].dtype

    in_kinds, in_dtypes = classify_inputs(node.inputs, anchor_shape)
    kname = make_fwd_kernel_name(has_rn, out_dt, in_kinds, node.inputs, sub_ops)
    params = ", ".join(f"{cuda_ptr_type(iv.dtype, True)} in{i}" for i, iv in enumerate(node.inputs))
    out_ptr = cuda_ptr_type(out_dt, False)

    if not has_rn:
        return _emit_flat_fwd(kname, params, out_ptr, out_dt, out_slot, sub_ops, in_kinds, in_dtypes)
    return _emit_rmsnorm_fwd(kname, params, out_ptr, out_dt, out_slot, sub_ops, in_kinds, in_dtypes)
