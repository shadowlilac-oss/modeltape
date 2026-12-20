"""Backward CUDA kernel emitter for FUSED_ELEMWISE_BWD subgraphs (flat 256-bit & row-reduce dispatch)."""

from __future__ import annotations

from modeltape.codegen.elemwise.compile import (
    COMMON_EW_HELPERS,
    GeneratedElemwiseKernel,
    dropout_base_salt,
    make_bwd_kernel_name,
)
from modeltape.codegen.elemwise.emit_bwd_row import BwdSpec, emit_non_rn_bwd_body, emit_row_reduce_bwd
from modeltape.codegen.elemwise.expr_ir import (
    classify_input_specs,
    classify_inputs,
    cuda_load_scalar_expr,
    cuda_ptr_type,
    dy_unpack,
    dy_vec_decl,
    emit_two_lane_eval,
    unpack_pair_lines,
    vec_load_decl,
)
from modeltape.ir.passes.fuse_elemwise import SubOp
from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind


def _emit_flat_bwd(spec: BwdSpec) -> GeneratedElemwiseKernel:
    """Pure pointwise backward without 1D reductions (256-bit flat streaming)."""
    all_in_idx = spec.all_in_idx
    has_row1d_in = any(spec.in_kinds[i] == "row1d" for i in all_in_idx)
    vec_cond = "bi < n_blk" if not has_row1d_in else "(bi < n_blk) && ((D & 15) == 0)"
    vec_loads = "\n".join(
        [dy_vec_decl(spec.dy_dtype, "pos0", "        ")]
        + [vec_load_decl(i, spec.in_dtypes[i], spec.in_kinds[i], "pos0", "c0", "        ") for i in all_in_idx]
    )
    grad_decls = "\n".join(
        f"        float f_g{k}[16];" if spec.in_dtypes[k] == "f32" else f"        u32x8 pk_g{k};"
        for k in spec.full_grads
    )
    bs = dropout_base_salt(spec.sub_ops)
    eval_body = emit_non_rn_bwd_body(spec, bs)

    pair_chunks: list[str] = []
    for p in range(8):
        fld = f"x{p}"
        i0, i1 = 2 * p, 2 * p + 1
        blk = ["        {"]
        blk.append(dy_unpack(spec.dy_dtype, fld, i0, i1, "            "))
        blk.extend(unpack_pair_lines(all_in_idx, spec.in_dtypes, spec.in_kinds, fld, i0, i1, "            "))
        for k in spec.full_grads:
            blk.append(f"            float _ga{k}, _gb{k};")
        caps = [(f"g{k}", f"_ga{k}", f"_gb{k}") for k in spec.full_grads]
        ea = ["float _dy_v = _dya;"] + ([f"int64_t _ew_pos = pos0 + {i0};"] if spec.has_dropout else [])
        eb = ["float _dy_v = _dyb;"] + ([f"int64_t _ew_pos = pos0 + {i1};"] if spec.has_dropout else [])
        blk.extend(
            emit_two_lane_eval(
                all_in_idx,
                eval_body,
                caps,
                "            ",
                extra_a=ea,
                extra_b=eb,
            )
        )
        for k in spec.full_grads:
            if spec.in_dtypes[k] == "f32":
                blk.append(f"            f_g{k}[{i0}] = _ga{k}; f_g{k}[{i1}] = _gb{k};")
            else:
                blk.append(f"            pk_g{k}.{fld} = f32x2_to_bf16x2(_ga{k}, _gb{k});")
        blk.append("        }")
        pair_chunks.append("\n".join(blk))

    vec_stores = "\n".join(
        f"        ew_store_f32_16(grad_{k} + pos0, f_g{k});"
        if spec.in_dtypes[k] == "f32"
        else f"        ew_store_bf16_16_pk(grad_{k} + pos0, pk_g{k});"
        for k in spec.full_grads
    )

    sc_loads = "\n".join(
        f"            float v{i} = {cuda_load_scalar_expr(i, spec.in_dtypes[i], spec.in_kinds[i])};" for i in all_in_idx
    )
    sc_pos = ["            int64_t _ew_pos = pos;"] if spec.has_dropout else []
    sc_body = "\n".join(
        [f"            float _dy_v = {spec.dy_scalar_load};"] + sc_pos + ["            " + ln for ln in eval_body]
    )
    sc_stores = "\n".join(
        f"            grad_{k}[pos] = g{k};"
        if spec.in_dtypes[k] == "f32"
        else f"            grad_{k}[pos] = __float2bfloat16(g{k});"
        for k in spec.full_grads
    )
    tail_block = (
        f"""    }} else if (bi == n_blk) {{
        for (int64_t pos = n_blk << 4; pos < N; ++pos) {{
            int c = (int)(pos % D);
{sc_loads}
{sc_body}
{sc_stores}
        }}
    }}"""
        if not has_row1d_in
        else f"""    }} else {{
        int64_t base = bi << 4;
        for (int k = 0; k < 16; ++k) {{
            int64_t pos = base + k;
            if (pos >= N) return;
            int c = (int)(pos % D);
{sc_loads}
{sc_body}
{sc_stores}
        }}
    }}"""
    )

    src = f"""{COMMON_EW_HELPERS}
extern "C" __global__ void {spec.kname}({spec.in_params}, {spec.out_params}, int64_t N, int D) {{
    int64_t n_blk = N >> 4;
    int64_t bi = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if ({vec_cond}) {{
        int64_t pos0 = bi << 4;
        int c0 = (int)(pos0 % D);
{vec_loads}
{grad_decls}
{chr(10).join(pair_chunks)}
{vec_stores}
{tail_block}
}}
"""
    return GeneratedElemwiseKernel(spec.kname, src, is_row_reduce=False, has_dropout=spec.has_dropout)


def build_bwd_input_metadata(
    node: Node,
    sub_ops: list[SubOp],
    fwd_ins,
    dy_val,
):
    """Resolve full vs pruned backward forward-input metadata (shared by emit_bwd & emit_quant_sink)."""
    if "_bwd_all_in_shapes" in node.attrs:
        all_shapes = node.attrs["_bwd_all_in_shapes"]
        all_dtypes = node.attrs["_bwd_all_in_dtypes"]
        in_kinds, in_dtypes = classify_input_specs(all_shapes, all_dtypes, dy_val.shape)
        n_ext = len(all_shapes)
        raw_recon = node.attrs.get("_bwd_out_recon")
        if raw_recon is not None:
            fout_idx = n_ext + len(sub_ops)
            # Extend kinds/dtypes up to fout_idx so all existing list-indexed codegen works verbatim
            while len(in_kinds) < fout_idx:
                in_kinds.append("full")
                in_dtypes.append(dy_val.dtype)
            fout_dt = fwd_ins[0].dtype if fwd_ins else dy_val.dtype
            in_kinds.append("full")
            in_dtypes.append(fout_dt)
            kept_in_idx: tuple[int, ...] = (fout_idx,)
            needed_sub_idx: tuple[int, ...] | None = ()
            out_recon = (int(raw_recon[0]), float(raw_recon[1]), str(raw_recon[2]), fout_idx)
            in_param_list = [f"{cuda_ptr_type(fout_dt, True)} in{fout_idx}"]
            extra_tag = f"recon_{raw_recon[0]}_{float(raw_recon[1]):.9g}_{raw_recon[2]}"
        else:
            kept_in_idx = tuple(int(i) for i in node.attrs["_bwd_fwd_in_slots"])
            needed_sub_idx = tuple(int(i) for i in node.attrs.get("_bwd_needed_sub_idx", ()))
            out_recon = None
            in_param_list = [f"{cuda_ptr_type(in_dtypes[i], True)} in{i}" for i in kept_in_idx]
            extra_tag = f"kept_{list(kept_in_idx)}_{list(needed_sub_idx)}"
        n_slots = n_ext + len(sub_ops)
    else:
        in_kinds, in_dtypes = classify_inputs(fwd_ins, dy_val.shape)
        n_ext = len(fwd_ins)
        kept_in_idx = tuple(range(n_ext))
        needed_sub_idx = None
        out_recon = None
        in_param_list = [f"{cuda_ptr_type(iv.dtype, True)} in{i}" for i, iv in enumerate(fwd_ins)]
        extra_tag = ""
        n_slots = n_ext + len(sub_ops)
    return in_kinds, in_dtypes, kept_in_idx, needed_sub_idx, out_recon, in_param_list, n_slots, extra_tag


def generate_fused_elemwise_bwd(node: Node) -> GeneratedElemwiseKernel:
    """Emit exact symbolic reverse-mode 256-bit SM121A CUDA backward kernel for FUSED_ELEMWISE_BWD."""
    sub_ops: list[SubOp] = node.attrs["sub_ops"]
    out_slot: int = node.attrs["out_slot"]
    has_rn: bool = any(s.op in (OpKind.RMSNORM, OpKind.LAYERNORM) for s in sub_ops)
    has_dropout: bool = any(s.op == OpKind.DROPOUT for s in sub_ops)
    diff_indices: list[int] = list(node.attrs["diff_indices"])
    dy_val = node.inputs[0]
    fwd_ins = node.inputs[1:]

    in_kinds, in_dtypes, kept_in_idx, needed_sub_idx, out_recon, in_param_list, n_slots, extra_tag = (
        build_bwd_input_metadata(node, sub_ops, fwd_ins, dy_val)
    )
    row1d_grads = [k for k in diff_indices if in_kinds[k] == "row1d"]
    full_grads = [k for k in diff_indices if in_kinds[k] != "row1d"]
    is_row_reduce = has_rn or (len(row1d_grads) > 0)

    kname = make_bwd_kernel_name(has_rn, dy_val.dtype, diff_indices, in_kinds, in_dtypes, sub_ops, extra_tag=extra_tag)
    in_params = ", ".join(
        [f"{cuda_ptr_type(dy_val.dtype, True)} dy"]
        + in_param_list
        + (["const uint32_t* __restrict__ rng_state", "uint32_t dropout_base_salt"] if has_dropout else [])
    )
    out_params = ", ".join(
        f"{'float* __restrict__' if in_kinds[k] == 'row1d' else cuda_ptr_type(in_dtypes[k], False)} grad_{k}"
        for k in diff_indices
    )
    spec = BwdSpec(
        kname=kname,
        in_params=in_params,
        out_params=out_params,
        dy_dtype=dy_val.dtype,
        sub_ops=sub_ops,
        out_slot=out_slot,
        has_rn=has_rn,
        has_dropout=has_dropout,
        diff_indices=diff_indices,
        in_kinds=in_kinds,
        in_dtypes=in_dtypes,
        full_grads=full_grads,
        row1d_grads=row1d_grads,
        g_init_lines=[f"float g{s} = 0.0f;" for s in range(n_slots)],
        kept_in_idx=kept_in_idx,
        needed_sub_idx=needed_sub_idx,
        out_recon=out_recon,
    )

    if not is_row_reduce:
        return _emit_flat_bwd(spec)
    return emit_row_reduce_bwd(spec)
