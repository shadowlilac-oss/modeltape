"""Auto-generates 0-spill 256-bit SM121A CUDA kernels (fwd + exact bwd) for arbitrary FUSED_ELEMWISE subgraphs."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from modeltape.ir.fuse_elemwise import SubOp
from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind


@dataclass(frozen=True)
class GeneratedElemwiseKernel:
    kernel_name: str
    cuda_source: str
    is_row_reduce: bool


def _emit_pointwise_fwd(s: SubOp) -> str:
    o = f"v{s.out_slot}"
    ins = [f"v{i}" for i in s.in_slots]
    match s.op:
        case OpKind.ADD:     return f"float {o} = {ins[0]} + {ins[1]};"
        case OpKind.SUB:     return f"float {o} = {ins[0]} - {ins[1]};"
        case OpKind.MUL:     return f"float {o} = {ins[0]} * {ins[1]};"
        case OpKind.DIV:     return f"float {o} = {ins[0]} / ({ins[1]} + 1e-12f);"
        case OpKind.NEG:     return f"float {o} = -{ins[0]};"
        case OpKind.SCALE:   return f"float {o} = {ins[0]} * {float(s.attrs['scale']):.9g}f;"
        case OpKind.POW:     return f"float {o} = powf({ins[0]}, {float(s.attrs['exp']):.9g}f);"
        case OpKind.EXP:     return f"float {o} = expf({ins[0]});"
        case OpKind.LOG:     return f"float {o} = logf(fmaxf({ins[0]}, 1e-12f));"
        case OpKind.SQRT:    return f"float {o} = sqrtf(fmaxf({ins[0]}, 0.0f));"
        case OpKind.RSQRT:   return f"float {o} = fast_rsqrt_f32(fmaxf({ins[0]}, 1e-12f));"
        case OpKind.SILU:    return f"float {o} = fast_silu_f32({ins[0]});"
        case OpKind.GELU:    return f"float {o} = fast_gelu_f32({ins[0]});"
        case OpKind.RELU:    return f"float {o} = fmaxf({ins[0]}, 0.0f);"
        case OpKind.SIGMOID: return f"float {o} = fast_sigmoid_f32({ins[0]});"
        case OpKind.TANH:    return f"float {o} = fast_tanh_f32({ins[0]});"
        case OpKind.CLAMP:
            lo = float(s.attrs.get("min", -1e9))
            hi = float(s.attrs.get("max", 1e9))
            return f"float {o} = fminf(fmaxf({ins[0]}, {lo:.9g}f), {hi:.9g}f);"
        case OpKind.CAST:    return f"float {o} = {ins[0]};"
        case _:
            raise ValueError(f"Unsupported pointwise op in codegen: {s.op}")


def _emit_pointwise_bwd(s: SubOp) -> list[str]:
    g = f"g{s.out_slot}"
    ins = [f"v{i}" for i in s.in_slots]
    gs = [f"g{i}" for i in s.in_slots]
    match s.op:
        case OpKind.ADD:
            return [f"{gs[0]} += {g};", f"{gs[1]} += {g};"]
        case OpKind.SUB:
            return [f"{gs[0]} += {g};", f"{gs[1]} -= {g};"]
        case OpKind.MUL:
            return [f"{gs[0]} += {g} * {ins[1]};", f"{gs[1]} += {g} * {ins[0]};"]
        case OpKind.DIV:
            return [
                f"float _inv_{s.out_slot} = 1.0f / ({ins[1]} + 1e-12f);",
                f"{gs[0]} += {g} * _inv_{s.out_slot};",
                f"{gs[1]} -= {g} * {ins[0]} * _inv_{s.out_slot} * _inv_{s.out_slot};",
            ]
        case OpKind.NEG:
            return [f"{gs[0]} -= {g};"]
        case OpKind.SCALE:
            sc = float(s.attrs["scale"])
            return [f"{gs[0]} += {g} * {sc:.9g}f;"]
        case OpKind.POW:
            p = float(s.attrs["exp"])
            return [f"{gs[0]} += {g} * {p:.9g}f * powf({ins[0]}, {p - 1.0:.9g}f);"]
        case OpKind.EXP:
            return [f"{gs[0]} += {g} * v{s.out_slot};"]
        case OpKind.LOG:
            return [f"{gs[0]} += {g} / fmaxf({ins[0]}, 1e-12f);"]
        case OpKind.SQRT:
            return [f"{gs[0]} += {g} * 0.5f * fast_rsqrt_f32(fmaxf({ins[0]}, 1e-12f));"]
        case OpKind.RSQRT:
            return [f"{gs[0]} -= {g} * 0.5f * v{s.out_slot} * v{s.out_slot} * v{s.out_slot};"]
        case OpKind.SILU:
            return [
                f"float _sig_{s.out_slot} = fast_sigmoid_f32({ins[0]});",
                f"{gs[0]} += {g} * (_sig_{s.out_slot} * (1.0f + {ins[0]} * (1.0f - _sig_{s.out_slot})));",
            ]
        case OpKind.GELU:
            return [f"{gs[0]} += {g} * fast_gelu_bwd_f32({ins[0]});"]
        case OpKind.RELU:
            return [f"{gs[0]} += ({ins[0]} > 0.0f) ? {g} : 0.0f;"]
        case OpKind.SIGMOID:
            return [f"{gs[0]} += {g} * v{s.out_slot} * (1.0f - v{s.out_slot});"]
        case OpKind.TANH:
            return [f"{gs[0]} += {g} * (1.0f - v{s.out_slot} * v{s.out_slot});"]
        case OpKind.CLAMP:
            lo = float(s.attrs.get("min", -1e9))
            hi = float(s.attrs.get("max", 1e9))
            return [f"{gs[0]} += ({ins[0]} >= {lo:.9g}f && {ins[0]} <= {hi:.9g}f) ? {g} : 0.0f;"]
        case OpKind.CAST:
            return [f"{gs[0]} += {g};"]
        case _:
            raise ValueError(f"Unsupported pointwise bwd op: {s.op}")


def _cuda_load_expr(idx: int, dtype: str, kind: str) -> str:
    if kind == "scalar":
        return f"in{idx}[0]" if dtype == "f32" else f"__bfloat162float(in{idx}[0])"
    if kind == "row1d":
        return f"in{idx}[c]" if dtype == "f32" else f"__bfloat162float(in{idx}[c])"
    return f"in{idx}[pos]" if dtype == "f32" else f"__bfloat162float(in{idx}[pos])"


def _cuda_ptr_type(dtype: str, const: bool = True) -> str:
    base = "float" if dtype == "f32" else "__nv_bfloat16"
    return f"const {base}* __restrict__" if const else f"{base}* __restrict__"


def generate_fused_elemwise_fwd(node: Node) -> GeneratedElemwiseKernel:
    """Emit a single-pass SM121A CUDA kernel for an arbitrary FUSED_ELEMWISE forward subgraph."""
    sub_ops: list[SubOp] = node.attrs["sub_ops"]
    out_slot: int = node.attrs["out_slot"]
    has_rn: bool = bool(node.attrs.get("has_rmsnorm", False))
    anchor_shape = node.outputs[0].shape
    d_last = anchor_shape[-1] if anchor_shape else 1
    out_dt = node.outputs[0].dtype

    in_kinds: list[str] = []
    for iv in node.inputs:
        if iv.shape in ((), (1,)):
            in_kinds.append("scalar")
        elif len(iv.shape) == 1 and iv.shape[0] == d_last and len(anchor_shape) > 1:
            in_kinds.append("row1d")
        else:
            in_kinds.append("full")

    sig_str = f"fwd_{has_rn}_{out_dt}_" + "_".join(
        f"{k}:{v.dtype}" for k, v in zip(in_kinds, node.inputs)
    ) + "_" + "_".join(f"{s.op.name}{s.in_slots}{sorted(s.attrs.items())}" for s in sub_ops)
    h = hashlib.sha256(sig_str.encode()).hexdigest()[:10]
    kname = f"mt_ew_fwd_{h}"

    params = ", ".join(
        f"{_cuda_ptr_type(iv.dtype, True)} in{i}" for i, iv in enumerate(node.inputs)
    )
    out_ptr = _cuda_ptr_type(out_dt, False)

    if not has_rn:
        # Pure pointwise: flat coalesced loop (4 elems/thread -> high ILP, 0 spills)
        body_lines = [
            f"        float v{i} = {_cuda_load_expr(i, iv.dtype, in_kinds[i])};"
            for i, iv in enumerate(node.inputs)
        ]
        for s in sub_ops:
            body_lines.append("        " + _emit_pointwise_fwd(s))
        store = (
            f"        out[pos] = v{out_slot};"
            if out_dt == "f32"
            else f"        out[pos] = __float2bfloat16(v{out_slot});"
        )
        body_lines.append(store)
        body = "\n".join(body_lines)
        src = f"""#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx_math.cuh"

extern "C" __global__ void {kname}({params}, {out_ptr} out, int64_t N, int D) {{
    int64_t idx = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {{
        int64_t pos = idx + k;
        if (pos >= N) return;
        int c = (int)(pos % D);
{body}
    }}
}}
"""
        return GeneratedElemwiseKernel(kname, src, is_row_reduce=False)

    # Row-reduction fused kernel (1 CTA of 256 threads per row: pre-ops -> RMSNorm -> post-ops in 1 DRAM pass!)
    rn_idx = next(i for i, s in enumerate(sub_ops) if s.op == OpKind.RMSNORM)
    pre_ops = sub_ops[:rn_idx]
    rn_op = sub_ops[rn_idx]
    post_ops = sub_ops[rn_idx + 1 :]
    eps = float(rn_op.attrs.get("eps", 1e-6))

    load_lines = "\n".join(
        f"        float v{i} = {_cuda_load_expr(i, iv.dtype, in_kinds[i])};"
        for i, iv in enumerate(node.inputs)
    )
    pre_lines = "\n".join("        " + _emit_pointwise_fwd(s) for s in pre_ops)
    post_lines = "\n".join("        " + _emit_pointwise_fwd(s) for s in post_ops)
    rn_x = f"v{rn_op.in_slots[0]}"
    rn_w = f"v{rn_op.in_slots[1]}" if len(rn_op.in_slots) > 1 else "1.0f"
    rn_out = f"v{rn_op.out_slot}"
    store_line = (
        f"        out[pos] = v{out_slot};"
        if out_dt == "f32"
        else f"        out[pos] = __float2bfloat16(v{out_slot});"
    )

    src = f"""#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx_math.cuh"
#include "common/reduce.cuh"

extern "C" __global__ void {kname}({params}, {out_ptr} out, int64_t rows, int D) {{
    int64_t row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    __shared__ float s_rstd;

    float sq = 0.0f;
    for (int c = tid; c < D; c += blockDim.x) {{
        int64_t pos = row * (int64_t)D + c;
{load_lines}
{pre_lines}
        sq = __fmaf_rn({rn_x}, {rn_x}, sq);
    }}
    sq = block_reduce_sum_256(sq);
    if (tid == 0) s_rstd = fast_rsqrt_f32(sq / (float)D + {eps:.9g}f);
    __syncthreads();
    float rstd = s_rstd;

    for (int c = tid; c < D; c += blockDim.x) {{
        int64_t pos = row * (int64_t)D + c;
{load_lines}
{pre_lines}
        float {rn_out} = {rn_x} * rstd * {rn_w};
{post_lines}
{store_line}
    }}
}}
"""
    return GeneratedElemwiseKernel(kname, src, is_row_reduce=True)


def generate_fused_elemwise_bwd(node: Node) -> GeneratedElemwiseKernel:
    """Emit exact symbolic reverse-mode SM121A CUDA backward kernel for FUSED_ELEMWISE_BWD."""
    sub_ops: list[SubOp] = node.attrs["sub_ops"]
    out_slot: int = node.attrs["out_slot"]
    has_rn: bool = bool(node.attrs.get("has_rmsnorm", False))
    diff_indices: list[int] = list(node.attrs["diff_indices"])
    dy_val = node.inputs[0]
    fwd_ins = node.inputs[1:]
    anchor_shape = dy_val.shape
    d_last = anchor_shape[-1] if anchor_shape else 1

    in_kinds: list[str] = []
    for iv in fwd_ins:
        if iv.shape in ((), (1,)):
            in_kinds.append("scalar")
        elif len(iv.shape) == 1 and iv.shape[0] == d_last and len(anchor_shape) > 1:
            in_kinds.append("row1d")
        else:
            in_kinds.append("full")

    sig_str = f"bwd_{has_rn}_{dy_val.dtype}_{diff_indices}_" + "_".join(
        f"{k}:{v.dtype}" for k, v in zip(in_kinds, fwd_ins)
    ) + "_" + "_".join(f"{s.op.name}{s.in_slots}{sorted(s.attrs.items())}" for s in sub_ops)
    h = hashlib.sha256(sig_str.encode()).hexdigest()[:10]
    kname = f"mt_ew_bwd_{h}"

    n_slots = len(fwd_ins) + len(sub_ops)
    in_params = ", ".join(
        [f"{_cuda_ptr_type(dy_val.dtype, True)} dy"]
        + [f"{_cuda_ptr_type(iv.dtype, True)} in{i}" for i, iv in enumerate(fwd_ins)]
    )
    out_params = ", ".join(
        f"{'float* __restrict__' if in_kinds[k] == 'row1d' else _cuda_ptr_type(fwd_ins[k].dtype, False)} grad_{k}"
        for k in diff_indices
    )
    load_lines = "\n".join(
        f"        float v{i} = {_cuda_load_expr(i, iv.dtype, in_kinds[i])};"
        for i, iv in enumerate(fwd_ins)
    )
    g_inits = "\n".join(f"        float g{s} = 0.0f;" for s in range(n_slots))
    dy_load = "dy[pos]" if dy_val.dtype == "f32" else "__bfloat162float(dy[pos])"

    if not has_rn:
        fwd_lines = "\n".join("        " + _emit_pointwise_fwd(s) for s in sub_ops)
        bwd_lines = [f"        g{out_slot} = {dy_load};"]
        for s in reversed(sub_ops):
            for ln in _emit_pointwise_bwd(s):
                bwd_lines.append("        " + ln)
        stores = []
        for k in diff_indices:
            if in_kinds[k] == "row1d":
                stores.append(f"        atomicAdd(&grad_{k}[c], g{k});")
            elif fwd_ins[k].dtype == "f32":
                stores.append(f"        grad_{k}[pos] = g{k};")
            else:
                stores.append(f"        grad_{k}[pos] = __float2bfloat16(g{k});")
        src = f"""#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx_math.cuh"

extern "C" __global__ void {kname}({in_params}, {out_params}, int64_t N, int D) {{
    int64_t idx = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {{
        int64_t pos = idx + k;
        if (pos >= N) return;
        int c = (int)(pos % D);
{load_lines}
{fwd_lines}
{g_inits}
{chr(10).join(bwd_lines)}
{chr(10).join(stores)}
    }}
}}
"""
        return GeneratedElemwiseKernel(kname, src, is_row_reduce=False)

    # Row-reduction backward (1 CTA/row: pass 1 computes rstd + dot(g_rn*w, x_norm); pass 2 computes exact grads!)
    rn_idx = next(i for i, s in enumerate(sub_ops) if s.op == OpKind.RMSNORM)
    pre_ops = sub_ops[:rn_idx]
    rn_op = sub_ops[rn_idx]
    post_ops = sub_ops[rn_idx + 1 :]
    eps = float(rn_op.attrs.get("eps", 1e-6))
    rn_x = f"v{rn_op.in_slots[0]}"
    rn_w = f"v{rn_op.in_slots[1]}" if len(rn_op.in_slots) > 1 else "1.0f"
    rn_out = f"v{rn_op.out_slot}"
    pre_lines = "\n".join("        " + _emit_pointwise_fwd(s) for s in pre_ops)
    post_lines = "\n".join("        " + _emit_pointwise_fwd(s) for s in post_ops)
    post_bwd = "\n".join(
        "        " + ln for s in reversed(post_ops) for ln in _emit_pointwise_bwd(s)
    )
    pre_bwd = "\n".join(
        "        " + ln for s in reversed(pre_ops) for ln in _emit_pointwise_bwd(s)
    )
    rn_w_grad = (
        f"        g{rn_op.in_slots[1]} += g{rn_op.out_slot} * ({rn_x} * rstd);"
        if len(rn_op.in_slots) > 1 else ""
    )
    stores = []
    for k in diff_indices:
        if in_kinds[k] == "row1d":
            stores.append(f"        atomicAdd(&grad_{k}[c], g{k});")
        elif fwd_ins[k].dtype == "f32":
            stores.append(f"        grad_{k}[pos] = g{k};")
        else:
            stores.append(f"        grad_{k}[pos] = __float2bfloat16(g{k});")

    src = f"""#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx_math.cuh"
#include "common/reduce.cuh"

extern "C" __global__ void {kname}({in_params}, {out_params}, int64_t rows, int D) {{
    int64_t row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    __shared__ float s_rstd, s_dot;

    float sq = 0.0f;
    for (int c = tid; c < D; c += blockDim.x) {{
        int64_t pos = row * (int64_t)D + c;
{load_lines}
{pre_lines}
        sq = __fmaf_rn({rn_x}, {rn_x}, sq);
    }}
    sq = block_reduce_sum_256(sq);
    if (tid == 0) s_rstd = fast_rsqrt_f32(sq / (float)D + {eps:.9g}f);
    __syncthreads();
    float rstd = s_rstd;

    float dot = 0.0f;
    for (int c = tid; c < D; c += blockDim.x) {{
        int64_t pos = row * (int64_t)D + c;
{load_lines}
{pre_lines}
        float {rn_out} = {rn_x} * rstd * {rn_w};
{post_lines}
{g_inits}
        g{out_slot} = {dy_load};
{post_bwd}
        dot = __fmaf_rn(g{rn_op.out_slot} * {rn_w}, {rn_x} * rstd, dot);
    }}
    dot = block_reduce_sum_256(dot);
    if (tid == 0) s_dot = dot / (float)D;
    __syncthreads();
    float mean_dot = s_dot;

    for (int c = tid; c < D; c += blockDim.x) {{
        int64_t pos = row * (int64_t)D + c;
{load_lines}
{pre_lines}
        float {rn_out} = {rn_x} * rstd * {rn_w};
{post_lines}
{g_inits}
        g{out_slot} = {dy_load};
{post_bwd}
        g{rn_op.in_slots[0]} += rstd * (g{rn_op.out_slot} * {rn_w} - ({rn_x} * rstd) * mean_dot);
{rn_w_grad}
{pre_bwd}
{chr(10).join(stores)}
    }}
}}
"""
    return GeneratedElemwiseKernel(kname, src, is_row_reduce=True)
