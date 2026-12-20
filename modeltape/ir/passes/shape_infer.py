"""Static shape and dtype inference/validation over a flat SSA IRGraph."""

from __future__ import annotations

from modeltape.ir.graph import IRGraph, Node, numel
from modeltape.ir.ops import ELEMWISE_POINTWISE_OPS, OpKind


class ShapeError(ValueError):
    pass


def _broadcast_shape(a: tuple[int, ...], b: tuple[int, ...], nd: Node) -> tuple[int, ...]:
    ra, rb = list(reversed(a)), list(reversed(b))
    n = max(len(ra), len(rb))
    out: list[int] = []
    for i in range(n):
        da = ra[i] if i < len(ra) else 1
        db = rb[i] if i < len(rb) else 1
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            raise ShapeError(f"{nd}: incompatible broadcast shapes {a} and {b}")
    return tuple(reversed(out))


def _infer_dca_mix_shape(nd: Node, ins: tuple[Value, ...], outs: tuple[Value, ...]) -> None:
    """Validate and infer output shapes for single- or multi-head DCA_MIX."""
    K = int(nd.attrs.get("dca_k", max(1, len(ins) - 2)))
    counts = [int(c) for c in nd.attrs.get("dca_head_counts", [len(outs)])]
    G = len(counts)
    M = sum(counts)
    if len(ins) != K + 2 * G:
        raise ShapeError(f"{nd}: dca_mix expects {K + 2 * G} inputs (K={K}, G={G}), got {len(ins)}")
    if len(ins[0].shape) != 2:
        raise ShapeError(f"{nd}: dca_mix history tensors must be 2D [T, D], got {ins[0].shape}")
    T, D = ins[0].shape
    for h_idx in range(1, K):
        if ins[h_idx].shape != (T, D):
            raise ShapeError(f"{nd}: dca_mix history[{h_idx}] shape {ins[h_idx].shape} != {(T, D)}")
    b_per_channel: bool | None = None
    for g_idx, cnt in enumerate(counts):
        wg, bg = ins[K + g_idx], ins[K + G + g_idx]
        exp_w = (D,) if (cnt == 1 and len(wg.shape) == 1) else (cnt, D)
        if wg.shape != exp_w:
            raise ShapeError(f"{nd}: dca_mix w[{g_idx}] shape {wg.shape} != expected {exp_w}")
        if cnt == 1 and bg.shape in ((K,), (1, K)):
            g_per_ch = False
        elif cnt > 1 and bg.shape == (cnt, K):
            g_per_ch = False
        elif cnt == 1 and bg.shape in ((K, D), (1, K, D)):
            g_per_ch = True
        elif cnt > 1 and bg.shape == (cnt, K, D):
            g_per_ch = True
        else:
            exp_scalar = (K,) if cnt == 1 else (cnt, K)
            exp_ch = (K, D) if cnt == 1 else (cnt, K, D)
            raise ShapeError(
                f"{nd}: dca_mix b[{g_idx}] shape {bg.shape} != expected {exp_scalar} or {exp_ch}"
            )
        if b_per_channel is None:
            b_per_channel = g_per_ch
        elif b_per_channel != g_per_ch:
            raise ShapeError(f"{nd}: cannot mix scalar and per-channel b in fused dca_mix")
    nd.attrs["dca_b_per_channel"] = bool(b_per_channel)
    if len(outs) != M:
        raise ShapeError(f"{nd}: dca_mix output count {len(outs)} != total heads {M}")
    for o in outs:
        o.shape = (T, D)
        o.dtype = ins[0].dtype


def _infer_moe_shape(nd: Node, ins: tuple[Value, ...], outs: tuple[Value, ...]) -> None:
    x, logits, w_g = ins[0], ins[1], ins[2]
    T, D = x.shape
    E = w_g.shape[0]
    K = int(nd.attrs.get("top_k", 2))
    if logits.shape != (T, E):
        raise ShapeError(f"{nd}: moe logits shape {logits.shape} != expected {(T, E)}")
    if logits.dtype not in ("bf16", "f32"):
        raise ShapeError(f"{nd}: moe logits dtype must be bf16 or f32, got {logits.dtype}")
    outs[0].shape = x.shape
    outs[0].dtype = x.dtype
    if bool(nd.attrs.get("return_idx", False)):
        outs[1].shape, outs[1].dtype = (T, K), "i32"


def _infer_layout_and_linear_shape(nd: Node, ins: tuple[Value, ...], outs: tuple[Value, ...]) -> bool:
    """Infer shapes for EMBED, GEMM, and layout/view/slice/concat ops. Returns True if handled."""
    op = nd.op
    if op == OpKind.EMBED:
        tok, w = ins[0], ins[1]
        if len(w.shape) != 2:
            raise ShapeError(f"{nd}: embed weight must be 2D [V, D], got {w.shape}")
        outs[0].shape = tok.shape + (w.shape[1],)
        outs[0].dtype = w.dtype
        return True

    if op == OpKind.GEMM:
        x, w = ins[0], ins[1]
        if len(w.shape) != 2:
            raise ShapeError(f"{nd}: gemm weight must be 2D [N, K], got {w.shape}")
        if x.shape[-1] != w.shape[1]:
            raise ShapeError(f"{nd}: gemm K mismatch: x={x.shape} vs w={w.shape}")
        outs[0].shape = x.shape[:-1] + (w.shape[0],)
        outs[0].dtype = x.dtype
        return True

    if op == OpKind.VIEW:
        x = ins[0]
        target = list(nd.attrs["shape"])
        neg_idx = [i for i, d in enumerate(target) if d == -1]
        if len(neg_idx) > 1:
            raise ShapeError(f"{nd}: multiple -1 dims in view {target}")
        if neg_idx:
            known = 1
            for d in target:
                if d != -1:
                    known *= d
            target[neg_idx[0]] = numel(x.shape) // known
        if numel(tuple(target)) != numel(x.shape):
            raise ShapeError(f"{nd}: view {x.shape} -> {tuple(target)} element count mismatch")
        outs[0].shape = tuple(target)
        outs[0].dtype = x.dtype
        return True

    if op == OpKind.STOP_GRAD:
        outs[0].shape = ins[0].shape
        outs[0].dtype = ins[0].dtype
        return True

    if op == OpKind.TRANSPOSE:
        x = ins[0]
        sh = list(x.shape)
        d0, d1 = int(nd.attrs["dim0"]), int(nd.attrs["dim1"])
        sh[d0], sh[d1] = sh[d1], sh[d0]
        outs[0].shape = tuple(sh)
        outs[0].dtype = x.dtype
        return True

    if op == OpKind.SPLIT:
        x = ins[0]
        dim = int(nd.attrs.get("dim", -1))
        if dim < 0:
            dim += len(x.shape)
        sizes = [int(s) for s in nd.attrs["sizes"]]
        if sum(sizes) != x.shape[dim]:
            raise ShapeError(f"{nd}: split sizes {sizes} do not sum to dim {dim}={x.shape[dim]}")
        for ov, sz in zip(outs, sizes):
            sh = list(x.shape)
            sh[dim] = sz
            ov.shape = tuple(sh)
            ov.dtype = x.dtype
        return True

    if op == OpKind.SLICE:
        x = ins[0]
        sh = list(x.shape)
        for i, (s0, s1) in enumerate(nd.attrs["slices"]):
            lo = 0 if s0 is None else (s0 if s0 >= 0 else sh[i] + s0)
            hi = sh[i] if s1 is None else (s1 if s1 >= 0 else sh[i] + s1)
            sh[i] = max(0, hi - lo)
        outs[0].shape = tuple(sh)
        outs[0].dtype = x.dtype
        return True

    if op == OpKind.CONCAT:
        dim = int(nd.attrs.get("dim", -1))
        base = list(ins[0].shape)
        if dim < 0:
            dim += len(base)
        base[dim] = sum(v.shape[dim] for v in ins)
        outs[0].shape = tuple(base)
        outs[0].dtype = ins[0].dtype
        return True

    return False


def _infer_attn_norm_seq_shape(nd: Node, ins: tuple[Value, ...], outs: tuple[Value, ...]) -> bool:
    """Infer shapes for norm, attention, sequence, MoE, memory, and fused macro ops. Returns True if handled."""
    op = nd.op
    if op in (OpKind.RMSNORM, OpKind.LAYERNORM):
        x = ins[0]
        if len(ins) >= 2 and ins[1].shape[-1] != x.shape[-1]:
            raise ShapeError(f"{nd}: norm weight {ins[1].shape} != x last dim {x.shape[-1]}")
        if len(ins) >= 3 and ins[2].shape[-1] != x.shape[-1]:
            raise ShapeError(f"{nd}: norm bias {ins[2].shape} != x last dim {x.shape[-1]}")
        outs[0].shape = x.shape
        outs[0].dtype = x.dtype
        return True

    if op == OpKind.ROPE:
        if len(outs) == 2:
            outs[0].shape, outs[0].dtype = ins[0].shape, ins[0].dtype
            outs[1].shape, outs[1].dtype = ins[1].shape, ins[1].dtype
        else:
            outs[0].shape, outs[0].dtype = ins[0].shape, ins[0].dtype
        return True

    if op == OpKind.ATTN:
        q, k, v = ins[0], ins[1], ins[2]
        if q.shape[0] != k.shape[0] or k.shape[0] != v.shape[0]:
            raise ShapeError(f"{nd}: attn seq len mismatch q={q.shape} k={k.shape} v={v.shape}")
        if q.shape[-1] != k.shape[-1]:
            raise ShapeError(f"{nd}: attn D_k mismatch q={q.shape} k={k.shape}")
        outs[0].shape = (q.shape[0], q.shape[1], v.shape[-1])
        outs[0].dtype = q.dtype
        if len(outs) >= 2:
            kw_names = list(nd.attrs.get("_kw_tensors", ()))
            n_kw = len(kw_names)
            kws = dict(zip(kw_names, ins[len(ins) - n_kw :])) if n_kw else {}
            if "indices" in kws:
                outs[1].shape = (q.shape[0], kws["indices"].shape[-1])
            else:
                outs[1].shape = (q.shape[0], q.shape[1])
            outs[1].dtype = "f32"
        return True

    if op == OpKind.SPARSE_INDEX:
        q = ins[0]
        top_k = int(nd.attrs.get("top_k", 2048))
        outs[0].shape = (q.shape[0], top_k)
        outs[0].dtype = "i32"
        return True

    if op == OpKind.SPARSE_INDEX_KL:
        q_i = ins[0]
        if len(q_i.shape) != 3:
            raise ShapeError(f"{nd}: sparse_index_kl q_i must be 3D [T, H_I, D_I], got {q_i.shape}")
        outs[0].shape = ()
        outs[0].dtype = "f32"
        return True

    if op in (OpKind.GDN, OpKind.KDA, OpKind.SSD):
        _, _, v = ins[0], ins[1], ins[2]
        outs[0].shape = v.shape  # [T, H_v, D_v]
        outs[0].dtype = v.dtype
        return True

    if op == OpKind.MOE:
        _infer_moe_shape(nd, ins, outs)
        return True

    if op == OpKind.MOE_AUX_LOSS:
        logits, topk_idx = ins[0], ins[1]
        if len(logits.shape) != 2 or len(topk_idx.shape) != 2 or logits.shape[0] != topk_idx.shape[0]:
            raise ShapeError(
                f"{nd}: moe_aux_loss expects logits [T, E] and topk_idx [T, K], got {logits.shape}, {topk_idx.shape}"
            )
        outs[0].shape, outs[0].dtype = (), "f32"
        outs[1].shape, outs[1].dtype = (), "f32"
        return True

    if op == OpKind.LOGSUMEXP:
        x = ins[0]
        dim = int(nd.attrs.get("dim", -1))
        if dim < 0:
            dim += len(x.shape)
        if dim != len(x.shape) - 1:
            raise ShapeError(f"{nd}: logsumexp currently requires dim=-1 (last dim), got dim={dim} for {x.shape}")
        keepdim = bool(nd.attrs.get("keepdim", False))
        outs[0].shape = (x.shape[:-1] + (1,)) if keepdim else x.shape[:-1]
        outs[0].dtype = "f32"
        return True

    if op in (OpKind.CONV1D, OpKind.ENGRAM, OpKind.MHC, OpKind.ATTN_RES, OpKind.PLE, OpKind.SOFTMAX):
        x = ins[0]
        outs[0].shape = x.shape
        outs[0].dtype = x.dtype
        return True

    if op == OpKind.DCA_MIX:
        _infer_dca_mix_shape(nd, ins, outs)
        return True

    if op in (OpKind.CE, OpKind.HIRE_CE):
        outs[0].shape = ()
        outs[0].dtype = "f32"
        return True

    if op == OpKind.RES_RMSNORM:
        x = ins[0]
        outs[0].shape, outs[0].dtype = x.shape, x.dtype
        outs[1].shape, outs[1].dtype = x.shape, x.dtype
        return True

    if op == OpKind.QK_NORM_ROPE:
        outs[0].shape, outs[0].dtype = ins[0].shape, ins[0].dtype
        outs[1].shape, outs[1].dtype = ins[1].shape, ins[1].dtype
        return True

    if op in (OpKind.CAUSAL_CONV1D_SILU, OpKind.RMSNORM_GATED, OpKind.FUSED_GATED_ACT, OpKind.PAIR_GLU):
        outs[0].shape, outs[0].dtype = ins[0].shape, ins[0].dtype
        return True

    return False


def _infer_reduce_elem_dist_shape(nd: Node, ins: tuple[Value, ...], outs: tuple[Value, ...]) -> None:
    """Infer shapes for reductions, casts, pointwise elementwise ops, collectives, and fallback ops."""
    op = nd.op
    if op in (OpKind.REDUCE_SUM, OpKind.REDUCE_MEAN, OpKind.REDUCE_MAX, OpKind.REDUCE_MIN):
        x = ins[0]
        dim = nd.attrs.get("dim", None)
        keepdim = bool(nd.attrs.get("keepdim", False))
        if dim is None:
            outs[0].shape = tuple(1 for _ in x.shape) if keepdim else ()
        else:
            d = int(dim)
            if d < 0:
                d += len(x.shape)
            if d < 0 or d >= len(x.shape):
                raise ShapeError(f"{nd}: reduce dim {dim} out of range for shape {x.shape}")
            sh = list(x.shape)
            if keepdim:
                sh[d] = 1
            else:
                sh.pop(d)
            outs[0].shape = tuple(sh)
        outs[0].dtype = x.dtype

    elif op == OpKind.CAST:
        outs[0].shape = ins[0].shape
        outs[0].dtype = str(nd.attrs["dtype"])

    elif op in ELEMWISE_POINTWISE_OPS:
        sh = ins[0].shape
        for iv in ins[1:]:
            sh = _broadcast_shape(sh, iv.shape, nd)
        outs[0].shape = sh
        if op == OpKind.WHERE:
            outs[0].dtype = "f32" if any(iv.dtype == "f32" for iv in ins[1:]) else ins[1].dtype
        else:
            outs[0].dtype = "f32" if any(iv.dtype == "f32" for iv in ins) else ins[0].dtype

    elif op in (OpKind.ALL_REDUCE, OpKind.ALL_TO_ALL, OpKind.SEND, OpKind.RECV):
        outs[0].shape, outs[0].dtype = ins[0].shape, ins[0].dtype

    elif op == OpKind.ALL_GATHER:
        x = ins[0]
        ws = int(nd.attrs.get("world_size", 1))
        dim = int(nd.attrs.get("dim", 0))
        sh = list(x.shape)
        sh[dim] *= ws
        outs[0].shape, outs[0].dtype = tuple(sh), x.dtype

    elif op == OpKind.REDUCE_SCATTER:
        x = ins[0]
        ws = int(nd.attrs.get("world_size", 1))
        dim = int(nd.attrs.get("dim", 0))
        sh = list(x.shape)
        sh[dim] //= ws
        outs[0].shape, outs[0].dtype = tuple(sh), x.dtype

    elif op == OpKind.FUSED_ELEMWISE:
        # Propagate internal subgraph shapes
        outs[0].shape = ins[0].shape
        outs[0].dtype = nd.attrs.get("out_dtype", ins[0].dtype)

    else:
        if ins and outs and not outs[0].shape:
            outs[0].shape = ins[0].shape
            outs[0].dtype = ins[0].dtype


def infer_shapes(graph: IRGraph) -> IRGraph:
    """Propagate and strictly verify tensor shapes & dtypes across all IR nodes."""
    for nd in graph.nodes:
        if nd.op == OpKind.CONSTANT:
            continue
        ins = nd.inputs
        outs = nd.outputs
        if _infer_layout_and_linear_shape(nd, ins, outs):
            continue
        if _infer_attn_norm_seq_shape(nd, ins, outs):
            continue
        _infer_reduce_elem_dist_shape(nd, ins, outs)
    return graph
