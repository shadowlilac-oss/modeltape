"""Architecture-agnostic Horizontal Sibling GEMM fusion pass (forward + backward).

Forward (`OpKind.GEMM_HORIZ`):
  Merges 2 or 3 forward dense NVFP4/MXFP8 GEMMs sharing the exact same activation X into a single
  persistent multi-output OpKind.GEMM_HORIZ (any N >= 128, including non-128 GQA widths like 320/960).

Backward (`OpKind.BWD_GEMM_HORIZ`):
  Merges 2 or 3 chained sibling BWD_GEMMs sharing X and accumulating dX via `_dx_accum_in_idx` into:
    1. ONE persistent K-concat CLC GEMM (`dX = sum_g dY_g @ W_g` in FP32 registers, zero intermediate RMW)
    2. ONE persistent V-concat CLC GEMM (`dW_g = dY_g^T @ X` sharing `X^T` in L2 + Parallel FP32 Split-K)
Zero impact on model.param_dict(), SafeTensors keys, autodiff, or optimizer state!
"""

from __future__ import annotations

from modeltape.ir.graph import IRGraph, Node, numel
from modeltape.ir.ops import OpKind
from modeltape.ir.passes.quant_share import _bwd_modes_for_node


def _horiz_gemm_sig(nd: Node) -> tuple[int, int, int, bool] | None:
    """Return (mode, M, K, is_recomp) if forward (or recomputed) GEMM is eligible for horizontal fusion."""
    if nd.op != OpKind.GEMM or len(nd.inputs) < 2 or len(nd.outputs) != 1:
        return None
    is_recomp = bool(nd.attrs.get("_recomputed", False))
    if nd.is_backward and not is_recomp:
        return None
    if str(nd.attrs.get("epilogue", "") or "").strip():
        return None
    if str(nd.attrs.get("out_quant", "bf16") or "bf16").lower() != "bf16":
        return None
    x, w = nd.inputs[0], nd.inputs[1]
    if x.dtype != "bf16" or w.dtype != "bf16" or len(w.shape) != 2:
        return None
    M = numel(x.shape[:-1])
    N, K = w.shape[0], x.shape[-1]
    if M < 128 or K < 128 or N < 128:
        return None
    prec = str(nd.attrs.get("precision", "auto")).lower()
    sparse = bool(nd.attrs.get("sparse", False))
    if prec == "auto":
        prec = "nvfp4_sparse" if sparse else "nvfp4"
    elif prec == "nvfp4" and sparse:
        prec = "nvfp4_sparse"
    elif prec == "mxfp8" and sparse:
        prec = "mxfp8_sparse"
    if prec == "nvfp4":
        return (0, M, K, is_recomp)
    if prec == "mxfp8":
        return (2, M, K, is_recomp)
    if prec == "nvfp4_e8":
        return (5, M, K, is_recomp)
    return None


def fuse_horiz_gemms(graph: IRGraph) -> IRGraph:
    """Fuse 2-3 forward & backward sibling GEMMs sharing X into GEMM_HORIZ / BWD_GEMM_HORIZ."""
    nodes = graph.nodes
    if not nodes:
        return graph

    pos = {nd.id: idx for idx, nd in enumerate(nodes)}
    # Group candidate forward (and recomputed forward) GEMMs by (x.id, stream, recompute_group, sig)
    groups: dict[tuple, list[Node]] = {}
    for nd in nodes:
        sig = _horiz_gemm_sig(nd)
        if sig is None:
            continue
        key = (nd.inputs[0].id, nd.stream, nd.recompute_group, sig)
        groups.setdefault(key, []).append(nd)

    replacements: dict[int, Node] = {}  # leader_id -> fused GEMM_HORIZ
    absorbed: set[int] = set()

    for (_, _, _, (mode, _, _, _)), members in groups.items():
        if len(members) < 2:
            continue
        # Partition into chunks of 3 (or 2) where every member's weight is ready before leader!
        chunk: list[Node] = []
        for nd in members:
            w_prod = nd.inputs[1].producer
            if chunk:
                lead_pos = pos[chunk[0].id]
                if w_prod is not None and pos.get(w_prod, 10**9) >= lead_pos:
                    # Weight depends on a node at/after leader: flush current chunk and start new one
                    if len(chunk) >= 2:
                        _emit_horiz_chunk(chunk, mode, replacements, absorbed)
                    chunk = [nd]
                    continue
            chunk.append(nd)
            if len(chunk) == 3:
                _emit_horiz_chunk(chunk, mode, replacements, absorbed)
                chunk = []
        if len(chunk) >= 2:
            _emit_horiz_chunk(chunk, mode, replacements, absorbed)

    if replacements:
        new_nodes: list[Node] = []
        for nd in nodes:
            if nd.id in absorbed:
                continue
            if nd.id in replacements:
                new_nodes.append(replacements[nd.id])
            else:
                new_nodes.append(nd)
        graph.nodes = new_nodes

    return fuse_bwd_horiz_gemms(graph)


def _emit_horiz_chunk(
    chunk: list[Node],
    mode: int,
    replacements: dict[int, Node],
    absorbed: set[int],
) -> None:
    lead = chunk[0]
    x_val = lead.inputs[0]
    w_vals = tuple(nd.inputs[1] for nd in chunk)
    y_vals = tuple(nd.outputs[0] for nd in chunk)
    prec_str = "mxfp8" if mode == 2 else ("nvfp4_e8" if mode == 5 else "nvfp4")
    attrs: dict[str, object] = {
        "precision": prec_str,
        "_horiz_mode": mode,
        "_horiz_n_list": [int(w.shape[0]) for w in w_vals],
    }
    if lead.attrs.get("_recomputed"):
        attrs["_recomputed"] = True
    fused = Node(
        id=lead.id,
        op=OpKind.GEMM_HORIZ,
        inputs=(x_val,) + w_vals,
        outputs=y_vals,
        attrs=attrs,
        stream=lead.stream,
        recompute_group=lead.recompute_group,
        stage=lead.stage,
        is_backward=lead.is_backward,
    )
    for y in y_vals:
        y.producer = fused.id
    replacements[lead.id] = fused
    for nd in chunk[1:]:
        absorbed.add(nd.id)


def _bwd_horiz_sig(nd: Node) -> tuple[int, int, int, int] | None:
    """Return (dx_mode, dw_mode, M, K) if BWD_GEMM is eligible for backward horizontal fusion."""
    if nd.op != OpKind.BWD_GEMM:
        return None
    if int(nd.attrs.get("n_out_grads", 1)) != 1 or len(nd.outputs) != 2 or len(nd.inputs) < 3:
        return None
    if [int(k) for k in nd.attrs.get("diff_indices", ())] != [0, 1]:
        return None
    dy, x, w = nd.inputs[0], nd.inputs[1], nd.inputs[2]
    if dy.dtype != "bf16" or x.dtype != "bf16" or w.dtype != "bf16" or len(w.shape) != 2:
        return None
    M, K, N = numel(x.shape[:-1]), x.shape[-1], w.shape[0]
    if min(M, N, K) < 128:
        return None
    modes = _bwd_modes_for_node(nd)
    if modes is None or modes[0] not in (0, 2, 5) or modes[1] not in (0, 2, 5):
        return None
    return (modes[0], modes[1], M, K)


def fuse_bwd_horiz_gemms(graph: IRGraph) -> IRGraph:
    """Fuse 2-3 chained dense BWD_GEMMs sharing X into 1 OpKind.BWD_GEMM_HORIZ (topologically sound)."""
    nodes = graph.nodes
    if not nodes:
        return graph

    pos = {nd.id: idx for idx, nd in enumerate(nodes)}
    cons = graph.value_consumers()
    protected_ids = (
        {v.id for v in graph.outputs}
        | {v.id for v in graph.param_grads.values()}
        | {v.id for v in graph.input_grads.values()}
    )

    groups: dict[tuple, list[Node]] = {}
    for nd in nodes:
        sig = _bwd_horiz_sig(nd)
        if sig is None:
            continue
        key = (nd.inputs[1].id, nd.stream, sig)
        groups.setdefault(key, []).append(nd)

    replacements: dict[int, list[Node]] = {}  # tail_id -> [fused BWD_GEMM_HORIZ, optional trailing GRAD_ACCUM]
    absorbed: set[int] = set()

    def _find_intervening_accum(prev_dx_val, nxt: Node) -> tuple[Node, object] | None:
        """Match `prev_dx -> GRAD_ACCUM(ext, prev_dx) -> nxt(_dx_accum_in_idx)` when ext could not be aliased."""
        dx_acc_idx = nxt.attrs.get("_dx_accum_in_idx")
        if dx_acc_idx is None:
            return None
        acc_in = nxt.inputs[int(dx_acc_idx)]
        dx_cons = cons.get(prev_dx_val.id, ())
        if len(dx_cons) != 1:
            return None
        acc_nd = dx_cons[0]
        if (
            acc_nd.op != OpKind.GRAD_ACCUM
            or acc_nd.id in absorbed
            or acc_nd.stream != nxt.stream
            or len(acc_nd.inputs) != 2
            or len(acc_nd.outputs) != 1
        ):
            return None
        acc_out = acc_nd.outputs[0]
        if acc_out.id != acc_in.id or acc_out.id in protected_ids:
            return None
        acc_cons = cons.get(acc_out.id, ())
        if len(acc_cons) != 1 or acc_cons[0].id != nxt.id:
            return None
        ext_val = acc_nd.inputs[1] if acc_nd.inputs[0].id == prev_dx_val.id else acc_nd.inputs[0]
        return (acc_nd, ext_val)

    def _can_extend(chunk: list[Node], nxt: Node, pending_acc: list[tuple[Node, object]]) -> tuple[bool, tuple[Node, object] | None]:
        if len(chunk) >= 3:
            return False, None
        prev = chunk[-1]
        prev_dx = prev.outputs[0]
        if prev_dx.id in protected_ids:
            return False, None
        # Distinct weights within a single chunk (guarantees independent dW outputs & no intra-chunk dW accum)
        nxt_w_id = nxt.inputs[2].id
        if any(c.inputs[2].id == nxt_w_id for c in chunk):
            return False, None
        # Verify moving earlier chunk members down to pos[nxt] never violates any dW consumer ordering
        nxt_pos = pos[nxt.id]
        for c in chunk:
            dw_c = c.outputs[1]
            for consumer in cons.get(dw_c.id, ()):
                if pos.get(consumer.id, 10**9) <= nxt_pos:
                    return False, None
        # Pattern 1: direct `_dx_accum_in_idx` chain (`prev.dx -> nxt`)
        dx_acc_idx = nxt.attrs.get("_dx_accum_in_idx")
        if dx_acc_idx is not None and nxt.inputs[int(dx_acc_idx)].id == prev_dx.id:
            dx_cons = cons.get(prev_dx.id, ())
            if len(dx_cons) == 1 and dx_cons[0].id == nxt.id:
                return True, None
        # Pattern 2: intervening `GRAD_ACCUM(ext, prev.dx) -> nxt` (e.g. residual skip directly on X)
        if not pending_acc and "_dx_accum_in_idx" not in chunk[0].attrs:
            iv = _find_intervening_accum(prev_dx, nxt)
            if iv is not None:
                return True, iv
        return False, None

    def _flush_bwd_chunk(chunk: list[Node], dx_mode: int, dw_mode: int, pending_acc: list[tuple[Node, object]]) -> None:
        if len(chunk) < 2:
            return
        head = chunk[0]
        tail = chunk[-1]
        G = len(chunk)
        x_val = head.inputs[1]
        dy_vals = tuple(nd.inputs[0] for nd in chunk)
        w_vals = tuple(nd.inputs[2] for nd in chunk)
        dw_vals = tuple(nd.outputs[1] for nd in chunk)
        final_dx_out = tail.outputs[0]

        # If an intervening GRAD_ACCUM(ext, dx_0) was absorbed, compute dx_sum into head.outputs[0]
        # and append the single GRAD_ACCUM(ext, dx_sum) -> final_dx_out right after BWD_GEMM_HORIZ!
        has_post_acc = bool(pending_acc)
        horiz_dx_out = head.outputs[0] if has_post_acc else final_dx_out

        fused_inputs = list((x_val,) + dy_vals + w_vals)
        aliases: list[tuple[int, int]] = []
        attrs: dict[str, object] = {
            "precision": "mxfp8" if dx_mode == 2 else ("nvfp4_e8" if dx_mode == 5 else "nvfp4"),
            "_horiz_g": G,
            "_horiz_dx_mode": dx_mode,
            "_horiz_dw_mode": dw_mode,
            "_horiz_n_list": [int(w.shape[0]) for w in w_vals],
            "_orig_node_ids": [int(nd.id) for nd in chunk],
        }
        if (not has_post_acc) and ("_dx_accum_in_idx" in head.attrs):
            prev_dx = head.inputs[int(head.attrs["_dx_accum_in_idx"])]
            acc_idx = len(fused_inputs)
            fused_inputs.append(prev_dx)
            attrs["_dx_accum_in_idx"] = acc_idx
            aliases.append((0, acc_idx))
        dw_acc_map: dict[int, int] = {}
        for g, nd in enumerate(chunk):
            if "_dw_accum_in_idx" in nd.attrs:
                prev_dw = nd.inputs[int(nd.attrs["_dw_accum_in_idx"])]
                acc_idx = len(fused_inputs)
                fused_inputs.append(prev_dw)
                dw_acc_map[g] = acc_idx
                aliases.append((1 + g, acc_idx))
        if dw_acc_map:
            attrs["_dw_accum_in_map"] = dw_acc_map
        if aliases:
            attrs["_inplace_aliases"] = aliases

        fused = Node(
            id=tail.id,
            op=OpKind.BWD_GEMM_HORIZ,
            inputs=tuple(fused_inputs),
            outputs=(horiz_dx_out,) + dw_vals,
            attrs=attrs,
            stream=tail.stream,
            recompute_group=tail.recompute_group,
            stage=tail.stage,
            is_backward=True,
        )
        horiz_dx_out.producer = fused.id
        for dw in dw_vals:
            dw.producer = fused.id

        emitted = [fused]
        if has_post_acc:
            acc_nd, ext_val = pending_acc[0]
            post_acc = Node(
                id=acc_nd.id,
                op=OpKind.GRAD_ACCUM,
                inputs=(ext_val, horiz_dx_out),
                outputs=(final_dx_out,),
                attrs={},
                stream=tail.stream,
                recompute_group=tail.recompute_group,
                stage=tail.stage,
                is_backward=True,
            )
            final_dx_out.producer = post_acc.id
            emitted.append(post_acc)
            absorbed.add(acc_nd.id)

        replacements[tail.id] = emitted
        for nd in chunk[:-1]:
            absorbed.add(nd.id)

    for (_, _, (dx_mode, dw_mode, _, _)), members in groups.items():
        if len(members) < 2:
            continue
        chunk: list[Node] = []
        pending_acc: list[tuple[Node, object]] = []
        for nd in members:
            if not chunk:
                chunk = [nd]
                pending_acc = []
                continue
            ok, iv = _can_extend(chunk, nd, pending_acc)
            if ok:
                chunk.append(nd)
                if iv is not None:
                    pending_acc.append(iv)
                if len(chunk) == 3:
                    _flush_bwd_chunk(chunk, dx_mode, dw_mode, pending_acc)
                    chunk = []
                    pending_acc = []
            else:
                _flush_bwd_chunk(chunk, dx_mode, dw_mode, pending_acc)
                chunk = [nd]
                pending_acc = []
        _flush_bwd_chunk(chunk, dx_mode, dw_mode, pending_acc)

    if not replacements:
        return graph

    new_nodes: list[Node] = []
    for nd in nodes:
        if nd.id in absorbed:
            continue
        if nd.id in replacements:
            new_nodes.extend(replacements[nd.id])
        else:
            new_nodes.append(nd)
    graph.nodes = new_nodes
    return graph
