"""Architecture-agnostic Horizontal Sibling GEMM fusion pass (e.g. Q/K/V, gate/up -> 1 GEMM_HORIZ).

Merges 2 or 3 forward dense NVFP4/MXFP8 GEMMs sharing the exact same activation X into a single
persistent multi-output OpKind.GEMM_HORIZ while keeping all weights W_i and outputs Y_i separate.
Zero impact on model.param_dict(), SafeTensors keys, autodiff, or optimizer state!
"""

from __future__ import annotations

from modeltape.ir.graph import IRGraph, Node, numel
from modeltape.ir.ops import OpKind


def _horiz_gemm_sig(nd: Node) -> tuple[int, int, int] | None:
    """Return (mode, M, K) if forward GEMM is eligible for horizontal sibling fusion."""
    if nd.is_backward or nd.op != OpKind.GEMM or len(nd.inputs) < 2 or len(nd.outputs) != 1:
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
    if M < 128 or K < 128 or N < 128 or (N % 128) != 0:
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
        return (0, M, K)
    if prec == "mxfp8":
        return (2, M, K)
    return None


def fuse_horiz_gemms(graph: IRGraph) -> IRGraph:
    """Fuse 2-3 forward sibling GEMMs sharing X into 1 OpKind.GEMM_HORIZ (topologically sound)."""
    nodes = graph.nodes
    if not nodes:
        return graph

    pos = {nd.id: idx for idx, nd in enumerate(nodes)}
    # Group candidate forward GEMMs by (x.id, stream, recompute_group, mode, M, K)
    groups: dict[tuple, list[Node]] = {}
    for nd in nodes:
        sig = _horiz_gemm_sig(nd)
        if sig is None:
            continue
        key = (nd.inputs[0].id, nd.stream, nd.recompute_group, sig)
        groups.setdefault(key, []).append(nd)

    replacements: dict[int, Node] = {}  # leader_id -> fused GEMM_HORIZ
    absorbed: set[int] = set()

    for (x_id, stream, rg, (mode, M, K)), members in groups.items():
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

    if not replacements:
        return graph

    new_nodes: list[Node] = []
    for nd in nodes:
        if nd.id in absorbed:
            continue
        if nd.id in replacements:
            new_nodes.append(replacements[nd.id])
        else:
            new_nodes.append(nd)
    graph.nodes = new_nodes
    return graph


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
    prec_str = "mxfp8" if mode == 2 else "nvfp4"
    fused = Node(
        id=lead.id,
        op=OpKind.GEMM_HORIZ,
        inputs=(x_val,) + w_vals,
        outputs=y_vals,
        attrs={
            "precision": prec_str,
            "_horiz_mode": mode,
            "_horiz_n_list": [int(w.shape[0]) for w in w_vals],
        },
        stream=lead.stream,
        recompute_group=lead.recompute_group,
        stage=lead.stage,
    )
    for y in y_vals:
        y.producer = fused.id
    replacements[lead.id] = fused
    for nd in chunk[1:]:
        absorbed.add(nd.id)
