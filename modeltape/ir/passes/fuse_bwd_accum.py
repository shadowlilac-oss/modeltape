"""Compiler pass: fold GRAD_ACCUM into BWD_GEMM accum_c=1 epilogues via zero-copy in-place aliasing."""

from __future__ import annotations

from modeltape.ir.graph import IRGraph, Node, Value, numel
from modeltape.ir.ops import VIEW_OPS, OpKind
from modeltape.ir.passes.quant_share import (
    _replace_val_in_graph as _replace_val,
    _resolve_gemm_prec,
)


def _bwd_gemm_supports_accum(nd: Node, diff_idx: int) -> bool:
    """Return True if BWD_GEMM output slot (0=dX, 1=dW) runs on a kernel supporting accum_c=1."""
    if nd.op != OpKind.BWD_GEMM:
        return False
    n_dy = int(nd.attrs.get("n_out_grads", 1))
    if len(nd.inputs) < n_dy + 2:
        return False
    x, w = nd.inputs[n_dy], nd.inputs[n_dy + 1]
    M, K, N = numel(x.shape[:-1]), x.shape[-1], w.shape[0]
    prec = _resolve_gemm_prec(nd, M, K, N) if diff_idx == 0 else _resolve_gemm_prec(nd, N, K, M)
    if diff_idx == 0 and prec == "nvfp4_adaptive" and bool(nd.attrs.get("adaptive_bwd", False)):
        return False
    return True


def fuse_bwd_gemm_accum(graph: IRGraph) -> IRGraph:
    """Fold eligible GRAD_ACCUM(prev, dX/dW) nodes into BWD_GEMM accum_c=1 epilogues.

    Works identically for any model architecture (Q/K/V, gate/up, MLA, GDN, looped shared weights):
    appends `prev` to the BWD_GEMM inputs, records `_inplace_aliases` so MemoryPlan maps the output
    to the exact same static arena slot (0 extra bytes), and deletes the standalone GRAD_ACCUM op.
    """
    nodes = graph.nodes
    if not nodes:
        return graph

    persistent_ids = {v.id for v in graph.inputs} | {v.id for v in graph.param_values.values()}
    used_inplace: set[int] = set()

    while True:
        changed = False
        pos = {nd.id: idx for idx, nd in enumerate(graph.nodes)}
        by_prod: dict[int, Node] = {o.id: nd for nd in graph.nodes for o in nd.outputs}
        cons = graph.value_consumers()
        protected_ids = (
            persistent_ids
            | {v.id for v in graph.outputs}
            | {v.id for v in graph.param_grads.values()}
            | {v.id for v in graph.input_grads.values()}
        )
        dead_ids: set[int] = set()
        touched_vals: set[int] = set()

        for nd in graph.nodes:
            if nd.id in dead_ids or nd.op != OpKind.GRAD_ACCUM or len(nd.inputs) != 2 or len(nd.outputs) != 1:
                continue
            a, b = nd.inputs
            acc_out = nd.outputs[0]
            if a.id in touched_vals or b.id in touched_vals or acc_out.id in touched_vals:
                continue
            if a.id == b.id or a.dtype != "bf16" or b.dtype != "bf16" or a.shape != b.shape or len(a.shape) < 2:
                continue
            if a.id in protected_ids or b.id in protected_ids:
                continue
            if a.id in used_inplace or b.id in used_inplace:
                continue
            if len(cons.get(a.id, ())) != 1 or len(cons.get(b.id, ())) != 1:
                continue

            pa, pb = by_prod.get(a.id), by_prod.get(b.id)
            if pa is None or pb is None or pa.id == pb.id:
                continue
            if pa.stream != nd.stream or pb.stream != nd.stream:
                continue

            # The later producer can accumulate in-place into the earlier producer's buffer
            if pos[pa.id] < pos[pb.id]:
                prev_val, prev_prod, g_val, gnd = a, pa, b, pb
            else:
                prev_val, prev_prod, g_val, gnd = b, pb, a, pa

            if prev_prod.op in VIEW_OPS or gnd.op not in (OpKind.BWD_GEMM, OpKind.BWD_DCA_MIX, OpKind.BWD_EMBED):
                continue
            diff_indices = [int(k) for k in gnd.attrs.get("diff_indices", ())]
            out_idx = next((i for i, o in enumerate(gnd.outputs) if o.id == g_val.id), -1)
            if out_idx < 0 or out_idx >= len(diff_indices):
                continue
            diff_idx = diff_indices[out_idx]
            if any(v.id == prev_val.id for v in gnd.inputs):
                continue

            if gnd.op == OpKind.BWD_GEMM:
                if diff_idx not in (0, 1):
                    continue
                attr_key = "_dx_accum_in_idx" if diff_idx == 0 else "_dw_accum_in_idx"
                if attr_key in gnd.attrs or not _bwd_gemm_supports_accum(gnd, diff_idx):
                    continue
                in_idx = len(gnd.inputs)
                gnd.inputs = gnd.inputs + (prev_val,)
                gnd.attrs[attr_key] = in_idx
            elif gnd.op == OpKind.BWD_EMBED:
                n_dy = int(gnd.attrs.get("n_out_grads", 1))
                if diff_idx != 1 or "_embed_accum_in_idx" in gnd.attrs or len(gnd.inputs) <= n_dy + 1:
                    continue
                tok_v, w_v = gnd.inputs[n_dy], gnd.inputs[n_dy + 1]
                T_em = numel(tok_v.shape)
                V_em = w_v.shape[0] if w_v.shape else 0
                if not (0 < T_em < V_em):
                    continue
                in_idx = len(gnd.inputs)
                gnd.inputs = gnd.inputs + (prev_val,)
                gnd.attrs["_embed_accum_in_idx"] = in_idx
                # Track companion BWD_EMBED on prev_prod so sparse-zeroing (e.g. HiRE CE) can zero its prev rows too!
                comps = list(prev_prod.attrs.get("_embed_accum_companions", ()))
                comps.append((gnd.id, T_em))
                prev_prod.attrs["_embed_accum_companions"] = comps
            else:
                # BWD_DCA_MIX: fold GRAD_ACCUM into dH[k] (0 <= diff_idx < K) via bit-0 accum flag
                n_in = int(gnd.attrs.get("n_fwd_ins", 0))
                K = int(gnd.attrs.get("dca_k", max(1, n_in - 2)))
                if not (0 <= diff_idx < K):
                    continue
                accum_ks = list(gnd.attrs.get("_dca_accum_ks", ()))
                if diff_idx in accum_ks:
                    continue
                in_idx = len(gnd.inputs)
                gnd.inputs = gnd.inputs + (prev_val,)
                accum_ks.append(diff_idx)
                gnd.attrs["_dca_accum_ks"] = accum_ks

            aliases = list(gnd.attrs.get("_inplace_aliases", ()))
            aliases.append((out_idx, in_idx))
            gnd.attrs["_inplace_aliases"] = aliases
            used_inplace.add(prev_val.id)

            _replace_val(graph, acc_out.id, g_val, skip_id=nd.id)
            dead_ids.add(nd.id)
            touched_vals.update((a.id, b.id, acc_out.id))
            changed = True

        if dead_ids:
            graph.nodes = [nd for nd in graph.nodes if nd.id not in dead_ids]
        if not changed:
            break

    return graph
