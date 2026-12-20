"""GEMM residual-add epilogue fusion, shared fwd/bwd X qcache, and gated-act forward quant sharing."""

from __future__ import annotations

from modeltape.ir.graph import IRGraph, Node, numel
from modeltape.ir.ops import OpKind
from modeltape.ir.passes.quant_share.common import (
    _BASE_MODE_MAP,
    _bwd_modes_for_node,
    _color_intervals,
    _fwd_x_quant_sig,
    _replace_val_in_graph,
    _resolve_gemm_prec,
    _unwrap_view_only,
)


def _plan_gemm_res_add_fusion(graph: IRGraph) -> None:
    """Fuse block-scaled GEMM -> RES_RMSNORM / standalone ADD into the GEMM epilogue (`gC = acc + gRes`).

    Eliminates intermediate BF16 GEMM output buffer writes + RES_RMSNORM `sum_out` duplicate reads/writes,
    and pins small (`<= 18 MB`) `sum_out` in GB10's L2 (`L2::evict_last`) for immediate RMSNorm consumption.
    """
    nodes = graph.nodes
    if not nodes:
        return
    cons = graph.value_consumers()
    node_pos = {nd.id: idx for idx, nd in enumerate(nodes)}
    prod_pos = {o.id: idx for idx, nd in enumerate(nodes) for o in nd.outputs}
    waited_ids = {wid for nd in nodes for wid in nd.wait_nodes}
    protected_ids = (
        {v.id for v in graph.outputs}
        | {v.id for v in graph.param_grads.values()}
        | {v.id for v in graph.input_grads.values()}
    )
    dead_node_ids: set[int] = set()

    for idx, nd in enumerate(nodes):
        if nd.op != OpKind.GEMM or len(nd.inputs) != 2 or len(nd.outputs) != 1:
            continue
        is_recomp = bool(nd.attrs.get("_recomputed", False))
        if nd.is_backward and not is_recomp:
            continue
        if str(nd.attrs.get("epilogue", "") or "").strip():
            continue
        if "_fused_res_add_in_idx" in nd.attrs or nd.attrs.get("_inplace_aliases"):
            continue
        y = nd.outputs[0]
        if y.dtype != "bf16" or len(y.shape) < 2:
            continue
        x, w = nd.inputs[0], nd.inputs[1]
        M, K, N = numel(x.shape[:-1]), x.shape[-1], w.shape[0]
        prec = _resolve_gemm_prec(nd, M, N, K)
        if prec not in _BASE_MODE_MAP and prec not in ("nvfp4_mixed", "nvfp4_pair_glu"):
            continue

        unw = _unwrap_view_only(y, cons, protected_ids)
        if unw is None:
            continue
        leaf_v, c_nd = unw
        if c_nd.id in dead_node_ids or c_nd.stream != nd.stream:
            continue
        c_pos = node_pos[c_nd.id]
        if c_pos <= idx or any(n.attrs.get("_inplace_aliases") for n in nodes[idx:c_pos]):
            continue

        if c_nd.op == OpKind.RES_RMSNORM and len(c_nd.inputs) >= 3 and len(c_nd.outputs) == 2:
            if "_res_already_added_idx" in c_nd.attrs or c_nd.attrs.get("_inplace_aliases"):
                continue
            m0 = (c_nd.inputs[0].id == leaf_v.id)
            m1 = (c_nd.inputs[1].id == leaf_v.id)
            if not (m0 ^ m1):
                continue
            y_pos = 0 if m0 else 1
            res = c_nd.inputs[1 - y_pos]
            sum_out = c_nd.outputs[1]
            if res.dtype != "bf16" or numel(res.shape) != numel(y.shape):
                continue
            if sum_out.dtype != "bf16" or sum_out.shape != leaf_v.shape:
                continue
            if res.id in prod_pos and prod_pos[res.id] >= idx:
                continue
            res_in_idx = len(nd.inputs)
            nd.inputs = (*nd.inputs, res)
            nd.attrs["_fused_res_add_in_idx"] = res_in_idx
            nd.attrs["_l2_keep_c"] = True
            c_nd.attrs["_res_already_added_idx"] = y_pos
            c_nd.attrs["_inplace_aliases"] = [(1, y_pos)]
        elif c_nd.op == OpKind.ADD and len(c_nd.inputs) == 2 and len(c_nd.outputs) == 1:
            if c_nd.is_backward and not bool(c_nd.attrs.get("_recomputed", False)):
                continue
            if c_nd.wait_nodes or c_nd.id in waited_ids:
                continue
            z = c_nd.outputs[0]
            if z.dtype != "bf16" or z.shape != leaf_v.shape:
                continue
            m0 = (c_nd.inputs[0].id == leaf_v.id)
            m1 = (c_nd.inputs[1].id == leaf_v.id)
            if not (m0 ^ m1):
                continue
            res = c_nd.inputs[1 if m0 else 0]
            if res.dtype != "bf16" or res.shape != leaf_v.shape:
                continue
            if res.id in prod_pos and prod_pos[res.id] >= idx:
                continue
            res_in_idx = len(nd.inputs)
            nd.inputs = (*nd.inputs, res)
            nd.attrs["_fused_res_add_in_idx"] = res_in_idx
            _replace_val_in_graph(graph, z.id, leaf_v, skip_id=c_nd.id)
            dead_node_ids.add(c_nd.id)

    if dead_node_ids:
        graph.nodes = [nd for nd in graph.nodes if nd.id not in dead_node_ids]


def _plan_shared_fwd_x(nodes: list[Node]) -> int:
    """Rule 1: Shared forward `X` quantization across sibling GEMMs (Q/K/V, gate/up, PaLM parallel blocks)."""
    fwd_groups: dict[tuple, list[tuple[int, Node, tuple]]] = {}
    for idx, nd in enumerate(nodes):
        if nd.op not in (OpKind.GEMM, OpKind.GEMM_HORIZ):
            continue
        is_recomp = bool(nd.attrs.get("_recomputed", False))
        if nd.is_backward and not is_recomp:
            continue
        sig = _fwd_x_quant_sig(nd)
        if sig is None:
            continue
        # Group block-scaled siblings by (mode, M, K) ignoring `tm` so multi-width parallel blocks
        # (e.g. PaLM QKV tm=128 + GateUp tm=256) unify onto a shared `min(tm)` and share 1 QuantSink!
        group_sig = ("bs", sig[1], sig[3], sig[4]) if sig[0] == "bs" else sig
        key = (nd.inputs[0].id, nd.stream, nd.recompute_group, is_recomp, group_sig)
        fwd_groups.setdefault(key, []).append((idx, nd, sig))

    fwd_intervals: list[tuple[int, int, tuple[tuple, list[tuple[int, Node, tuple]]]]] = []
    for key, members in fwd_groups.items():
        if len(members) >= 2:
            fwd_intervals.append((members[0][0], members[-1][0], (key, members)))

    colored = _color_intervals(fwd_intervals)
    for slot_id, (_, members) in colored:
        if members[0][2][0] == "bs":
            shared_tm = min(int(s[2]) for _, _, s in members)
            if any(int(s[2]) != shared_tm for _, _, s in members):
                for _, nd, _ in members:
                    nd.attrs["_force_tm"] = shared_tm
        for k, (_, nd, _) in enumerate(members):
            nd.attrs["_fwd_x_qcache"] = ("put" if k == 0 else "get", slot_id)
    return 1 + max((s for s, _ in colored), default=-1)


def _plan_shared_bwd_dw_x(nodes: list[Node]) -> None:
    """Rule 2: Shared backward `dW` `X` quantization across sibling BWD_GEMM / BWD_GEMM_HORIZ nodes."""
    bwd_x_groups: dict[tuple, list[tuple[int, Node]]] = {}
    for idx, nd in enumerate(nodes):
        if nd.op == OpKind.BWD_GEMM:
            diff_indices = [int(k) for k in nd.attrs.get("diff_indices", ())]
            if 1 not in diff_indices:
                continue
            modes = _bwd_modes_for_node(nd)
            if modes is None:
                continue
            _, dw_mode = modes
            n_dy = int(nd.attrs.get("n_out_grads", 1))
            x_val = nd.inputs[n_dy]
            M, K = numel(x_val.shape[:-1]), x_val.shape[-1]
            key = (x_val.id, nd.stream, dw_mode, M, K)
            bwd_x_groups.setdefault(key, []).append((idx, nd))
        elif nd.op == OpKind.BWD_GEMM_HORIZ:
            dw_mode = int(nd.attrs.get("_horiz_dw_mode", -1))
            if dw_mode not in (0, 2, 5):
                continue
            x_val = nd.inputs[0]
            M, K = numel(x_val.shape[:-1]), x_val.shape[-1]
            key = (x_val.id, nd.stream, dw_mode, M, K)
            bwd_x_groups.setdefault(key, []).append((idx, nd))

    bwd_x_intervals: list[tuple[int, int, tuple[tuple, list[tuple[int, Node]]]]] = []
    for key, members in bwd_x_groups.items():
        if len(members) >= 2:
            bwd_x_intervals.append((members[0][0], members[-1][0], (key, members)))

    for slot_id, (_, members) in _color_intervals(bwd_x_intervals):
        for k, (_, nd) in enumerate(members):
            nd.attrs["_dw_x_qcache"] = ("put" if k == 0 else "get", slot_id)


def _plan_gated_act_fwd_quant(
    nodes: list[Node],
    cons: dict[int, list[Node]],
    node_pos: dict[int, int],
    graph_out_ids: set[int],
    next_fwd_slot: int,
) -> int:
    """Rule 3: Fused forward `FUSED_GATED_ACT -> GEMM(h, w_d)` direct quantization (and dual fwd+bwd)."""
    fwd_ga_intervals: list[tuple[int, int, tuple[Node, Node, Node | None, tuple, bool]]] = []
    for idx, nd in enumerate(nodes):
        if nd.op != OpKind.FUSED_GATED_ACT:
            continue
        is_recomp = bool(nd.attrs.get("_recomputed", False))
        if nd.is_backward and not is_recomp:
            continue
        if str(nd.attrs.get("ckpt_dtype", "bf16") or "bf16").lower() != "bf16":
            continue
        if str(nd.attrs.get("out_quant", "bf16") or "bf16").lower() != "bf16":
            continue
        h_val = nd.outputs[0]
        if len(h_val.shape) < 2 or h_val.dtype != "bf16":
            continue
        all_h_cons = cons.get(h_val.id, [])
        fwd_gemm_cons = [
            c for c in all_h_cons
            if c.op == OpKind.GEMM
            and (not c.is_backward or bool(c.attrs.get("_recomputed", False)))
            and bool(c.attrs.get("_recomputed", False)) == is_recomp
            and c.recompute_group == nd.recompute_group
        ]
        if len(fwd_gemm_cons) != 1:
            continue
        gemm_nd = fwd_gemm_cons[0]
        if gemm_nd.inputs[0].id != h_val.id or gemm_nd.stream != nd.stream:
            continue
        if "_fwd_x_qcache" in gemm_nd.attrs:
            continue
        sig = _fwd_x_quant_sig(gemm_nd)
        if sig is None or (sig[0] == "bs" and sig[1] == 6):
            continue
        K = sig[-1]
        if (K % 16) != 0:
            continue

        # Check if the ONLY other consumer of `h` is the matching BWD_GEMM (for dW) with matching dense mode!
        bwd_pair: Node | None = None
        if (
            sig[0] == "bs"
            and sig[1] in (0, 2, 5)
            and len(all_h_cons) == 2
            and h_val.id not in graph_out_ids
            and (sig[-2] % 16 == 0)
        ):
            other = all_h_cons[0] if all_h_cons[1].id == gemm_nd.id else all_h_cons[1]
            if (
                other.op == OpKind.BWD_GEMM
                and other.stream == nd.stream
                and "_dw_x_qcache" not in other.attrs
                and set(int(k) for k in other.attrs.get("diff_indices", ())) == {0, 1}
            ):
                n_dy_o = int(other.attrs.get("n_out_grads", 1))
                b_modes = _bwd_modes_for_node(other)
                if (
                    len(other.inputs) > n_dy_o
                    and other.inputs[n_dy_o].id == h_val.id
                    and b_modes is not None
                    and b_modes[1] == sig[1]
                ):
                    bwd_pair = other

        need_bf16 = (bwd_pair is None) and ((len(all_h_cons) > 1) or (h_val.id in graph_out_ids))
        fwd_ga_intervals.append((idx, node_pos[gemm_nd.id], (nd, gemm_nd, bwd_pair, sig, need_bf16)))

    max_ga_slot = next_fwd_slot - 1
    for rel_slot, (ga_nd, gemm_nd, bwd_pair, sig, need_bf16) in _color_intervals(fwd_ga_intervals):
        slot_id = next_fwd_slot + rel_slot
        max_ga_slot = max(max_ga_slot, slot_id)
        if bwd_pair is not None:
            _, mode, tm, M, K = sig
            ga_nd.attrs["_fused_fwd_dual_gemm_q"] = (slot_id, mode, tm, M, K)
            ga_nd.attrs["_dead_outputs"] = [0]
            bwd_pair.attrs["_dw_x_aux_id"] = ga_nd.outputs[0].id
        elif sig[0] == "adaptive":
            _, tm, frac, M, K = sig
            ga_nd.attrs["_fused_fwd_gemm_q"] = (slot_id, 4, tm, frac, M, K, need_bf16)
            if not need_bf16:
                ga_nd.attrs["_dead_outputs"] = [0]
        else:
            _, mode, tm, M, K = sig
            ga_nd.attrs["_fused_fwd_gemm_q"] = (slot_id, mode, tm, 0.0, M, K, need_bf16)
            if not need_bf16:
                ga_nd.attrs["_dead_outputs"] = [0]
        gemm_nd.attrs["_fwd_x_qcache"] = ("get", slot_id)
    return max_ga_slot + 1


def _plan_gemm_horiz_gated(
    nodes: list[Node],
    cons: dict[int, list[Node]],
    node_pos: dict[int, int],
    protected_ids: set[int],
) -> None:
    """Fuse 2-output `GEMM_HORIZ(gate, up) -> FUSED_GATED_ACT` into 2-CTA/SM `mt_gemm_horiz_gated_*`.

    Eliminates BF16 gate/up/h DRAM traffic & standalone FUSED_GATED_ACT launch, writing sm_121a-only
    `.s2f6x2` (1.0625 B/elem) checkpoints for BWD_FUSED_GATED_ACT (or 0 bytes under @recompute fwd!).
    """
    for idx, hz in enumerate(nodes):
        if hz.op != OpKind.GEMM_HORIZ or len(hz.inputs) != 3 or len(hz.outputs) != 2:
            continue
        is_recomp = bool(hz.attrs.get("_recomputed", False))
        if hz.is_backward and not is_recomp:
            continue
        hz_mode = int(hz.attrs.get("_horiz_mode", -1))
        if hz_mode not in (0, 2, 5):
            continue
        y0, y1 = hz.outputs[0], hz.outputs[1]
        if y0.dtype != "bf16" or y1.dtype != "bf16" or y0.shape != y1.shape or len(y0.shape) < 2:
            continue
        if y0.id in protected_ids or y1.id in protected_ids:
            continue
        M, F = numel(y0.shape[:-1]), y0.shape[-1]
        K = hz.inputs[0].shape[-1]
        if M < 128 or K < 128 or F < 128 or (F % 16) != 0 or (M % 16) != 0:
            continue

        c0 = cons.get(y0.id, [])
        c1 = cons.get(y1.id, [])
        ga_cands = [
            c for c in c0
            if c.op == OpKind.FUSED_GATED_ACT
            and c.stream == hz.stream
            and c.recompute_group == hz.recompute_group
            and bool(c.attrs.get("_recomputed", False)) == is_recomp
            and len(c.inputs) == 2
            and (
                (c.inputs[0].id == y0.id and c.inputs[1].id == y1.id)
                or (c.inputs[0].id == y1.id and c.inputs[1].id == y0.id)
            )
        ]
        if len(ga_cands) != 1:
            continue
        ga = ga_cands[0]
        swap = (ga.inputs[0].id == y1.id)
        if str(ga.attrs.get("ckpt_dtype", "bf16") or "bf16").lower() != "bf16":
            continue
        if str(ga.attrs.get("out_quant", "bf16") or "bf16").lower() != "bf16":
            continue

        # Check downstream quant fusion already attached to `ga` by Rule 3
        if "_fused_fwd_dual_gemm_q" in ga.attrs:
            slot_id, out_mode, tm_f, M_d, F_d = ga.attrs["_fused_fwd_dual_gemm_q"]
            need_dwx = True
        elif "_fused_fwd_gemm_q" in ga.attrs:
            slot_id, out_mode, tm_f, _, M_d, F_d, need_bf16 = ga.attrs["_fused_fwd_gemm_q"]
            if need_bf16:
                continue
            need_dwx = False
        else:
            continue
        if out_mode not in (0, 2, 5) or M_d != M or F_d != F or (hz_mode, out_mode) not in {
            (0, 0), (2, 2), (0, 2), (2, 0), (5, 5), (5, 2), (2, 5)
        }:
            continue

        # Verify no intervening node between `hz` and `ga` touches `qcf{slot_id}_`
        ga_pos = node_pos[ga.id]
        if ga_pos <= idx:
            continue
        slot_conflict = False
        for mid in nodes[idx + 1 : ga_pos]:
            fc = mid.attrs.get("_fwd_x_qcache")
            if fc is not None and fc[1] == slot_id:
                slot_conflict = True
                break
        if slot_conflict:
            continue

        # Verify remaining consumers of (y0, y1): either none (e.g. @recompute fwd) or single BWD_FUSED_GATED_ACT
        rem0 = [c for c in c0 if c.id != ga.id]
        rem1 = [c for c in c1 if c.id != ga.id]
        bwd_ga: Node | None = None
        if not rem0 and not rem1:
            need_ckpt = False
        elif (
            len(rem0) == 1
            and len(rem1) == 1
            and rem0[0].id == rem1[0].id
            and rem0[0].op == OpKind.BWD_FUSED_GATED_ACT
        ):
            cand_b = rem0[0]
            if (
                cand_b.stream != hz.stream
                or str(cand_b.attrs.get("ckpt_dtype", "bf16") or "bf16").lower() != "bf16"
                or int(cand_b.attrs.get("n_out_grads", 1)) != 1
                or len(cand_b.inputs) < 3
                or cand_b.inputs[1].id != ga.inputs[0].id
                or cand_b.inputs[2].id != ga.inputs[1].id
            ):
                continue
            bwd_ga = cand_b
            need_ckpt = True
        else:
            continue

        act_str = str(ga.attrs.get("act", "swiglu")).lower()
        ga_out_id = ga.outputs[0].id
        hz.attrs["_fused_horiz_gated"] = (
            ga_out_id, act_str, slot_id, out_mode, tm_f, M, F, swap, need_ckpt, need_dwx,
        )
        hz.attrs["_dead_outputs"] = [0, 1]
        ga.attrs["_elided_by_gemm_horiz_gated"] = True
        if bwd_ga is not None:
            bwd_ga.attrs["_s2f6_ckpt_aux_id"] = ga_out_id
