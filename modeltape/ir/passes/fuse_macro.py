"""Local macro-fusion pass: lowers recognized adjacent ops onto hand-tuned SM121A fused kernels."""

from __future__ import annotations

from modeltape.ir.graph import IRGraph, Node, Value
from modeltape.ir.ops import ELEMWISE_FUSIBLE_OPS, ELEMWISE_POINTWISE_OPS, OpKind


def _replace_value_uses(nodes: list[Node], old: Value, new: Value, skip_ids: set[int]) -> None:
    for nd in nodes:
        if nd.id in skip_ids:
            continue
        if any(v.id == old.id for v in nd.inputs):
            nd.inputs = tuple(new if v.id == old.id else v for v in nd.inputs)


def _try_merge_sibling_dca(
    nd: Node,
    new_nodes: list[Node],
    by_prod: dict[int, Node],
    dead_ids: set[int],
) -> bool:
    """Merge sibling DCA_MIX nodes sharing the exact same history stack into 1 single-read multi-head op."""
    K = int(nd.attrs.get("dca_k", max(1, len(nd.inputs) - 2)))
    counts = [int(c) for c in nd.attrs.get("dca_head_counts", [len(nd.outputs)])]
    G = len(counts)
    M = sum(counts)
    h_key = tuple(v.id for v in nd.inputs[:K])
    wb_vals = nd.inputs[K:]
    for prev_idx, prev in enumerate(new_nodes):
        if (
            prev.op == OpKind.DCA_MIX
            and int(prev.attrs.get("dca_k", -1)) == K
            and bool(prev.attrs.get("dca_b_per_channel", False)) == bool(nd.attrs.get("dca_b_per_channel", False))
            and tuple(v.id for v in prev.inputs[:K]) == h_key
            and prev.recompute_group == nd.recompute_group
            and prev.stage == nd.stage
            and prev.stream == nd.stream
            and (int(prev.attrs.get("dca_heads", len(prev.outputs))) + M) <= 8
        ):
            wb_ready = all(
                (by_prod.get(v.id) is None) or any(x.id == by_prod[v.id].id for x in new_nodes[:prev_idx])
                for v in wb_vals
            )
            if not wb_ready:
                continue
            p_counts = [int(c) for c in prev.attrs.get("dca_head_counts", [len(prev.outputs)])]
            pG = len(p_counts)
            merged_ins = (
                prev.inputs[:K]
                + prev.inputs[K : K + pG]
                + nd.inputs[K : K + G]
                + prev.inputs[K + pG :]
                + nd.inputs[K + G :]
            )
            merged_counts = p_counts + counts
            merged_attrs = dict(prev.attrs)
            merged_attrs["dca_k"] = K
            merged_attrs["dca_heads"] = sum(merged_counts)
            merged_attrs["dca_head_counts"] = merged_counts
            fused = Node(
                id=prev.id,
                op=OpKind.DCA_MIX,
                inputs=merged_ins,
                outputs=prev.outputs + nd.outputs,
                attrs=merged_attrs,
                stream=prev.stream,
                recompute_group=prev.recompute_group,
                stage=prev.stage,
            )
            for o in fused.outputs:
                o.producer = fused.id
                by_prod[o.id] = fused
            new_nodes[prev_idx] = fused
            dead_ids.add(nd.id)
            return True
    return False


def fuse_macro_patterns(graph: IRGraph, *, enable_hire_ce: bool = True) -> IRGraph:
    """Match known SM121A fused-kernel patterns without rigid model templates."""
    # Run iteratively until fixed point (max 4 tiny passes over flat node list)
    for _ in range(4):
        changed = False
        nodes = graph.nodes
        cons = graph.value_consumers()
        by_prod: dict[int, Node] = {o.id: nd for nd in nodes for o in nd.outputs}
        dead_ids: set[int] = set()
        new_nodes: list[Node] = []

        i = 0
        while i < len(nodes):
            nd = nodes[i]
            if nd.id in dead_ids:
                i += 1
                continue

            # 1. CONV1D + single-use SILU -> CAUSAL_CONV1D_SILU
            if nd.op == OpKind.CONV1D:
                out0 = nd.outputs[0]
                cs = cons.get(out0.id, [])
                if len(cs) == 1 and cs[0].op == OpKind.SILU and cs[0].recompute_group == nd.recompute_group:
                    silu_nd = cs[0]
                    fused = Node(
                        id=nd.id,
                        op=OpKind.CAUSAL_CONV1D_SILU,
                        inputs=nd.inputs,
                        outputs=silu_nd.outputs,
                        attrs={**nd.attrs, "apply_silu": True},
                        stream=nd.stream,
                        recompute_group=nd.recompute_group,
                        stage=nd.stage,
                    )
                    fused.outputs[0].producer = fused.id
                    dead_ids.add(silu_nd.id)
                    new_nodes.append(fused)
                    changed = True
                    i += 1
                    continue

            # 2. RMSNORM(o, w) * SILU(z) -> RMSNORM_GATED(o, z, w)
            if nd.op == OpKind.MUL and len(nd.inputs) == 2:
                a, b = nd.inputs
                pa, pb = by_prod.get(a.id), by_prod.get(b.id)
                if pa and pb:
                    # Handle either operand order
                    pair = None
                    if pa.op == OpKind.RMSNORM and pb.op == OpKind.SILU:
                        pair = (pa, pb)
                    elif pb.op == OpKind.RMSNORM and pa.op == OpKind.SILU:
                        pair = (pb, pa)
                    if pair is not None:
                        rn_nd, si_nd = pair
                        if (
                            len(cons.get(rn_nd.outputs[0].id, [])) == 1
                            and len(cons.get(si_nd.outputs[0].id, [])) == 1
                            and rn_nd.recompute_group == nd.recompute_group
                            and si_nd.recompute_group == nd.recompute_group
                            and rn_nd.inputs[0].shape == si_nd.inputs[0].shape
                        ):
                            o_in, w_in = rn_nd.inputs[0], rn_nd.inputs[1]
                            z_in = si_nd.inputs[0]
                            fused = Node(
                                id=nd.id,
                                op=OpKind.RMSNORM_GATED,
                                inputs=(o_in, z_in, w_in),
                                outputs=nd.outputs,
                                attrs={"eps": rn_nd.attrs.get("eps", 1e-6)},
                                stream=nd.stream,
                                recompute_group=nd.recompute_group,
                                stage=nd.stage,
                            )
                            dead_ids.add(rn_nd.id)
                            dead_ids.add(si_nd.id)
                            new_nodes = [x for x in new_nodes if x.id not in (rn_nd.id, si_nd.id)]
                            new_nodes.append(fused)
                            changed = True
                            i += 1
                            continue

                    # 3. SILU(g) * u or GELU(g) * u -> FUSED_GATED_ACT(g, u)
                    #    Skip when embedded inside a larger multi-branch elementwise/norm DAG so
                    #    fuse_elemwise can collapse the entire DAG into 1 single-pass kernel!
                    act_pair = None
                    if pa.op in (OpKind.SILU, OpKind.GELU) and len(cons.get(a.id, [])) == 1:
                        act_pair = (pa, b)
                    elif pb.op in (OpKind.SILU, OpKind.GELU) and len(cons.get(b.id, [])) == 1:
                        act_pair = (pb, a)
                    if act_pair is not None:
                        act_nd, up_val = act_pair
                        p_up = by_prod.get(up_val.id)
                        up_is_single_ew = (
                            p_up is not None
                            and p_up.op in ELEMWISE_POINTWISE_OPS
                            and len(cons.get(up_val.id, [])) == 1
                        )
                        mul_cons = cons.get(nd.outputs[0].id, [])
                        feeds_ew_chain = (
                            len(mul_cons) == 1
                            and mul_cons[0].op in ELEMWISE_FUSIBLE_OPS
                            and mul_cons[0].recompute_group == nd.recompute_group
                        )
                        if (
                            not up_is_single_ew
                            and not feeds_ew_chain
                            and act_nd.inputs[0].shape == up_val.shape
                            and act_nd.recompute_group == nd.recompute_group
                        ):
                            act_name = "swiglu" if act_nd.op == OpKind.SILU else "geglu"
                            fused = Node(
                                id=nd.id,
                                op=OpKind.FUSED_GATED_ACT,
                                inputs=(act_nd.inputs[0], up_val),
                                outputs=nd.outputs,
                                attrs={"act": act_name},
                                stream=nd.stream,
                                recompute_group=nd.recompute_group,
                                stage=nd.stage,
                            )
                            dead_ids.add(act_nd.id)
                            new_nodes = [x for x in new_nodes if x.id != act_nd.id]
                            new_nodes.append(fused)
                            changed = True
                            i += 1
                            continue

            # 4. Dual ROPE(RMSNORM(q, wq), RMSNORM(k, wk), pos) -> QK_NORM_ROPE(q, k, wq, wk, pos)
            if nd.op == OpKind.ROPE and len(nd.outputs) == 2 and len(nd.inputs) >= 3:
                qn, kn, pos = nd.inputs[0], nd.inputs[1], nd.inputs[2]
                pq, pk = by_prod.get(qn.id), by_prod.get(kn.id)
                if (
                    pq and pk
                    and pq.op == OpKind.RMSNORM and pk.op == OpKind.RMSNORM
                    and pq.attrs.get("w_offset", 0.0) == pk.attrs.get("w_offset", 0.0)
                    and len(cons.get(qn.id, [])) == 1 and len(cons.get(kn.id, [])) == 1
                    and pq.recompute_group == nd.recompute_group and pk.recompute_group == nd.recompute_group
                ):
                    qkr_attrs = {**nd.attrs, "eps": pq.attrs.get("eps", 1e-6)}
                    if "w_offset" in pq.attrs:
                        qkr_attrs["w_offset"] = pq.attrs["w_offset"]
                    fused = Node(
                        id=nd.id,
                        op=OpKind.QK_NORM_ROPE,
                        inputs=(pq.inputs[0], pk.inputs[0], pq.inputs[1], pk.inputs[1], pos),
                        outputs=nd.outputs,
                        attrs=qkr_attrs,
                        stream=nd.stream,
                        recompute_group=nd.recompute_group,
                        stage=nd.stage,
                    )
                    dead_ids.add(pq.id)
                    dead_ids.add(pk.id)
                    new_nodes = [x for x in new_nodes if x.id not in (pq.id, pk.id)]
                    new_nodes.append(fused)
                    changed = True
                    i += 1
                    continue

            # 5. ADD(res, x) followed by RMSNORM(sum, w) -> RES_RMSNORM(x, res, w) -> (normed, sum)
            #    Only emit dual-output RES_RMSNORM when `sum` is ACTUALLY live outside RMSNORM (e.g. residual stream);
            #    when `sum` is single-use, keep ADD+RMSNORM for fuse_elemwise so `sum` is never materialized to DRAM!
            if nd.op == OpKind.RMSNORM and len(nd.inputs) >= 2:
                src, w_rn = nd.inputs[0], nd.inputs[1]
                p_add = by_prod.get(src.id)
                out_ids_g = {v.id for v in graph.outputs}
                sum_is_live = (len(cons.get(src.id, [])) > 1) or (src.id in out_ids_g)
                if (
                    sum_is_live
                    and p_add is not None
                    and p_add.op == OpKind.ADD
                    and len(p_add.inputs) == 2
                    and p_add.inputs[0].shape == p_add.inputs[1].shape
                    and p_add.recompute_group == nd.recompute_group
                    and p_add.stage == nd.stage
                ):
                    # Safe to hoist RES_RMSNORM to p_add's position ONLY if w_rn is available at p_add
                    # (params and earlier values always are!)
                    w_prod = by_prod.get(w_rn.id)
                    p_add_idx = next((idx for idx, x in enumerate(new_nodes) if x.id == p_add.id), -1)
                    w_ok = (w_prod is None) or any(x.id == w_prod.id for x in new_nodes[:p_add_idx])
                    if p_add_idx >= 0 and w_ok:
                        rn_attrs = {"eps": nd.attrs.get("eps", 1e-6)}
                        if "out_quant" in nd.attrs:
                            rn_attrs["out_quant"] = nd.attrs["out_quant"]
                        if "w_offset" in nd.attrs:
                            rn_attrs["w_offset"] = nd.attrs["w_offset"]
                        fused = Node(
                            id=p_add.id,
                            op=OpKind.RES_RMSNORM,
                            inputs=(p_add.inputs[0], p_add.inputs[1], w_rn),
                            outputs=(nd.outputs[0], p_add.outputs[0]),
                            attrs=rn_attrs,
                            stream=p_add.stream,
                            recompute_group=p_add.recompute_group,
                            stage=p_add.stage,
                        )
                        fused.outputs[0].producer = fused.id
                        fused.outputs[1].producer = fused.id
                        new_nodes[p_add_idx] = fused
                        dead_ids.add(nd.id)
                        changed = True
                        i += 1
                        continue

            # 6. CE(x, w_lm, targets) -> HIRE_CE when vocab is large (unless exact low-bit precision requested)
            if nd.op == OpKind.CE and enable_hire_ce and len(nd.inputs) >= 3:
                w_lm = nd.inputs[1]
                ce_prec = str(nd.attrs.get("precision", "") or "").lower().strip()
                default_hire = (w_lm.shape[0] >= 16384) and (ce_prec not in ("nvfp4", "mxfp8", "hybrid"))
                use_hire = bool(nd.attrs.get("hire", default_hire))
                if use_hire:
                    fused = Node(
                        id=nd.id,
                        op=OpKind.HIRE_CE,
                        inputs=nd.inputs,
                        outputs=nd.outputs,
                        attrs=dict(nd.attrs),
                        stream=nd.stream,
                        recompute_group=nd.recompute_group,
                        stage=nd.stage,
                    )
                    new_nodes.append(fused)
                    changed = True
                    i += 1
                    continue

            # 7. Merge sibling DCA_MIX nodes sharing the exact same history stack into 1 single-read multi-head op
            if nd.op == OpKind.DCA_MIX and _try_merge_sibling_dca(nd, new_nodes, by_prod, dead_ids):
                changed = True
                i += 1
                continue

            new_nodes.append(nd)
            i += 1

        graph.nodes = new_nodes
        if not changed:
            break

    return graph
