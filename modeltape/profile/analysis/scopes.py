"""Hierarchical .tape block scope reconstruction from flat SSA IRGraph."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from modeltape.ir.graph import IRGraph, Node
from modeltape.ir.ops import OpKind

# Unambiguous GDN / linear-attention-only parameter names and op kinds.
# Note: `w_g` is deliberately NOT in this set because standard SwiGLU FFNs use
# `(w_g, w_u, w_d)` while GDN blocks use `w_g` alongside GDN-only ops/params.
_GDN_ONLY_PARAMS: frozenset[str] = frozenset({
    "w_qkv", "w_conv", "w_z", "w_beta", "w_onorm", "a_log", "dt_bias",
})

_GDN_OPS: frozenset[OpKind] = frozenset({
    OpKind.GDN, OpKind.KDA, OpKind.SSD, OpKind.CAUSAL_CONV1D_SILU, OpKind.RMSNORM_GATED,
})

_SUBMODULE_FROM_PARAM: dict[str, tuple[str, str]] = {
    # Attention / QSA / Sparse Indexer
    "w_q": ("attn", "q_proj"),
    "w_k": ("attn", "k_proj"),
    "w_v": ("attn", "v_proj"),
    "w_o": ("attn", "o_proj"),
    "w_qn": ("attn", "q_norm"),
    "w_kn": ("attn", "k_norm"),
    "w_sink": ("attn", "attn_sink"),
    "w_iq": ("attn", "idx_q_proj"),
    "w_ik": ("attn", "idx_k_proj"),
    "w_iw": ("attn", "idx_w_proj"),
    "w_n1": ("attn", "pre_norm"),
    # GDN / KDA / SSD Linear Attention (unambiguous params)
    "w_qkv": ("gdn", "qkv_proj"),
    "w_conv": ("gdn", "causal_conv1d"),
    "w_z": ("gdn", "z_gate_proj"),
    "w_beta": ("gdn", "beta_proj"),
    "w_onorm": ("gdn", "out_rmsnorm"),
    "a_log": ("gdn", "a_log"),
    "dt_bias": ("gdn", "dt_bias"),
    # Dense FFN / SwiGLU (supports both w_gate/w_up/w_down and w_g/w_u/w_d)
    "w_n2": ("ffn", "ffn_norm"),
    "w_gate": ("ffn", "gate_proj"),
    "w_up": ("ffn", "up_proj"),
    "w_down": ("ffn", "down_proj"),
    "w_g": ("ffn", "gate_proj"),
    "w_u": ("ffn", "up_proj"),
    "w_d": ("ffn", "down_proj"),
    # MoE
    "w_rtr": ("moe", "router"),
    "b_rtr": ("moe", "router_bias"),
    "w_eg": ("moe", "experts_gate"),
    "w_eu": ("moe", "experts_up"),
    "w_ed": ("moe", "experts_down"),
    # Engram / PLE / mHC / AttnRes
    "w_eng_tbl": ("engram", "engram_table"),
    "w_eng_k": ("engram", "engram_k"),
    "w_eng_v": ("engram", "engram_v"),
    "w_ple": ("ple", "ple"),
    # MTP / Head / Embeddings / Loop injection
    "w_tok": ("embed", "tok_embed"),
    "w_lm": ("head", "lm_head"),
    "w_out": ("head", "final_norm"),
    "w_inj": ("inject", "input_inject"),
    "w_mtp_en": ("mtp", "mtp_emb_norm"),
    "w_mtp_proj": ("mtp", "mtp_proj"),
    "w_mtp_out": ("mtp", "mtp_norm"),
}


@dataclass
class NodeScopeInfo:
    node_id: int
    scope_path: str       # e.g. "SmolLM2/layers.0/attn" or "OuroLooped/core (looped 3×)/iter_0/core.0/attn"
    block_name: str       # e.g. "layers.0" or "core.0" or "embed"
    submodule: str        # e.g. "attn", "gdn", "ffn", "moe", "head"
    label: str            # concise display label e.g. "q_proj + k_proj + v_proj (GEMM_HORIZ)"
    phase: str            # "fwd" | "recompute" | "bwd"
    recompute_group: str | None


def _split_param_name(pname: str) -> tuple[str | None, str]:
    if "." in pname:
        block_prefix, leaf = pname.rsplit(".", 1)
        return block_prefix, leaf.lower()
    return None, pname.lower()


def _param_block_and_role(
    pname: str, block_has_gdn: set[str] | None = None
) -> tuple[str | None, str | None, str | None]:
    """Split 'layers.3.w_q' -> ('layers.3', 'attn', 'q_proj'), respecting GDN vs SwiGLU `w_g`."""
    block_prefix, leaf = _split_param_name(pname)
    if leaf == "w_g" and block_has_gdn is not None and block_prefix in block_has_gdn:
        return block_prefix, "gdn", "decay_g_proj"
    sub, label = _SUBMODULE_FROM_PARAM.get(leaf, (None, leaf))
    return block_prefix, sub, label


def _detect_looped_blocks(
    graph: IRGraph, fwd_blocks: dict[int, str]
) -> tuple[dict[str, int], dict[int, str]]:
    """Detect shared recurrent core blocks (e.g. OuroLooped core.0..C-1 reused across R recompute_groups)."""
    root_groups: dict[str, list[str]] = {}
    leaf_groups: dict[str, set[str]] = defaultdict(set)
    for nd in graph.nodes:
        if nd.is_backward:
            continue
        blk = fwd_blocks.get(nd.id)
        if not blk or not nd.recompute_group:
            continue
        root = blk.split(".", 1)[0]
        seen = root_groups.setdefault(root, [])
        if nd.recompute_group not in seen:
            seen.append(nd.recompute_group)
        if "." in blk:
            leaf_groups[blk].add(nd.recompute_group)

    looped_roots: dict[str, int] = {}
    for blk, grps in leaf_groups.items():
        if len(grps) >= 2:
            root = blk.split(".", 1)[0]
            looped_roots[root] = max(looped_roots.get(root, 0), len(root_groups.get(root, [])))

    node_loop_tag: dict[int, str] = {}
    for root in looped_roots:
        grp_to_iter = {g: idx for idx, g in enumerate(root_groups.get(root, []))}
        for nd in graph.nodes:
            if nd.is_backward:
                continue
            blk = fwd_blocks.get(nd.id, "")
            if blk == root or blk.startswith(root + ".") or nd.recompute_group in grp_to_iter:
                if nd.recompute_group in grp_to_iter:
                    node_loop_tag[nd.id] = f"iter_{grp_to_iter[nd.recompute_group]}"
    return looped_roots, node_loop_tag


def _build_scope_path(
    model_root: str,
    blk: str,
    sub: str,
    loop_tag: str | None,
    looped_roots: dict[str, int],
) -> str:
    parts = [model_root]
    if loop_tag and looped_roots:
        root = blk.split(".", 1)[0]
        if root in looped_roots:
            parts.extend([f"{root} (looped {looped_roots[root]}\u00d7)", loop_tag, blk])
            if sub and sub != blk and sub != root:
                parts.append(sub)
            return "/".join(parts)
        first_root = next(iter(looped_roots))
        parts.extend([f"{first_root} (looped {looped_roots[first_root]}\u00d7)", loop_tag, blk])
        return "/".join(parts)

    if "." in blk:
        parent_group = blk.split(".", 1)[0]
        if parent_group in ("prelude", "coda", "core"):
            parts.append(parent_group)
        parts.append(blk)
        if sub and sub != blk:
            parts.append(sub)
    else:
        parts.append(blk)
        if sub and sub != blk and sub not in ("embed", "head", "engram", "mtp"):
            parts.append(sub)
    return "/".join(parts)


def _seed_forward_scopes(
    fwd_nodes: list[Node],
) -> tuple[dict[int, str], dict[int, str], dict[int, str], set[str], set[str]]:
    """Pass 1: seed forward block/submodule/label from parameter names and op-kind semantics."""
    fwd_block: dict[int, str] = {}
    fwd_sub: dict[int, str] = {}
    fwd_label: dict[int, str] = {}
    block_has_gdn: set[str] = set()
    block_has_moe: set[str] = set()

    # Pre-scan blocks that unambiguously contain GDN/linear-attention params or MoE params.
    for nd in fwd_nodes:
        for iv in nd.inputs:
            if iv.is_param and iv.param_name:
                blk, leaf = _split_param_name(iv.param_name)
                if blk:
                    if leaf in _GDN_ONLY_PARAMS:
                        block_has_gdn.add(blk)
                    elif leaf in ("w_rtr", "w_eg", "w_eu", "w_ed"):
                        block_has_moe.add(blk)

    for nd in fwd_nodes:
        if nd.op == OpKind.GEMM_HORIZ:
            param_labels: list[str] = []
            for iv in nd.inputs[1:]:
                if iv.is_param and iv.param_name:
                    blk, sub, lbl = _param_block_and_role(iv.param_name, block_has_gdn)
                    if blk and nd.id not in fwd_block:
                        fwd_block[nd.id] = blk
                    elif sub and nd.id not in fwd_block:
                        fwd_block[nd.id] = sub
                    if sub and nd.id not in fwd_sub:
                        fwd_sub[nd.id] = sub
                    if lbl:
                        param_labels.append(lbl)
            if param_labels:
                fwd_label[nd.id] = " + ".join(param_labels)
        else:
            for iv in nd.inputs:
                if iv.is_param and iv.param_name:
                    blk, sub, lbl = _param_block_and_role(iv.param_name, block_has_gdn)
                    if blk:
                        fwd_block[nd.id] = blk
                    elif sub:
                        fwd_block.setdefault(nd.id, sub)
                    if sub:
                        fwd_sub[nd.id] = sub
                    if lbl:
                        fwd_label[nd.id] = lbl
                    break

        # Refine op-driven submodule cues (CE/HIRE_CE always belong to head/mtp even with tied w_tok!)
        if nd.op in _GDN_OPS:
            fwd_sub[nd.id] = "gdn"
            if nd.id in fwd_block:
                block_has_gdn.add(fwd_block[nd.id])
        elif nd.op in (OpKind.ATTN, OpKind.ROPE, OpKind.QK_NORM_ROPE, OpKind.SPARSE_INDEX, OpKind.SPARSE_INDEX_KL):
            fwd_sub[nd.id] = "attn"
        elif nd.op in (OpKind.MOE, OpKind.MOE_AUX_LOSS):
            fwd_sub[nd.id] = "moe"
            if nd.id in fwd_block:
                block_has_moe.add(fwd_block[nd.id])
        elif nd.op == OpKind.ENGRAM:
            fwd_block[nd.id] = "engram"
            fwd_sub[nd.id] = "engram"
        elif nd.op == OpKind.EMBED:
            fwd_block[nd.id] = "embed"
            fwd_sub[nd.id] = "embed"
        elif nd.op in (OpKind.CE, OpKind.HIRE_CE):
            if nd.attrs.get("shift", 0):
                fwd_block[nd.id] = "mtp"
                fwd_sub[nd.id] = "mtp"
                fwd_label[nd.id] = "mtp_ce"
            else:
                fwd_block[nd.id] = "head"
                fwd_sub[nd.id] = "head"
                fwd_label[nd.id] = "lm_head"

    return fwd_block, fwd_sub, fwd_label, block_has_gdn, block_has_moe


def _propagate_forward_scopes(
    fwd_nodes: list[Node],
    val_producer: dict[int, int],
    fwd_block: dict[int, str],
    fwd_sub: dict[int, str],
    fwd_label: dict[int, str],
    block_has_gdn: set[str],
    block_has_moe: set[str],
) -> None:
    """Pass 2: propagate block & submodule across unseeded forward nodes and normalize GDN/MoE blocks."""
    last_blk = "embed"
    last_sub = "embed"
    last_rc: str | None = None
    for idx, nd in enumerate(fwd_nodes):
        if nd.id in fwd_block:
            last_blk = fwd_block[nd.id]
            last_sub = fwd_sub.get(nd.id, last_sub)
            last_rc = nd.recompute_group
            continue

        chosen_blk = None
        chosen_sub = None
        for iv in nd.inputs:
            pid = val_producer.get(iv.id)
            if pid is not None and pid in fwd_block:
                chosen_blk = fwd_block[pid]
                chosen_sub = fwd_sub.get(pid)
                break
        if chosen_blk is None:
            for nxt in fwd_nodes[idx + 1 : idx + 6]:
                if nxt.recompute_group == nd.recompute_group and nxt.id in fwd_block:
                    chosen_blk = fwd_block[nxt.id]
                    chosen_sub = fwd_sub.get(nxt.id)
                    break
        if chosen_blk is None:
            chosen_blk = last_blk if nd.recompute_group == last_rc else "model"
            chosen_sub = last_sub
        fwd_block[nd.id] = chosen_blk
        if nd.id not in fwd_sub and chosen_sub:
            fwd_sub[nd.id] = chosen_sub
        last_blk = chosen_blk
        last_rc = nd.recompute_group

    # Catch any GDN/MoE ops whose block was determined during propagation
    for nd in fwd_nodes:
        blk = fwd_block.get(nd.id, "")
        if not blk:
            continue
        if nd.op in _GDN_OPS:
            block_has_gdn.add(blk)
        elif nd.op in (OpKind.MOE, OpKind.MOE_AUX_LOSS):
            block_has_moe.add(blk)

    # Normalize: only blocks that ACTUALLY have GDN ops/params map `w_g` / `attn` -> `gdn`!
    for nd in fwd_nodes:
        blk = fwd_block.get(nd.id, "")
        sub = fwd_sub.get(nd.id, "")
        if blk in block_has_gdn:
            if sub == "attn":
                fwd_sub[nd.id] = "gdn"
            for iv in nd.inputs:
                if iv.is_param and iv.param_name and _split_param_name(iv.param_name)[1] == "w_g":
                    fwd_sub[nd.id] = "gdn"
                    fwd_label[nd.id] = "decay_g_proj"
                    break
        if blk in block_has_moe and sub == "ffn":
            fwd_sub[nd.id] = "moe"


def _resolve_backward_scopes(
    model_root: str,
    fwd_nodes: list[Node],
    bwd_nodes: list[Node],
    val_producer: dict[int, int],
    looped_roots: dict[str, int],
    block_has_gdn: set[str],
    scopes: dict[int, NodeScopeInfo],
    fwd_scope_by_val: dict[int, NodeScopeInfo],
) -> None:
    """Pass 3: match recomputed & backward nodes to their corresponding forward block scopes."""
    recomp_group_nodes: dict[str, list[Node]] = defaultdict(list)
    for nd in fwd_nodes:
        if nd.recompute_group:
            recomp_group_nodes[nd.recompute_group].append(nd)
    recomp_match_cursor: dict[str, int] = defaultdict(int)

    last_bwd_info: NodeScopeInfo | None = None
    active_recomp_group: str | None = None
    rc_idx = 0

    for nd in bwd_nodes:
        is_recomp = bool(nd.attrs.get("_recomputed", False))
        phase = "recompute" if is_recomp else "bwd"
        matched: NodeScopeInfo | None = None

        direct_blk = direct_sub = direct_lbl = None
        if nd.op in (OpKind.GEMM_HORIZ, OpKind.BWD_GEMM_HORIZ):
            plbls: list[str] = []
            for iv in nd.inputs[1:]:
                if iv.is_param and iv.param_name:
                    b, s, l = _param_block_and_role(iv.param_name, block_has_gdn)
                    if direct_blk is None and b:
                        direct_blk = b
                    if direct_sub is None and s:
                        direct_sub = s
                    if l:
                        plbls.append(l)
            if plbls:
                direct_lbl = " + ".join(plbls)
        else:
            for iv in nd.inputs:
                if iv.is_param and iv.param_name:
                    direct_blk, direct_sub, direct_lbl = _param_block_and_role(iv.param_name, block_has_gdn)
                    break

        if is_recomp:
            if active_recomp_group is None or rc_idx >= len(recomp_group_nodes.get(active_recomp_group, [])):
                for grp in reversed(list(recomp_group_nodes.keys())):
                    if recomp_match_cursor[grp] > 0:
                        continue
                    grp_list = recomp_group_nodes[grp]
                    if grp_list and grp_list[0].op == nd.op:
                        orig_params = [v.param_name for v in grp_list[0].inputs if v.is_param]
                        cur_params = [v.param_name for v in nd.inputs if v.is_param]
                        if orig_params == cur_params:
                            active_recomp_group = grp
                            rc_idx = 0
                            break
            if active_recomp_group is not None:
                grp_list = recomp_group_nodes[active_recomp_group]
                if rc_idx < len(grp_list):
                    matched = scopes.get(grp_list[rc_idx].id)
                    rc_idx += 1
                    recomp_match_cursor[active_recomp_group] = rc_idx
        else:
            active_recomp_group = None
            rc_idx = 0
            for iv in reversed(nd.inputs):
                if iv.id in fwd_scope_by_val:
                    matched = fwd_scope_by_val[iv.id]
                    break
            if matched is None and direct_blk:
                sub_use = "gdn" if (direct_blk in block_has_gdn and direct_sub == "attn") else (direct_sub or "ops")
                path = _build_scope_path(model_root, direct_blk, sub_use, None, looped_roots)
                matched = NodeScopeInfo(nd.id, path, direct_blk, sub_use, direct_lbl or nd.op.name, "bwd", None)

        if matched is None and nd.op == OpKind.GRAD_ACCUM:
            for iv in nd.inputs:
                pid = val_producer.get(iv.id)
                if pid is not None and pid in scopes:
                    matched = scopes[pid]
                    break
            if matched is None and nd.outputs and nd.outputs[0].name:
                matched = last_bwd_info

        if matched is None:
            if direct_blk:
                sub_use = "gdn" if (direct_blk in block_has_gdn and direct_sub == "attn") else (direct_sub or "ops")
                path = _build_scope_path(model_root, direct_blk, sub_use, None, looped_roots)
                matched = NodeScopeInfo(nd.id, path, direct_blk, sub_use, direct_lbl or nd.op.name, phase, None)
            elif last_bwd_info is not None:
                matched = last_bwd_info
            else:
                matched = NodeScopeInfo(nd.id, f"{model_root}/head", "head", "head", nd.op.name, phase, None)

        if is_recomp:
            lbl = f"@rc {matched.label}"
        elif direct_lbl:
            lbl = f"{direct_lbl} ({nd.op.name})"
        elif nd.op == OpKind.FUSED_ELEMWISE_BWD and nd.attrs.get("op_sig"):
            lbl = f"bwd_fused[{nd.attrs['op_sig']}]"
        else:
            lbl = nd.op.name

        info = NodeScopeInfo(
            node_id=nd.id,
            scope_path=matched.scope_path,
            block_name=matched.block_name,
            submodule=matched.submodule,
            label=lbl,
            phase=phase,
            recompute_group=matched.recompute_group,
        )
        scopes[nd.id] = info
        for ov in nd.outputs:
            fwd_scope_by_val.setdefault(ov.id, info)
        last_bwd_info = info


def infer_node_scopes(graph: IRGraph) -> tuple[dict[int, NodeScopeInfo], dict[str, int]]:
    """Reconstruct accurate hierarchical .tape block scopes for every forward, recompute, and backward SSA node."""
    model_root = graph.name or "Model"
    fwd_nodes = [nd for nd in graph.nodes if not nd.is_backward]
    bwd_nodes = [nd for nd in graph.nodes if nd.is_backward]
    val_producer = {ov.id: nd.id for nd in graph.nodes for ov in nd.outputs}

    fwd_block, fwd_sub, fwd_label, block_has_gdn, block_has_moe = _seed_forward_scopes(fwd_nodes)
    _propagate_forward_scopes(fwd_nodes, val_producer, fwd_block, fwd_sub, fwd_label, block_has_gdn, block_has_moe)
    looped_roots, node_loop_tag = _detect_looped_blocks(graph, fwd_block)

    scopes: dict[int, NodeScopeInfo] = {}
    fwd_scope_by_val: dict[int, NodeScopeInfo] = {}
    for nd in fwd_nodes:
        blk = fwd_block.get(nd.id, "model")
        sub = fwd_sub.get(nd.id, "ops")
        path = _build_scope_path(model_root, blk, sub, node_loop_tag.get(nd.id), looped_roots)
        base_lbl = fwd_label.get(nd.id)
        if base_lbl:
            lbl = f"{base_lbl} ({nd.op.name})"
        elif nd.op == OpKind.FUSED_ELEMWISE and nd.attrs.get("op_sig"):
            lbl = f"fused[{nd.attrs['op_sig']}]"
        else:
            lbl = nd.op.name
        info = NodeScopeInfo(nd.id, path, blk, sub, lbl, "fwd", nd.recompute_group)
        scopes[nd.id] = info
        for ov in nd.outputs:
            fwd_scope_by_val[ov.id] = info

    _resolve_backward_scopes(
        model_root, fwd_nodes, bwd_nodes, val_producer, looped_roots, block_has_gdn, scopes, fwd_scope_by_val
    )
    return scopes, looped_roots
