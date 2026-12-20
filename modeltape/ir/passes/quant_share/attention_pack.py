"""Attention-coupled quantization planning: QK_NORM_ROPE/ROPE -> ATTN NVFP4 pack & ATTN -> o_proj quant."""

from __future__ import annotations

from modeltape.ir.graph import Node
from modeltape.ir.ops import VIEW_OPS, OpKind
from modeltape.ir.passes.quant_share.common import _color_intervals, _fwd_x_quant_sig


def _plan_attn_o_proj_quant(
    nodes: list[Node],
    cons: dict[int, list[Node]],
    node_pos: dict[int, int],
    graph_out_ids: set[int],
    next_fwd_slot: int,
) -> int:
    """Fuse dense NVFP4/QAT/SP4 ATTN -> downstream o_proj GEMM operand A quantization directly from registers."""
    from modeltape.ops.attention.config import meta_kw, nvfp4_dense_bucket, resolve_attn_mode

    _NVFP4_BKT_DPAD_V = {"d64": 64, "d96": 96, "d128": 128, "mla192": 128, "d256": 256, "d512": 512}
    new_intervals: list[tuple[int, int, tuple[Node, list[Node], tuple, int]]] = []
    for idx, nd in enumerate(nodes):
        if nd.op != OpKind.ATTN:
            continue
        is_recomp = bool(nd.attrs.get("_recomputed", False))
        if nd.is_backward and not is_recomp:
            continue
        pos, kws = meta_kw(nd, nd.inputs)
        if len(pos) < 3 or "indices" in kws:
            continue
        q_v, _, v_v = pos[0], pos[1], pos[2]
        if len(q_v.shape) != 3 or len(v_v.shape) != 3 or q_v.dtype != "bf16":
            continue
        T, H_q, D_k = q_v.shape
        D_v = v_v.shape[-1]
        if T < 64:
            continue
        mode = resolve_attn_mode(nd, T, D_k, D_v, False)
        if mode not in ("nvfp4", "nvfp4_qat", "nvfp4_sp"):
            continue
        bkt = nvfp4_dense_bucket(D_k, D_v, mode)
        if mode == "nvfp4_sp" and bkt not in ("d64", "d96", "d128"):
            continue
        d_pad_v = 128 if (bkt == "d256" and D_v <= 128) else _NVFP4_BKT_DPAD_V.get(bkt)
        if d_pad_v is None or D_v != d_pad_v:
            continue

        o_val = nd.outputs[0]
        # Walk forward consumers (skipping BWD_ATTN / non-matching backward nodes) through 0+ VIEW_OPS
        cur = o_val
        for _ in range(8):
            fwd_cs = [
                c for c in cons.get(cur.id, ())
                if (not c.is_backward or bool(c.attrs.get("_recomputed", False)))
                and bool(c.attrs.get("_recomputed", False)) == is_recomp
                and c.stream == nd.stream
                and c.recompute_group == nd.recompute_group
            ]
            if len(fwd_cs) == 1 and fwd_cs[0].op in VIEW_OPS and len(fwd_cs[0].outputs) == 1:
                cur = fwd_cs[0].outputs[0]
                continue
            break

        fwd_gemms = [
            c for c in cons.get(cur.id, ())
            if c.op in (OpKind.GEMM, OpKind.GEMM_HORIZ)
            and (not c.is_backward or bool(c.attrs.get("_recomputed", False)))
            and bool(c.attrs.get("_recomputed", False)) == is_recomp
            and c.inputs[0].id == cur.id
            and c.stream == nd.stream
        ]
        if not fwd_gemms:
            continue
        sigs = [_fwd_x_quant_sig(c) for c in fwd_gemms]
        sig0 = sigs[0]
        if sig0 is None or sig0[0] != "bs" or sig0[1] not in (0, 2, 5) or any(s != sig0 for s in sigs):
            continue
        _, qmode, tm, sm, sk = sig0
        if sm != T or sk != H_q * D_v:
            continue
        existing = fwd_gemms[0].attrs.get("_fwd_x_qcache")
        if existing is not None and all(
            c.attrs.get("_fwd_x_qcache", (None, -1))[1] == existing[1] for c in fwd_gemms
        ):
            slot_id = existing[1]
            nd.attrs["_fused_attn_o_q"] = (slot_id, qmode, tm, sm, sk, cur.id)
            for c in fwd_gemms:
                c.attrs["_fwd_x_qcache"] = ("get", slot_id)
        elif all("_fwd_x_qcache" not in c.attrs for c in fwd_gemms):
            end_idx = max(node_pos[c.id] for c in fwd_gemms)
            new_intervals.append((idx, end_idx, (nd, fwd_gemms, sig0, cur.id)))

    max_used = next_fwd_slot - 1
    for rel_slot, (attn_nd, fwd_gemms, sig0, leaf_id) in _color_intervals(new_intervals):
        slot_id = next_fwd_slot + rel_slot
        max_used = max(max_used, slot_id)
        _, qmode, tm, sm, sk = sig0
        attn_nd.attrs["_fused_attn_o_q"] = (slot_id, qmode, tm, sm, sk, leaf_id)
        for c in fwd_gemms:
            c.attrs["_fwd_x_qcache"] = ("get", slot_id)
    return max_used + 1


def _plan_qk_rope_attn_pack(
    nodes: list[Node],
    cons: dict[int, list[Node]],
    graph_out_ids: set[int],
) -> None:
    """Fuse QK_NORM_ROPE / 2-out ROPE directly into dense ATTN pack (NVFP4, nvfp4_sp, MXFP8; d64..d512)."""
    from modeltape.ops.attention.config import meta_kw, mxfp8_bucket, nvfp4_dense_bucket, resolve_attn_mode

    _NVFP4_BKT_DPAD = {"d64": 64, "d96": 96, "d128": 128, "d256": 256, "d512": 512}
    _SUPPORTED_DH = (64, 96, 128, 256, 512)

    for nd in nodes:
        is_recomp = bool(nd.attrs.get("_recomputed", False))
        if (nd.is_backward and not is_recomp) or nd.op not in (OpKind.QK_NORM_ROPE, OpKind.ROPE):
            continue
        if len(nd.outputs) != 2:
            continue
        q_out, k_out = nd.outputs[0], nd.outputs[1]
        if q_out.dtype != "bf16" or k_out.dtype != "bf16":
            continue
        if len(q_out.shape) != 3 or len(k_out.shape) != 3:
            continue
        T, Hq, Dh = q_out.shape
        T2, Hkv, Dh2 = k_out.shape
        if T != T2 or Dh != Dh2 or Dh not in _SUPPORTED_DH or Hq <= 0 or Hkv <= 0:
            continue
        rdim = int(nd.attrs.get("rotary_dim", Dh))
        if rdim < 0 or rdim > Dh or (rdim % 2) != 0:
            continue

        q_cons = cons.get(q_out.id, [])
        k_cons = cons.get(k_out.id, [])
        attn_matches: list[tuple[Node, int, str]] = []
        for c in q_cons:
            c_rc = bool(c.attrs.get("_recomputed", False))
            if (
                (c.is_backward and not c_rc)
                or c_rc != is_recomp
                or c.op != OpKind.ATTN
                or c.stream != nd.stream
                or c.recompute_group != nd.recompute_group
            ):
                continue
            pos, kws = meta_kw(c, c.inputs)
            if len(pos) < 3 or pos[0].id != q_out.id or pos[1].id != k_out.id or "indices" in kws:
                continue
            D_v = pos[2].shape[-1]
            mode = resolve_attn_mode(c, T, Dh, D_v, False)
            if mode in ("nvfp4", "nvfp4_qat", "nvfp4_sp"):
                bkt = nvfp4_dense_bucket(Dh, D_v, mode)
                d_pad = _NVFP4_BKT_DPAD.get(bkt)
                if d_pad is None or Dh != d_pad:
                    continue
                pack_mode = "nvfp4_sp" if mode == "nvfp4_sp" else "nvfp4"
                attn_matches.append((c, d_pad, pack_mode))
            elif mode == "mxfp8":
                dk_p, _ = mxfp8_bucket(Dh, D_v)
                if dk_p not in _SUPPORTED_DH or Dh != dk_p:
                    continue
                attn_matches.append((c, dk_p, "mxfp8"))

        if len(attn_matches) != 1:
            continue
        attn_nd, d_pad, pack_mode = attn_matches[0]
        if attn_nd.attrs.get("_skip_qk_pack"):
            continue
        attn_out_id = attn_nd.outputs[0].id

        def _only_attn_and_bwd(val_id: int, v_cons: list[Node]) -> bool:
            if val_id in graph_out_ids:
                return False
            for c in v_cons:
                if c.id == attn_nd.id:
                    continue
                if c.op == OpKind.BWD_ATTN and c.stream == attn_nd.stream:
                    n_dy = int(c.attrs.get("n_out_grads", 1))
                    n_in = int(c.attrs.get("n_fwd_ins", 0))
                    if len(c.inputs) > n_dy + n_in and c.inputs[n_dy + n_in].id == attn_out_id:
                        continue
                return False
            return True

        need_k_bf16 = not _only_attn_and_bwd(k_out.id, k_cons)
        if pack_mode == "mxfp8":
            # mt_attn_mxfp8_fwd consumes Q_bf16 directly and emits Q_fp8/SFQ overlapped with QMMA.
            need_q_bf16 = True
        else:
            need_q_bf16 = not _only_attn_and_bwd(q_out.id, q_cons)
        dead: list[int] = []
        if not need_q_bf16:
            dead.append(0)
        if not need_k_bf16:
            dead.append(1)
        if dead:
            nd.attrs["_dead_outputs"] = dead
        nd.attrs["_fused_attn_qk_pack"] = (attn_out_id, d_pad, need_q_bf16, need_k_bf16)
        nd.attrs["_fused_attn_qk_pack_mode"] = pack_mode
        attn_nd.attrs["_skip_qk_pack"] = True
