"""Per-op-family FLOPs and fusion-aware logical memory byte estimators (GEMM, Attention, MoE, CE, Norms)."""

from __future__ import annotations

from modeltape.ir.graph import Node, nbytes, numel
from modeltape.ir.ops import COLLECTIVE_OPS, OpKind, VIEW_OPS
from modeltape.profile.analysis.cost_kernels import _hire_plan_dims, _qmode_bpe


def _bpe_for_prec(prec: str) -> float:
    if prec in ("nvfp4_sparse", "sparse_2_4"):
        return 0.34375
    if "nvfp4" in prec or prec == "fp4":
        return 0.5625
    if prec == "mxfp8_sparse":
        return 0.640625
    if "mxfp8" in prec or prec == "fp8":
        return 1.03125
    return 2.0


def _gemm_bytes(
    M: int, N: int, K: int, prec: str, *, a_bpe: float = 2.0, b_bpe: float | None = None, out_bpe: float = 2.0
) -> tuple[int, int]:
    wb = _bpe_for_prec(prec) if b_bpe is None else b_bpe
    return int(M * K * a_bpe + N * K * wb), int(M * N * out_bpe)


def _gemm_cost(nd: Node, precision: str) -> tuple[int, int, int] | None:
    attrs = nd.attrs
    dead = set(int(i) for i in attrs.get("_dead_outputs", ()))
    q_bpe = _bpe_for_prec(precision)

    if nd.op == OpKind.GEMM_HORIZ and len(nd.inputs) >= 3:
        x = nd.inputs[0]
        M = numel(x.shape[:-1]) if x.shape else 1
        K = x.shape[-1] if x.shape else 1
        N = sum(w.shape[0] for w in nd.inputs[1:])
        fwd_xc = attrs.get("_fwd_x_qcache")
        a_bpe = q_bpe if (isinstance(fwd_xc, (tuple, list)) and fwd_xc[0] == "get") else 2.0
        br, bw = _gemm_bytes(M, N, K, precision, a_bpe=a_bpe)
        if dead:
            bw = max(0, bw - sum(nbytes(nd.outputs[i].shape, nd.outputs[i].dtype) for i in dead if i < len(nd.outputs)))
        return 2 * M * N * K, br, bw

    if nd.op == OpKind.GEMM and len(nd.inputs) >= 2:
        x, w = nd.inputs[0], nd.inputs[1]
        M = numel(x.shape[:-1]) if x.shape else 1
        K = x.shape[-1] if x.shape else 1
        N = w.shape[0] if w.shape else 1
        fwd_xc = attrs.get("_fwd_x_qcache")
        a_bpe = q_bpe if (isinstance(fwd_xc, (tuple, list)) and fwd_xc[0] == "get") else 2.0
        br, bw = _gemm_bytes(M, N, K, precision, a_bpe=a_bpe)
        if 0 in dead:
            bw = 0
        return 2 * M * N * K, br, bw

    if nd.op == OpKind.BWD_GEMM and "n_out_grads" in attrs:
        n_dy = int(attrs["n_out_grads"])
        diff_indices = set(int(k) for k in attrs.get("diff_indices", (0, 1)))
        if len(nd.inputs) > n_dy + 1:
            x, w = nd.inputs[n_dy], nd.inputs[n_dy + 1]
            M = numel(x.shape[:-1]) if x.shape else 1
            K = x.shape[-1] if x.shape else 1
            N = w.shape[0] if w.shape else 1
            dy_bpe = q_bpe if "_dy_dual_qcache" in attrs else 2.0
            dw_xc = attrs.get("_dw_x_qcache")
            x_dw_bpe = q_bpe if (isinstance(dw_xc, (tuple, list)) and dw_xc[0] == "get") else 2.0
            flops = br = bw = 0
            if 0 in diff_indices:
                flops += 2 * M * K * N
                r0, w0 = _gemm_bytes(M, K, N, precision, a_bpe=dy_bpe)
                if "_dx_accum_in_idx" in attrs:
                    r0 += int(M * K * 2)  # fused beta=1 read-modify-write
                br += r0
                bw += w0
            if 1 in diff_indices:
                flops += 2 * N * K * M
                r1, w1 = _gemm_bytes(N, K, M, precision, a_bpe=dy_bpe, b_bpe=x_dw_bpe)
                if "_dw_accum_in_idx" in attrs:
                    r1 += int(N * K * 2)
                br += r1
                bw += w1
            return flops, br, bw

    if nd.op == OpKind.BWD_GEMM_HORIZ:
        G = int(attrs.get("_horiz_g", 0))
        if G >= 2 and len(nd.inputs) >= 1 + 2 * G:
            x = nd.inputs[0]
            ws = nd.inputs[1 + G : 1 + 2 * G]
            M = numel(x.shape[:-1]) if x.shape else 1
            K = x.shape[-1] if x.shape else 1
            N_tot = sum(w.shape[0] for w in ws)
            dy_slots = attrs.get("_dy_dual_qcache_slots") or {}
            dy_q_n = sum(ws[g].shape[0] for g in range(G) if g in dy_slots)
            dy_bf16_n = N_tot - dy_q_n
            dw_xc = attrs.get("_dw_x_qcache")
            x_dw_bpe = q_bpe if (isinstance(dw_xc, (tuple, list)) and dw_xc[0] == "get") else 2.0
            flops = 4 * M * K * N_tot
            br = int(M * (dy_q_n * q_bpe + dy_bf16_n * 2.0) + N_tot * K * q_bpe + M * K * x_dw_bpe)
            bw = int(M * K * 2 + N_tot * K * 2)
            if "_dx_accum_in_idx" in attrs:
                br += int(M * K * 2)
            for g in (attrs.get("_dw_accum_in_map") or {}):
                if 0 <= g < G:
                    br += int(ws[g].shape[0] * K * 2)
            return flops, br, bw
    return None


def attn_node_flops(
    nd: Node, *, doc_len_sq_sum: int | None = None, num_docs: int | None = None
) -> int:
    """Exact Attention FLOPs honoring sparse indices, live packed `cu_seqlens` (sum L_d^2), or doc count."""
    op = nd.op
    if op not in (OpKind.ATTN, OpKind.BWD_ATTN):
        return 0
    q_idx = int(nd.attrs.get("n_out_grads", 0)) if op == OpKind.BWD_ATTN else 0
    if q_idx + 2 >= len(nd.inputs) or len(nd.inputs[q_idx].shape) < 3:
        return 0
    q_sh, v_sh = nd.inputs[q_idx].shape, nd.inputs[q_idx + 2].shape
    T, H, Dk, Dv = numel(q_sh[:-2]), q_sh[-2], q_sh[-1], v_sh[-1]
    if "indices" in nd.attrs.get("_kw_tensors", ()):
        k_eff = min(T, int(nd.attrs.get("top_k") or 2048))
        fwd_flops = int(2 * T * k_eff * H * (Dk + Dv))
    else:
        factor = 0.5 if bool(nd.attrs.get("causal", True)) else 1.0
        win = int(nd.attrs.get("window", nd.attrs.get("window_size", 0)) or 0)
        if doc_len_sq_sum is not None and doc_len_sq_sum > 0:
            sq_term = int(doc_len_sq_sum)
        elif num_docs is not None and num_docs > 1 and "cu_seqlens" in nd.attrs.get("_kw_tensors", ()):
            sq_term = int((T * T) // num_docs)
        else:
            sq_term = T * T
        if 0 < win < T:
            if bool(nd.attrs.get("causal", True)):
                win_pairs = int(T * win - (win * (win - 1)) // 2)
                fwd_flops = int(2 * min(int(sq_term * factor), win_pairs) * H * (Dk + Dv))
            else:
                win_pairs = int(min(sq_term, T * (2 * win - 1)))
                fwd_flops = int(2 * win_pairs * H * (Dk + Dv))
        else:
            fwd_flops = int(2 * sq_term * H * (Dk + Dv) * factor)
    return int(fwd_flops * 2.5) if op == OpKind.BWD_ATTN else fwd_flops


def _seq_mixer_cost(nd: Node, bytes_read: int, bytes_write: int) -> tuple[int, int, int] | None:
    op = nd.op
    if op in (OpKind.ATTN, OpKind.BWD_ATTN):
        flops = attn_node_flops(nd)
        if flops > 0:
            bw = bytes_write
            if op == OpKind.ATTN and "_fused_attn_o_q" in nd.attrs:
                _, qmode, _, M_o, K_o, _ = nd.attrs["_fused_attn_o_q"]
                _, qb = _qmode_bpe(int(qmode))
                bw += int(M_o * K_o * qb)
            return flops, bytes_read, bw

    if op in (OpKind.SPARSE_INDEX, OpKind.SPARSE_INDEX_KL, OpKind.BWD_SPARSE_INDEX_KL):
        q_idx = int(nd.attrs.get("n_out_grads", 0)) if op == OpKind.BWD_SPARSE_INDEX_KL else 0
        if q_idx < len(nd.inputs) and len(nd.inputs[q_idx].shape) >= 3:
            sh = nd.inputs[q_idx].shape
            base = int(numel(sh[:-2]) ** 2 * sh[-2] * sh[-1])
            return (base * 2 if op == OpKind.BWD_SPARSE_INDEX_KL else base), bytes_read, bytes_write

    if op in (OpKind.GDN, OpKind.BWD_GDN, OpKind.KDA, OpKind.BWD_KDA, OpKind.SSD, OpKind.BWD_SSD):
        q_idx = int(nd.attrs.get("n_out_grads", 0)) if op.name.startswith("BWD_") else 0
        if q_idx + 2 < len(nd.inputs) and len(nd.inputs[q_idx].shape) >= 3:
            q_sh, v_sh = nd.inputs[q_idx].shape, nd.inputs[q_idx + 2].shape
            T, H_v, Dk, Dv = numel(q_sh[:-2]), v_sh[-2], q_sh[-1], v_sh[-1]
            fwd_flops = int(T * H_v * (4 * 64 * Dk + 4 * Dk * Dv))
            return (int(fwd_flops * 2.5) if op.name.startswith("BWD_") else fwd_flops), bytes_read, bytes_write
    return None


def _structured_op_cost(
    nd: Node, precision: str, bytes_read: int, bytes_write: int
) -> tuple[int, int, int, dict[str, int] | None] | None:
    op = nd.op
    if op in (OpKind.MOE, OpKind.BWD_MOE):
        x_idx = int(nd.attrs.get("n_out_grads", 0)) if op == OpKind.BWD_MOE else 0
        if x_idx + 3 < len(nd.inputs):
            x, w_eg = nd.inputs[x_idx], nd.inputs[x_idx + 2]
            T = numel(x.shape[:-1]) if x.shape else 1
            D = x.shape[-1] if x.shape else 1
            E = w_eg.shape[0] if w_eg.shape else 1
            H_e = w_eg.shape[1] if len(w_eg.shape) >= 2 else D
            top_k = int(nd.attrs.get("top_k", 2))
            fwd_flops = 6 * T * top_k * H_e * D
            flops = 2 * fwd_flops if op == OpKind.BWD_MOE else fwd_flops
            active_e = min(E, max(top_k, int(E * min(1.0, (T * top_k) / max(1, E * 64)))))
            w_bpe = _bpe_for_prec(precision)
            eff_br = int(T * D * 2 + active_e * 3 * H_e * D * w_bpe)
            eff_bw = int(T * D * 2)
            if op == OpKind.BWD_MOE:
                eff_br, eff_bw = eff_br * 2, eff_bw * 2
            return flops, eff_br, eff_bw, None

    if op in (OpKind.CE, OpKind.BWD_CE, OpKind.HIRE_CE, OpKind.BWD_HIRE_CE):
        x_idx = int(nd.attrs.get("n_out_grads", 0)) if op.name.startswith("BWD_") else 0
        if x_idx + 1 < len(nd.inputs):
            x, w_lm = nd.inputs[x_idx], nd.inputs[x_idx + 1]
            T = numel(x.shape[:-1]) if x.shape else 1
            D = x.shape[-1] if x.shape else 1
            V = w_lm.shape[0] if w_lm.shape else 1
            plan = _hire_plan_dims(T, D, V, op, nd.attrs)
            if plan is not None:
                u_fixed = int(plan["u_fixed"])
                n_pilot = int(plan["n_pilot"])
                save_dz = bool(plan["save_dz"])
                if op.name.startswith("BWD_"):
                    # BWD_HIRE_CE runs MXFP8 QMMA.SF.16832 for dX & dW (+ TMA BF16 HMMA logit recompute if !save_dz)
                    tt_max = T if save_dz else int(plan["t_sub"])
                    eff_br = int(T * D * 2 + u_fixed * D * 2 * int(plan["n_sup"]))
                    eff_bw = int(T * D * 2 + V * D * 2)
                    if min(tt_max, u_fixed, D) >= 128:
                        mxfp8_flops = int(4 * T * u_fixed * D)
                        bf16_flops = int((0 if save_dz else 2 * T * u_fixed * D) + 5 * T * u_fixed)
                        pmap = {"mxfp8": mxfp8_flops}
                        if bf16_flops > 0:
                            pmap["bf16"] = bf16_flops
                        return mxfp8_flops + bf16_flops, eff_br, eff_bw, pmap
                    mult = 4 if save_dz else 6
                    bf16_flops = int(mult * T * u_fixed * D + 5 * T * u_fixed)
                    return bf16_flops, eff_br, eff_bw, {"bf16": bf16_flops}
                # HIRE_CE forward: Stage-1 4:8 sparse NVFP4 screen (V) + Stage-2 BF16 exact (u_fixed + pilot)
                sp4_flops = int(2 * T * V * D)
                bf16_flops = int(2 * T * (u_fixed + n_pilot) * D + 5 * T * u_fixed)
                tot_flops = sp4_flops + bf16_flops
                eff_br = int(T * D * 2 + V * D * 2 + u_fixed * D * 2 * int(plan["n_sup"]))
                eff_bw = int(T * D * 0.5625 + V * D * 0.34375 + T * 4)
                return tot_flops, eff_br, eff_bw, {"nvfp4_sparse": sp4_flops, "bf16": bf16_flops}
            flops = (4 * T * V * D + 5 * T * V) if op.name.startswith("BWD_") else (2 * T * V * D + 5 * T * V)
            return flops, bytes_read, bytes_write, None

    if op in (OpKind.CONV1D, OpKind.BWD_CONV1D, OpKind.CAUSAL_CONV1D_SILU, OpKind.BWD_CAUSAL_CONV1D_SILU):
        x_idx = int(nd.attrs.get("n_out_grads", 0)) if op.name.startswith("BWD_") else 0
        if x_idx + 1 < len(nd.inputs):
            x, w = nd.inputs[x_idx], nd.inputs[x_idx + 1]
            T = numel(x.shape[:-1]) if x.shape else 1
            C = x.shape[-1] if x.shape else 1
            K = w.shape[-1] if w.shape else 4
            fwd_flops = 2 * T * C * K
            return (2 * fwd_flops if op.name.startswith("BWD_") else fwd_flops), bytes_read, bytes_write, None

    if op in (OpKind.ENGRAM, OpKind.BWD_ENGRAM):
        x_idx = int(nd.attrs.get("n_out_grads", 0)) if op == OpKind.BWD_ENGRAM else 0
        if x_idx + 3 < len(nd.inputs):
            x, w_k = nd.inputs[x_idx], nd.inputs[x_idx + 3]
            T = numel(x.shape[:-1]) if x.shape else 1
            D = x.shape[-1] if x.shape else 1
            D_eng = w_k.shape[-1] if w_k.shape else 256
            fwd_flops = 4 * T * D * D_eng
            flops = 2 * fwd_flops if op == OpKind.BWD_ENGRAM else fwd_flops
            n_h = int(nd.attrs.get("n_hashes", 4))
            eff_br = int(T * D * 2 + T * n_h * D_eng * 2 + 2 * D * D_eng * 2)
            return flops, eff_br, bytes_write, None
    return None


def _adjust_fused_non_gemm_bytes(nd: Node, bytes_read: int, bytes_write: int) -> tuple[int, int]:
    """Account for elided `_dead_outputs` and compact fused quant-cache writes on norm / act / RoPE ops."""
    attrs = nd.attrs
    dead = set(int(i) for i in attrs.get("_dead_outputs", ()))
    bw = bytes_write
    if dead:
        for i in dead:
            if 0 <= i < len(nd.outputs):
                bw = max(0, bw - nbytes(nd.outputs[i].shape, nd.outputs[i].dtype))

    if "_fused_norm_gemm_q" in attrs:
        _, mode, _, M, K, _ = attrs["_fused_norm_gemm_q"]
        _, qb = _qmode_bpe(int(mode))
        bw += int(M * K * qb)
    if "_fused_fwd_dual_gemm_q" in attrs:
        _, mode, _, M, K = attrs["_fused_fwd_dual_gemm_q"]
        _, qb = _qmode_bpe(int(mode))
        bw += int(M * K * qb * 2)
    elif "_fused_fwd_gemm_q" in attrs:
        _, mode, _, _, M, K, _ = attrs["_fused_fwd_gemm_q"]
        _, qb = _qmode_bpe(int(mode))
        bw += int(M * K * qb)
    if "_fused_bwd_dy_quant" in attrs and nd.outputs:
        _, _, dx_m, dw_m, _, _, _, _ = attrs["_fused_bwd_dy_quant"]
        _, qb1 = _qmode_bpe(int(dx_m))
        _, qb2 = _qmode_bpe(int(dw_m))
        n_el = numel(nd.outputs[0].shape)
        bw += int(n_el * (qb1 + qb2) * 2)
    if "_fused_bwd_res_rmsnorm_dy" in attrs and nd.outputs:
        _, _, dx_m, dw_m, _, _, _ = attrs["_fused_bwd_res_rmsnorm_dy"]
        _, qb1 = _qmode_bpe(int(dx_m))
        _, qb2 = _qmode_bpe(int(dw_m))
        bw += int(numel(nd.outputs[0].shape) * (qb1 + qb2))
    if "_fused_bwd_rope_dy" in attrs and len(nd.outputs) >= 2:
        q_spec, k_spec, _ = attrs["_fused_bwd_rope_dy"]
        _, qb_q1 = _qmode_bpe(int(q_spec[1]))
        _, qb_q2 = _qmode_bpe(int(q_spec[2]))
        _, qb_k1 = _qmode_bpe(int(k_spec[1]))
        _, qb_k2 = _qmode_bpe(int(k_spec[2]))
        bw += int(numel(nd.outputs[0].shape) * (qb_q1 + qb_q2) + numel(nd.outputs[1].shape) * (qb_k1 + qb_k2))
    if "_fused_attn_qk_pack" in attrs:
        _, _, need_q, need_k = attrs["_fused_attn_qk_pack"]
        if not need_q and len(nd.outputs) > 0:
            bw += int(numel(nd.outputs[0].shape) * 0.5625)
        if not need_k and len(nd.outputs) > 1:
            bw += int(numel(nd.outputs[1].shape) * 0.5625)
    return bytes_read, bw


def compute_node_flops_and_bytes(nd: Node, precision: str) -> tuple[int, int, int, dict[str, int]]:
    """Compute exact (flops, bytes_read, bytes_write, precision_flops) for one SSA Node."""
    op = nd.op
    if op in VIEW_OPS or op == OpKind.CONSTANT:
        return 0, 0, 0, {}

    bytes_read = sum(nbytes(v.shape, v.dtype) for v in nd.inputs)
    bytes_write = sum(nbytes(v.shape, v.dtype) for v in nd.outputs)

    res_g = _gemm_cost(nd, precision)
    if res_g is not None:
        fl, br, bw = res_g
        return fl, br, bw, ({precision: fl} if fl > 0 else {})

    res_s = _seq_mixer_cost(nd, bytes_read, bytes_write)
    if res_s is not None:
        fl, br, bw = res_s
        return fl, br, bw, ({precision: fl} if fl > 0 else {})

    res_st = _structured_op_cost(nd, precision, bytes_read, bytes_write)
    if res_st is not None:
        fl, br, bw, pmap = res_st
        return fl, br, bw, (pmap if pmap is not None else ({precision: fl} if fl > 0 else {}))

    bytes_read, bytes_write = _adjust_fused_non_gemm_bytes(nd, bytes_read, bytes_write)

    if op in (OpKind.EMBED, OpKind.BWD_EMBED):
        out_n = numel(nd.outputs[0].shape) if nd.outputs else 0
        return out_n, out_n * 2, out_n * 2, ({precision: out_n} if out_n > 0 else {})
    if op in COLLECTIVE_OPS:
        n_el = numel(nd.inputs[0].shape) if nd.inputs else 0
        return n_el, bytes_read, bytes_write, ({precision: n_el} if n_el > 0 else {})

    n_el = max((numel(v.shape) for v in nd.outputs), default=0) or (numel(nd.inputs[0].shape) if nd.inputs else 0)
    flops_per_el = 4
    if op in (
        OpKind.RMSNORM, OpKind.BWD_RMSNORM, OpKind.LAYERNORM, OpKind.BWD_LAYERNORM,
        OpKind.RES_RMSNORM, OpKind.BWD_RES_RMSNORM,
    ):
        flops_per_el = 8
    elif op in (OpKind.QK_NORM_ROPE, OpKind.BWD_QK_NORM_ROPE, OpKind.RMSNORM_GATED, OpKind.BWD_RMSNORM_GATED):
        flops_per_el = 12
    elif op in (OpKind.ROPE, OpKind.BWD_ROPE, OpKind.FUSED_GATED_ACT, OpKind.BWD_FUSED_GATED_ACT):
        flops_per_el = 6
    elif op in (OpKind.FUSED_ELEMWISE, OpKind.FUSED_ELEMWISE_BWD):
        flops_per_el = max(4, 3 * len(nd.attrs.get("sub_ops", ())))
    elif op == OpKind.GRAD_ACCUM:
        flops_per_el = 1
    fl = int(n_el * flops_per_el)
    return fl, bytes_read, bytes_write, ({precision: fl} if fl > 0 else {})
