"""SM121A precision/SASS classification, compiler fusion annotations, and cubin resource matching."""

from __future__ import annotations

from typing import Any

from modeltape.ir.graph import IRGraph, Node, numel
from modeltape.ir.ops import COLLECTIVE_OPS, OpKind, VIEW_OPS


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _qmode_bpe(mode: int) -> tuple[str, float]:
    """Map ModelTape quant_share integer mode to (precision_name, bytes_per_elem)."""
    if mode in (2, 3):  # MXFP8 dense / sparse
        return ("mxfp8_sparse", 0.640625) if mode == 3 else ("mxfp8", 1.03125)
    if mode in (1, 4):  # NVFP4 sparse / adaptive
        return "nvfp4_sparse", 0.34375
    if mode == 5:
        return "nvfp4_e8", 0.5625
    if mode == 6:
        return "fp8", 1.0
    return "nvfp4", 0.5625


def _hire_plan_dims(T: int, D: int, V: int, op: OpKind, attrs: dict[str, Any]) -> dict[str, int | bool] | None:
    """Mirror `modeltape.ops.loss_ce.hire.hire_plan` without importing CUDA runtime modules."""
    is_hire_op = op in (OpKind.HIRE_CE, OpKind.BWD_HIRE_CE) or bool(attrs.get("hire", False))
    if not is_hire_op:
        return None
    k_mass = int(attrs.get("k_mass", 2048))
    k_rand = int(attrs.get("k_rand", 2048))
    if V <= max(4096, k_mass + k_rand):
        return None
    t_sup = min(T, 4096)
    n_sup = _cdiv(T, t_sup)
    s_max = min(V, t_sup + k_mass)
    u_fixed = min(V, _cdiv(s_max + k_rand, 32) * 32)
    if u_fixed >= V:
        return None
    save_dz = (n_sup == 1) and (T * u_fixed * 2 <= 64 * 1024 * 1024)
    raw_ts = max(128, ((16 * 1024 * 1024) // max(1, u_fixed * 2)) // 128 * 128)
    t_sub = min(t_sup, raw_ts) if t_sup >= 128 else t_sup
    n_pilot = min(512, V)
    return {
        "u_fixed": u_fixed,
        "n_pilot": n_pilot,
        "save_dz": save_dz,
        "t_sub": t_sub,
        "n_sup": n_sup,
    }


def extract_node_fusions(nd: Node) -> list[dict[str, str]]:
    """Extract human-readable compiler fusion annotations from IR node op kind & pass attributes."""
    out: list[dict[str, str]] = []
    attrs = nd.attrs

    if nd.op == OpKind.GEMM_HORIZ:
        n_list = attrs.get("_horiz_n_list") or []
        cnt = len(n_list) or max(1, len(nd.inputs) - 1)
        prec_s, _ = _qmode_bpe(int(attrs.get("_horiz_mode", 0)))
        out.append({
            "tag": f"horiz {cnt}\u00d7",
            "kind": "horiz",
            "detail": f"{cnt} sibling projections fused into 1 persistent {prec_s.upper()} kernel (shared X read)",
        })
    elif nd.op == OpKind.BWD_GEMM_HORIZ:
        cnt = int(attrs.get("_horiz_g", 0)) or len(attrs.get("_horiz_n_list") or ())
        prec_s, _ = _qmode_bpe(int(attrs.get("_horiz_dx_mode", 0)))
        out.append({
            "tag": f"bwd-horiz {cnt}\u00d7",
            "kind": "horiz",
            "detail": f"{cnt} sibling backward GEMMs fused into 1 K-concat dX + 1 V-concat dW ({prec_s.upper()}, shared X^T)",
        })

    if "_fused_norm_gemm_q" in attrs:
        slot_id, mode, _, _, _, need_bf16 = attrs["_fused_norm_gemm_q"]
        pname, _ = _qmode_bpe(int(mode))
        elide_s = "; BF16 write elided" if not need_bf16 else ""
        out.append({
            "tag": f"qcache\u2192{pname.upper()}",
            "kind": "qcache",
            "detail": f"Fused norm + {pname.upper()} quant into qcache slot {slot_id}{elide_s}",
        })

    if "_fused_fwd_dual_gemm_q" in attrs:
        slot_id, mode, _, _, _ = attrs["_fused_fwd_dual_gemm_q"]
        pname, _ = _qmode_bpe(int(mode))
        out.append({
            "tag": f"dual-qcache\u2192{pname.upper()}",
            "kind": "qcache",
            "detail": f"Fused SwiGLU + dual fwd/bwd {pname.upper()} quant into slot {slot_id}; BF16 output elided",
        })
    elif "_fused_fwd_gemm_q" in attrs:
        slot_id, mode, _, _, _, _, need_bf16 = attrs["_fused_fwd_gemm_q"]
        pname, _ = _qmode_bpe(int(mode))
        elide_s = "; BF16 write elided" if not need_bf16 else ""
        out.append({
            "tag": f"qcache\u2192{pname.upper()}",
            "kind": "qcache",
            "detail": f"Fused gated-act + {pname.upper()} quant into slot {slot_id}{elide_s}",
        })

    if "_fused_bwd_dy_quant" in attrs:
        slot_g, slot_u, dx_m, dw_m, _, _, _, _ = attrs["_fused_bwd_dy_quant"]
        p_dx, _ = _qmode_bpe(int(dx_m))
        p_dw, _ = _qmode_bpe(int(dw_m))
        out.append({
            "tag": "bwd-dy-qcache",
            "kind": "qcache",
            "detail": f"Emits pre-quantized dY ({p_dx.upper()}/{p_dw.upper()}) to slots {slot_g}/{slot_u}",
        })
    if "_fused_bwd_res_rmsnorm_dy" in attrs:
        slot_id, _, dx_m, dw_m, _, _, _ = attrs["_fused_bwd_res_rmsnorm_dy"]
        p_dx, _ = _qmode_bpe(int(dx_m))
        p_dw, _ = _qmode_bpe(int(dw_m))
        out.append({
            "tag": "bwd-dy-qcache",
            "kind": "qcache",
            "detail": f"Fused Res+RMSNorm bwd -> single residual BF16 + pre-quantized dY ({p_dx.upper()}/{p_dw.upper()}) slot {slot_id}",
        })
    if "_fused_bwd_rope_dy" in attrs:
        q_spec, k_spec, _ = attrs["_fused_bwd_rope_dy"]
        p_dx, _ = _qmode_bpe(int(q_spec[1]))
        out.append({
            "tag": "bwd-dy-qcache",
            "kind": "qcache",
            "detail": f"Fused RoPE bwd -> pre-quantized dQ/dK ({p_dx.upper()}) slots {q_spec[0]}/{k_spec[0]}; BF16 elided",
        })

    if "_fused_attn_qk_pack" in attrs:
        _, _, need_q, need_k = attrs["_fused_attn_qk_pack"]
        elided = []
        if not need_q:
            elided.append("Q")
        if not need_k:
            elided.append("K")
        elide_s = f"; BF16 {'/'.join(elided)} elided" if elided else ""
        out.append({
            "tag": "qk-pack",
            "kind": "qcache",
            "detail": f"Fused RoPE + tiled Attention Q/K packing{elide_s}",
        })
    if "_fused_attn_o_q" in attrs:
        slot_id, qmode, _, _, _, _ = attrs["_fused_attn_o_q"]
        pname, _ = _qmode_bpe(int(qmode))
        out.append({
            "tag": f"attn-o\u2192{pname.upper()}",
            "kind": "qcache",
            "detail": f"Fused Attention epilogue {pname.upper()} quant for o_proj into qcache slot {slot_id}",
        })

    fwd_xc = attrs.get("_fwd_x_qcache")
    if isinstance(fwd_xc, (tuple, list)) and len(fwd_xc) >= 2:
        action, slot_id = fwd_xc[0], fwd_xc[1]
        out.append({
            "tag": f"x-qcache:{action}",
            "kind": "qcache",
            "detail": f"{'Consumes pre-quantized X' if action == 'get' else 'Caches quantized X'} via qcache slot {slot_id}",
        })

    dw_xc = attrs.get("_dw_x_qcache")
    if isinstance(dw_xc, (tuple, list)) and len(dw_xc) >= 2:
        action, slot_id = dw_xc[0], dw_xc[1]
        out.append({
            "tag": f"dw-qcache:{action}",
            "kind": "qcache",
            "detail": f"{'Reuses' if action == 'get' else 'Caches'} quantized X for dW via slot {slot_id}",
        })

    if "_dy_dual_qcache" in attrs:
        slot_id = attrs["_dy_dual_qcache"]
        out.append({
            "tag": "dy-qcache:get",
            "kind": "qcache",
            "detail": f"Consumes pre-quantized dY from dual qcache slot {slot_id}",
        })
    elif "_dy_dual_qcache_slots" in attrs:
        slots_s = ",".join(str(v) for v in attrs["_dy_dual_qcache_slots"].values())
        out.append({
            "tag": "dy-qcache:get",
            "kind": "qcache",
            "detail": f"Consumes pre-quantized dY from dual qcache slots [{slots_s}]",
        })

    if "_dx_accum_in_idx" in attrs or "_dw_accum_in_idx" in attrs or "_dw_accum_in_map" in attrs:
        which = "dX" if "_dx_accum_in_idx" in attrs else "dW"
        out.append({
            "tag": f"in-place {which}+=",
            "kind": "inplace",
            "detail": f"Fused beta=1 {which} residual accumulation in GEMM epilogue (elides ADD kernel)",
        })

    dead = attrs.get("_dead_outputs")
    if dead:
        out.append({
            "tag": f"elided out[{','.join(str(i) for i in dead)}]",
            "kind": "elided",
            "detail": "Dead BF16 activation write eliminated by downstream fused quant consumer",
        })

    if nd.op in (OpKind.RES_RMSNORM, OpKind.BWD_RES_RMSNORM):
        out.append({"tag": "res+norm", "kind": "fused_op", "detail": "Fused residual add + RMSNorm"})
    elif nd.op in (OpKind.QK_NORM_ROPE, OpKind.BWD_QK_NORM_ROPE):
        out.append({"tag": "qk-norm+rope", "kind": "fused_op", "detail": "Fused Q/K RMSNorm + rotary embedding"})
    elif nd.op in (OpKind.FUSED_GATED_ACT, OpKind.BWD_FUSED_GATED_ACT):
        out.append({"tag": "fused-swiglu", "kind": "fused_op", "detail": "Fused gated activation (SiLU/GeLU * up)"})
    elif nd.op in (OpKind.FUSED_ELEMWISE, OpKind.FUSED_ELEMWISE_BWD):
        n_sub = len(attrs.get("sub_ops", ()))
        if n_sub > 1:
            out.append({"tag": f"elemwise {n_sub}\u00d7", "kind": "fused_op", "detail": f"{n_sub} elementwise ops fused into 1 kernel"})
    elif nd.op in (OpKind.HIRE_CE, OpKind.BWD_HIRE_CE):
        out.append({"tag": "HiRE-CE", "kind": "fused_op", "detail": "Stage-1 4:8 sparse NVFP4 screen + Stage-2 BF16 active-vocab CE"})

    return out


def _resolve_node_precision(nd: Node, graph: IRGraph) -> tuple[str, str]:
    """Return (canonical_precision, sass_class) matching modeltape SM121A launchers."""
    op = nd.op
    raw = str(nd.attrs.get("precision", "auto") or "auto").lower().strip()
    sparse = bool(nd.attrs.get("sparse", False))

    if op in (OpKind.GEMM_HORIZ, OpKind.BWD_GEMM_HORIZ):
        m_key = "_horiz_dx_mode" if op == OpKind.BWD_GEMM_HORIZ else "_horiz_mode"
        if m_key in nd.attrs:
            mode = int(nd.attrs[m_key])
            if mode == 2:
                return "mxfp8", "QMMA.SF.16832"
            if mode == 5:
                return "nvfp4_e8", "OMMA.SF.16864.E8.4X"
            return "nvfp4", "OMMA.SF.16864"
        if raw in ("nvfp4_e8",):
            return "nvfp4_e8", "OMMA.SF.16864.E8.4X"
        if raw == "fp8":
            return "fp8", "QMMA.16832"
        if raw == "mxfp8":
            return "mxfp8", "QMMA.SF.16832"
        if raw in ("bf16", "f16"):
            return "bf16", "HMMA.16816.F32"
        return "nvfp4", "OMMA.SF.16864"

    if op in (OpKind.GEMM, OpKind.BWD_GEMM):
        M = N = K = 0
        if op == OpKind.GEMM and len(nd.inputs) >= 2:
            x, w = nd.inputs[0], nd.inputs[1]
            M = numel(x.shape[:-1]) if x.shape else 1
            K = x.shape[-1] if x.shape else 1
            N = w.shape[0] if w.shape else 1
        elif op == OpKind.BWD_GEMM and "n_out_grads" in nd.attrs:
            n_dy = int(nd.attrs["n_out_grads"])
            if len(nd.inputs) > n_dy + 1:
                x, w = nd.inputs[n_dy], nd.inputs[n_dy + 1]
                M = numel(x.shape[:-1]) if x.shape else 1
                K = x.shape[-1] if x.shape else 1
                N = w.shape[0] if w.shape else 1
        if raw in ("auto", ""):
            if min(M, N, K) < 128:
                return "bf16", "HMMA.16816.F32"
            return ("nvfp4_sparse", "SP.OMMA.SF.168128") if sparse else ("nvfp4", "OMMA.SF.16864")
        if raw in ("nvfp4_adaptive", "nvfp4_adaptive_rr", "nvfp4_adaptive_mixed", "nvfp4_pca"):
            return raw, "SP.OMMA.SF.168128"
        if raw in ("nvfp4_mixed", "nvfp4_pair_glu", "nvfp4_lowrank"):
            return raw, "SP.OMMA.SF.168128"
        if raw in ("nvfp4_sparse", "nvfp4_sp", "sp4") or (raw == "nvfp4" and sparse):
            return "nvfp4_sparse", "SP.OMMA.SF.168128"
        if raw in ("mxfp8_sparse",) or (raw == "mxfp8" and sparse):
            return "mxfp8_sparse", "SP.QMMA.SF.16864"
        if raw in ("nvfp4_e8",):
            return "nvfp4_e8", "OMMA.SF.16864.E8.4X"
        if raw in ("nvfp4", "fp4"):
            return "nvfp4", "OMMA.SF.16864"
        if raw == "fp8":
            return "fp8", "QMMA.16832"
        if raw == "mxfp8":
            return "mxfp8", "QMMA.SF.16832"
        return "bf16", "HMMA.16816.F32"

    if op in (OpKind.ATTN, OpKind.BWD_ATTN):
        if raw in ("nvfp4_sp", "nvfp4_sparse", "sp4", "sp4_nvfp4"):
            return "nvfp4_sparse", "SP.OMMA.SF.168128"
        if raw == "fp8":
            return "fp8", "QMMA.16832"
        if raw == "mxfp8":
            return "mxfp8", "QMMA.SF.16832"
        if raw in ("bf16", "f16", "hmma"):
            return "bf16", "HMMA.16816.F32"
        q_idx = int(nd.attrs.get("n_out_grads", 0)) if op == OpKind.BWD_ATTN else 0
        if q_idx < len(nd.inputs) and len(nd.inputs[q_idx].shape) >= 3:
            sh = nd.inputs[q_idx].shape
            if sh[-1] >= 64 and numel(sh[:-2]) >= 128:
                return "nvfp4", "OMMA.SF.16864"
        return "bf16", "HMMA.16816.F32"

    if op in (OpKind.MOE, OpKind.BWD_MOE):
        return ("nvfp4_sparse", "SP.OMMA.SF.168128") if "sparse" in raw else ("nvfp4", "OMMA.SF.16864")
    if op in (OpKind.GDN, OpKind.BWD_GDN, OpKind.KDA, OpKind.BWD_KDA, OpKind.SSD, OpKind.BWD_SSD):
        if raw in ("nvfp4_e8",):
            return "nvfp4_e8", "OMMA.SF.16864.E8.4X"
        if raw in ("nvfp4", "fp4"):
            return "nvfp4", "OMMA.SF.16864"
        if raw in ("bf16", "f16"):
            return "bf16", "HMMA.16816.F32"
        return "mxfp8", "QMMA.SF.16832"
    if op in (OpKind.SPARSE_INDEX, OpKind.SPARSE_INDEX_KL, OpKind.BWD_SPARSE_INDEX_KL):
        if "sparse" in raw or "sp4" in raw:
            return "nvfp4_sparse", "SP.OMMA.SF.168128"
        if raw == "fp8":
            return "fp8", "QMMA.16832"
        if raw == "mxfp8":
            return "mxfp8", "QMMA.SF.16832"
        return "nvfp4", "OMMA.SF.16864"
    if op in (OpKind.CE, OpKind.BWD_CE, OpKind.HIRE_CE, OpKind.BWD_HIRE_CE):
        x_idx = int(nd.attrs.get("n_out_grads", 0)) if op.name.startswith("BWD_") else 0
        plan = None
        if x_idx + 1 < len(nd.inputs):
            x, w_lm = nd.inputs[x_idx], nd.inputs[x_idx + 1]
            T = numel(x.shape[:-1]) if x.shape else 1
            D = x.shape[-1] if x.shape else 1
            V = w_lm.shape[0] if w_lm.shape else 1
            plan = _hire_plan_dims(T, D, V, op, nd.attrs)
        if plan is not None:
            # HiRE forward runs Stage-1 SP.OMMA.SF.168128 + Stage-2 TMA BF16 HMMA;
            # HiRE backward runs MXFP8 QMMA.SF.16832 for dX & dW (and TMA BF16 HMMA for !save_dz recompute)!
            if op.name.startswith("BWD_"):
                tt_max = T if bool(plan.get("save_dz", False)) else int(plan.get("t_sub", T))
                if min(tt_max, int(plan["u_fixed"]), D) >= 128:
                    return "mxfp8", "QMMA.SF.16832"
                return "bf16", "HMMA.16816.F32"
            return "nvfp4_sparse", "SP.OMMA.SF.168128"
        if raw == "nvfp4":
            return "nvfp4", "OMMA.SF.16864"
        if raw == "mxfp8":
            return "mxfp8", "QMMA.SF.16832"
        if raw == "hybrid":
            return "hybrid", "QMMA/OMMA.SF"
        return "bf16", "HMMA.16816.F32"
    if op in VIEW_OPS:
        return "zero-copy", "ALIAS"
    if op in COLLECTIVE_OPS:
        return "vector", "COMM"
    out_dt = nd.outputs[0].dtype if nd.outputs else "bf16"
    return ("f32", "FFMA.256B") if out_dt == "f32" else ("vector", "LDG/STG.256B")


def _op_category(op: OpKind) -> str:
    if op in (OpKind.GEMM, OpKind.GEMM_HORIZ, OpKind.BWD_GEMM, OpKind.BWD_GEMM_HORIZ):
        return "GEMM"
    if op in (OpKind.ATTN, OpKind.BWD_ATTN, OpKind.SPARSE_INDEX, OpKind.SPARSE_INDEX_KL, OpKind.BWD_SPARSE_INDEX_KL):
        return "Attention"
    if op in (
        OpKind.GDN, OpKind.BWD_GDN, OpKind.KDA, OpKind.BWD_KDA, OpKind.SSD, OpKind.BWD_SSD,
        OpKind.CONV1D, OpKind.BWD_CONV1D, OpKind.CAUSAL_CONV1D_SILU, OpKind.BWD_CAUSAL_CONV1D_SILU,
    ):
        return "Linear Attn"
    if op in (OpKind.MOE, OpKind.BWD_MOE, OpKind.MOE_AUX_LOSS, OpKind.BWD_MOE_AUX_LOSS):
        return "MoE"
    if op in (OpKind.CE, OpKind.BWD_CE, OpKind.HIRE_CE, OpKind.BWD_HIRE_CE):
        return "Loss / CE"
    if op in (
        OpKind.RMSNORM, OpKind.BWD_RMSNORM, OpKind.LAYERNORM, OpKind.BWD_LAYERNORM,
        OpKind.RES_RMSNORM, OpKind.BWD_RES_RMSNORM, OpKind.QK_NORM_ROPE, OpKind.BWD_QK_NORM_ROPE,
        OpKind.ROPE, OpKind.BWD_ROPE, OpKind.RMSNORM_GATED, OpKind.BWD_RMSNORM_GATED,
    ):
        return "Norm / RoPE"
    if op in (
        OpKind.EMBED, OpKind.BWD_EMBED, OpKind.ENGRAM, OpKind.BWD_ENGRAM,
        OpKind.PLE, OpKind.BWD_PLE, OpKind.MHC, OpKind.BWD_MHC,
        OpKind.ATTN_RES, OpKind.BWD_ATTN_RES, OpKind.DCA_MIX, OpKind.BWD_DCA_MIX,
    ):
        return "Memory / Embed"
    if op in COLLECTIVE_OPS:
        return "Collective"
    if op in VIEW_OPS:
        return "View / Alias"
    if op == OpKind.GRAD_ACCUM:
        return "Grad Accum"
    return "Elementwise"


def _default_kernel_resources(op: OpKind, precision: str) -> tuple[str, int, int, int, int]:
    """Canonical SM121A kernel name & fallback resource info (overridden by live cubin ptxas metadata)."""
    if op == OpKind.GEMM_HORIZ:
        if "mxfp8" in precision:
            return "mt_gemm_horiz_mxfp8_d_256_tma", 160, 0, 0, 81920
        return "mt_gemm_horiz_nvfp4_d_256_tma", 168, 0, 0, 99496
    if op == OpKind.BWD_GEMM_HORIZ:
        if "mxfp8" in precision:
            return "mt_gemm_kcat_mxfp8_d_256_tma", 160, 0, 0, 81920
        return "mt_gemm_kcat_nvfp4_d_256_tma", 168, 0, 0, 99496
    if op in (OpKind.GEMM, OpKind.BWD_GEMM):
        if precision == "nvfp4_sparse":
            return "mt_gemm_nvfp4_sp_256_tma", 168, 0, 0, 92160
        if "nvfp4" in precision:
            return "mt_gemm_nvfp4_d_256_tma", 168, 0, 0, 99496
        if precision == "mxfp8_sparse":
            return "mt_gemm_mxfp8_sp_256_tma", 160, 0, 0, 88064
        if "mxfp8" in precision:
            return "mt_gemm_mxfp8_d_256_tma", 160, 0, 0, 81920
        return "mt_gemm_nt_bf16_256_tma", 152, 0, 0, 81920
    if op in (OpKind.ATTN, OpKind.BWD_ATTN):
        return f"mt_attn_{precision}_{'bwd' if op == OpKind.BWD_ATTN else 'fwd'}_d128", 144, 0, 0, 73728
    if op in (OpKind.MOE, OpKind.BWD_MOE):
        return f"mt_moe_{precision}_{'bwd' if op == OpKind.BWD_MOE else 'fwd'}", 168, 0, 0, 82944
    if op in (OpKind.GDN, OpKind.BWD_GDN, OpKind.KDA, OpKind.BWD_KDA, OpKind.SSD, OpKind.BWD_SSD):
        return f"mt_{op.name.lower()}_{precision}", 128, 0, 0, 65536
    if op == OpKind.HIRE_CE:
        return "mt_hire_sp4_screen_colmass", 168, 0, 0, 80384
    if op == OpKind.BWD_HIRE_CE:
        return "mt_hire_stage2_ce_fwdbwd_tile", 128, 0, 0, 49152
    if op in (OpKind.CE, OpKind.BWD_CE):
        return f"mt_{op.name.lower()}_chunked", 96, 0, 0, 32768
    if op in (OpKind.SPARSE_INDEX, OpKind.SPARSE_INDEX_KL, OpKind.BWD_SPARSE_INDEX_KL):
        return f"mt_{op.name.lower()}_{precision}", 112, 0, 0, 49152
    if op in (
        OpKind.RES_RMSNORM, OpKind.BWD_RES_RMSNORM, OpKind.RMSNORM, OpKind.BWD_RMSNORM,
        OpKind.RMSNORM_GATED, OpKind.BWD_RMSNORM_GATED,
    ):
        return f"mt_{op.name.lower()}_256b", 48, 0, 0, 4096
    if op in (OpKind.ROPE, OpKind.BWD_ROPE, OpKind.QK_NORM_ROPE, OpKind.BWD_QK_NORM_ROPE):
        return f"mt_{op.name.lower()}_2pi", 56, 0, 0, 4096
    if op in (OpKind.CAUSAL_CONV1D_SILU, OpKind.BWD_CAUSAL_CONV1D_SILU, OpKind.CONV1D, OpKind.BWD_CONV1D):
        return f"mt_{op.name.lower()}", 64, 0, 0, 16384
    if op in (OpKind.FUSED_ELEMWISE, OpKind.FUSED_ELEMWISE_BWD, OpKind.FUSED_GATED_ACT, OpKind.BWD_FUSED_GATED_ACT):
        return f"mt_{op.name.lower()}_256b", 40, 0, 0, 0
    if op in (OpKind.ENGRAM, OpKind.BWD_ENGRAM):
        return f"mt_{op.name.lower()}", 64, 0, 0, 8192
    if op in VIEW_OPS:
        return "zero_copy_view", 0, 0, 0, 0
    if op in COLLECTIVE_OPS:
        return f"mt_comm_{op.name.lower()}", 32, 0, 0, 0
    return f"mt_{op.name.lower()}", 36, 0, 0, 0


def _build_cubin_kernel_index(cubins: dict[str, Any] | None) -> dict[str, Any]:
    """Flatten live CompiledCubin KernelResourceInfo entries keyed by kernel name & source file."""
    idx: dict[str, Any] = {}
    if not cubins:
        return idx
    for ckey, cubin in cubins.items():
        for k in getattr(cubin, "kernels", ()):
            idx[k.name] = k
            idx[f"{ckey}:{k.name}"] = k
    return idx


def _match_live_kernel(
    nd: Node, precision: str, default_name: str, cubin_index: dict[str, Any]
) -> tuple[str, int, int, int, int] | None:
    if not cubin_index:
        return None
    if default_name in cubin_index:
        k = cubin_index[default_name]
        return k.name, k.regs, k.spill_stores, k.spill_loads, k.smem_bytes

    op = nd.op
    names = [kn for kn in cubin_index if ":" not in kn]

    def _pick(req_all: tuple[str, ...], excl: tuple[str, ...] = ()) -> tuple[str, int, int, int, int] | None:
        cands = [kn for kn in names if all(r in kn for r in req_all) and not any(e in kn for e in excl)]
        if not cands:
            return None
        # Prefer largest smem / primary compute kernel over tiny auxiliary kernels
        best = max(cands, key=lambda kn: (cubin_index[kn].smem_bytes, cubin_index[kn].regs))
        k = cubin_index[best]
        return k.name, k.regs, k.spill_stores, k.spill_loads, k.smem_bytes

    if op == OpKind.GEMM_HORIZ:
        tok = "mxfp8" if "mxfp8" in precision else "nvfp4"
        return _pick(("mt_gemm_horiz", tok)) or _pick(("mt_gemm_horiz",))
    if op == OpKind.BWD_GEMM_HORIZ:
        tok = "mxfp8" if "mxfp8" in precision else "nvfp4"
        return _pick(("mt_gemm_kcat", tok)) or _pick(("mt_gemm_vcat", tok)) or _pick(("mt_gemm_kcat",))
    if op in (OpKind.GEMM, OpKind.BWD_GEMM):
        if "nvfp4" in precision:
            if "sparse" in precision or "sp" in precision:
                return _pick(("mt_gemm_nvfp4", "sp"), ("horiz", "quant")) or _pick(("mt_gemm_nvfp4",), ("horiz", "quant"))
            return _pick(("mt_gemm_nvfp4",), ("horiz", "quant", "_sp_")) or _pick(("mt_gemm_nvfp4",), ("horiz", "quant"))
        if "mxfp8" in precision:
            return _pick(("mt_gemm_mxfp8",), ("horiz", "quant"))
        return _pick(("mt_gemm_", "bf16"), ("horiz",)) or _pick(("mt_gemm_",), ("horiz", "quant"))
    if op == OpKind.ATTN:
        return (
            _pick(("mt_attn", "fwd"), ("unscale", "pack", "quant", "bwd"))
            or _pick(("mt_attn",), ("unscale", "pack", "quant", "bwd"))
        )
    if op == OpKind.BWD_ATTN:
        return _pick(("mt_attn", "bwd"), ("unscale", "pack", "quant")) or _pick(("mt_attn",), ("unscale", "pack", "quant"))
    if op == OpKind.HIRE_CE:
        return _pick(("mt_hire_sp4",)) or _pick(("mt_hire",)) or _pick(("mt_ce",))
    if op == OpKind.BWD_HIRE_CE:
        return _pick(("mt_hire_stage2",)) or _pick(("mt_ce_gemm",)) or _pick(("mt_ce",))
    if op in (OpKind.CE, OpKind.BWD_CE):
        return _pick(("mt_ce_gemm",)) or _pick(("mt_ce",))
    if op in (OpKind.RMSNORM, OpKind.RES_RMSNORM):
        if "_fused_norm_gemm_q" in nd.attrs:
            _, mode, _, _, _, _ = nd.attrs["_fused_norm_gemm_q"]
            ptok = "mxfp8" if int(mode) in (2, 3) else "nvfp4"
            base = "mt_res_rmsnorm" if op == OpKind.RES_RMSNORM else "mt_rmsnorm"
            return _pick((base, "_q_", ptok)) or _pick((base, "_q_")) or _pick((base,))
        base = "mt_res_rmsnorm" if op == OpKind.RES_RMSNORM else "mt_rmsnorm"
        return _pick((base,), ("_q_", "bwd")) or _pick((base,), ("bwd",))
    if op in (OpKind.MOE, OpKind.BWD_MOE):
        return _pick(("mt_moe", "bwd" if op == OpKind.BWD_MOE else "fwd")) or _pick(("mt_moe",))
    if op in (OpKind.GDN, OpKind.BWD_GDN):
        return _pick(("mt_gdn", "bwd" if op == OpKind.BWD_GDN else "fwd")) or _pick(("mt_gdn",))
    return _pick((f"mt_{op.name.lower()}",))
