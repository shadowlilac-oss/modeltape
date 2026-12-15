"""Configuration, kernel module paths, shape/precision parsing, and 2-level scan policy for linear attention."""

from __future__ import annotations

import math
from typing import Any

from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import cdiv

SM121A_NUM_SMS = 48
CHUNK_SIZE = 64

IO_G_BF16 = 1 << 0
IO_B_BF16 = 1 << 1
IO_DG_BF16 = 1 << 2
IO_DB_BF16 = 1 << 3

# Split single-responsibility CUDA module paths under csrc/linear_attn/
CU_CONV_FWD = "linear_attn/conv_norm/causal_conv1d_fwd.cu"
CU_CONV_BWD = "linear_attn/conv_norm/causal_conv1d_bwd.cu"
CU_RMSNORM = "linear_attn/conv_norm/rmsnorm_gated.cu"
CU_WY_PREP = "linear_attn/fwd/wy_prep.cu"
CU_FWD_SCAN = "linear_attn/fwd/fwd_scan.cu"
CU_FWD_OUT = "linear_attn/fwd/fwd_output.cu"
CU_BWD_PREP = "linear_attn/bwd/bwd_prep.cu"
CU_BWD_SCAN = "linear_attn/bwd/bwd_scan.cu"
CU_BWD_GRADS = "linear_attn/bwd/bwd_grads.cu"
CU_BWD_GVA = "linear_attn/bwd/bwd_gva.cu"
CU_SEG_SCAN = "linear_attn/fwd/seg_scan.cu"

LA_MODES: dict[OpKind, tuple[str, int]] = {
    OpKind.GDN: ("gdn", 0),
    OpKind.BWD_GDN: ("gdn", 0),
    OpKind.KDA: ("kda", 1),
    OpKind.BWD_KDA: ("kda", 1),
    OpKind.SSD: ("ssd", 2),
    OpKind.BWD_SSD: ("ssd", 2),
}


def meta_kw(node: Node, vals: Any) -> tuple[list[Any], dict[str, Any]]:
    kw_names = node.attrs.get("_kw_tensors", ())
    n_kw = len(kw_names)
    if n_kw == 0:
        return list(vals), {}
    return list(vals[: len(vals) - n_kw]), dict(zip(kw_names, vals[len(vals) - n_kw :]))


def parse_la_shapes(q_shape: tuple[int, ...], v_shape: tuple[int, ...]) -> tuple[int, int, int, int, int, int]:
    if len(q_shape) == 3:
        B = 1
        T, H_k, D_k = q_shape
        _, H_v, D_v = v_shape
    elif len(q_shape) == 4:
        B, T, H_k, D_k = q_shape
        _, _, H_v, D_v = v_shape
    else:
        raise ValueError(f"Expected 3D [T,H,D] or 4D [B,T,H,D] linear-attn input, got q={q_shape}")
    return int(B), int(T), int(H_k), int(H_v), int(D_k), int(D_v)


def select_dk_bucket(D_k: int, mode_l: str) -> int:
    if D_k <= 64:
        return 64
    if D_k <= 128:
        return 128
    if D_k <= 256 and mode_l != "kda":
        return 256
    raise ValueError(f"Unsupported D_k={D_k} for linear-attention mode={mode_l!r}")


def parse_precision(node: Node) -> tuple[int, bool, int]:
    prec_l = str(node.attrs.get("precision", "mxfp8")).lower()
    if prec_l in ("bf16", "fp16"):
        prec = 0
    elif prec_l in ("mxfp8", "fp8"):
        prec = 1
    elif prec_l in ("nvfp4", "fp4"):
        prec = 2
    else:
        raise ValueError(f"Unsupported precision={prec_l!r}; expected 'bf16', 'mxfp8', or 'nvfp4'")
    compact_io = prec >= 1
    ckpt_fmt = node.attrs.get("state_ckpt_fmt")
    if ckpt_fmt is None:
        ckpt_mxfp8 = 1 if compact_io else 0
    else:
        ckpt_mxfp8 = 1 if str(ckpt_fmt).lower() in ("mxfp8", "fp8") else 0
    return prec, compact_io, ckpt_mxfp8


def la_config(node: Node, pos: list[Any], kws: dict[str, Any]) -> dict[str, Any]:
    mode_l, mode_id = LA_MODES[node.op]
    q, _, v = pos[0], pos[1], pos[2]
    beta = pos[4] if len(pos) > 4 else kws.get("beta")
    cu = kws.get("cu_seqlens")
    A_log = kws.get("A_log")
    dt_bias = kws.get("dt_bias")
    init_state = kws.get("initial_state")

    B, T, H_k, H_v, D_k, D_v = parse_la_shapes(q.shape, v.shape)
    T_total = B * T
    dk_max = select_dk_bucket(D_k, mode_l)
    prec, compact_io, ckpt_mxfp8 = parse_precision(node)

    use_l2 = 1 if bool(
        node.attrs.get("l2norm", node.attrs.get("use_l2norm", node.attrs.get("use_qk_l2norm_in_kernel", mode_id != 2)))
    ) else 0
    use_gate_in_kernel = 1 if bool(
        node.attrs.get("use_gate_in_kernel", (A_log is not None or dt_bias is not None))
    ) else 0
    use_beta_sigmoid = 1 if bool(
        node.attrs.get("use_beta_sigmoid", node.attrs.get("use_beta_sigmoid_in_kernel", False))
    ) else 0
    allow_neg_eigval = bool(node.attrs.get("allow_neg_eigval", False))
    beta_scale = 2.0 if allow_neg_eigval else 1.0
    scale = float(node.attrs.get("scale", 1.0 / math.sqrt(D_k)))
    parallel_scan = str(node.attrs.get("parallel_scan", "auto")).lower()

    has_cu = cu is not None
    n_docs = (int(cu.shape[0]) - 1) if has_cu else B
    max_chunks = (cdiv(T_total, CHUNK_SIZE) + n_docs) if has_cu else (B * cdiv(T, CHUNK_SIZE))

    bv = 64 if (dk_max <= 128 and D_v % 64 == 0 and n_docs * H_v * (D_v // 64) >= 96) else 32
    v_tiles = cdiv(D_v, bv)

    # 2-Level parallel segment prefix scan policy (GDN & SSD when serial scan underfills 48 SMs!)
    base_ctas = n_docs * H_v * v_tiles
    use_par_scan = False
    p_target = 1
    min_ch_per_seg = 8
    max_segs = 0
    if parallel_scan != "off" and mode_id != 1:
        est_nc = cdiv(T, CHUNK_SIZE) if not has_cu else cdiv(T_total, CHUNK_SIZE)
        if parallel_scan == "auto":
            thr = 32 if mode_id == 2 else 64
            if base_ctas <= 48 and est_nc >= thr * (n_docs if has_cu else 1):
                use_par_scan = True
                p_target = min(8, max(3, 144 // max(1, base_ctas)))
                min_ch_per_seg = 8
        elif parallel_scan == "on":
            if est_nc >= 4:
                use_par_scan = True
                p_target = min(8, max(2, 144 // max(1, base_ctas)))
                min_ch_per_seg = 2
        else:
            raise ValueError(f"Unsupported parallel_scan={parallel_scan!r}; expected 'auto', 'on', or 'off'")

    if use_par_scan:
        if not has_cu:
            nc_per_doc = cdiv(T, CHUNK_SIZE)
            p_d = min(p_target, max(1, nc_per_doc // min_ch_per_seg))
            if p_d <= 1:
                use_par_scan = False
            else:
                max_segs = n_docs * p_d
        else:
            max_segs = n_docs * p_target
            if max_segs <= n_docs:
                use_par_scan = False

    return {
        "mode_l": mode_l,
        "mode_id": mode_id,
        "B": B,
        "T": T,
        "T_total": T_total,
        "H_k": H_k,
        "H_v": H_v,
        "D_k": D_k,
        "D_v": D_v,
        "dk_max": dk_max,
        "prec": prec,
        "compact_io": compact_io,
        "ckpt_mxfp8": ckpt_mxfp8,
        "use_l2": use_l2,
        "use_gate_in_kernel": use_gate_in_kernel,
        "use_beta_sigmoid": use_beta_sigmoid,
        "beta_scale": beta_scale,
        "scale": scale,
        "parallel_scan": parallel_scan,
        "has_cu": has_cu,
        "n_docs": n_docs,
        "max_chunks": max_chunks,
        "bv": bv,
        "v_tiles": v_tiles,
        "use_par_scan": use_par_scan,
        "p_target": p_target,
        "min_ch_per_seg": min_ch_per_seg,
        "max_segs": max_segs,
        "has_beta": beta is not None,
        "has_A_log": A_log is not None,
        "has_dt_bias": dt_bias is not None,
        "has_init_state": init_state is not None,
    }


def rmsnorm_lanes_per_row(D: int) -> int:
    if (D & 15) == 0 and D <= 512:
        n_blk = D >> 4
        lpr = 1
        while lpr < n_blk:
            lpr <<= 1
        return lpr
    return 32
