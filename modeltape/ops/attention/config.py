"""Kernel module paths, mode resolution, and tiling helpers for Flex-Attention & Sparse Indexer."""

from __future__ import annotations

from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import cdiv

# Modular SM121A CUDA compilation units (attention/)
CU_ATTN_META = "attention/meta.cu"
CU_ATTN_PACK_D128 = "attention/pack/pack_nvfp4_d128.cu"
CU_ATTN_PACK_MLA192 = "attention/pack/pack_nvfp4_mla192.cu"
CU_ATTN_PACK_D256 = "attention/pack/pack_nvfp4_d256.cu"
CU_ATTN_PACK_D512 = "attention/pack/pack_nvfp4_d512.cu"
CU_ATTN_PACK_MXFP8 = "attention/pack/pack_mxfp8.cu"
CU_ATTN_NVFP4_FWD_D128 = "attention/nvfp4/d128/fwd.cu"
CU_ATTN_NVFP4_FWD_D128_OQUANT = "attention/nvfp4/d128/fwd_oquant.cu"
CU_ATTN_NVFP4_FWD_D128_ASYM = "attention/nvfp4/d128/fwd_asym.cu"
CU_ATTN_NVFP4_BWD_DQ_D128 = "attention/nvfp4/d128/bwd_dq.cu"
CU_ATTN_NVFP4_BWD_DKV_D128 = "attention/nvfp4/d128/bwd_dkv.cu"
CU_ATTN_NVFP4_FWD_MLA192 = "attention/nvfp4/mla192/fwd.cu"
CU_ATTN_NVFP4_BWD_DQ_MLA192 = "attention/nvfp4/mla192/bwd_dq.cu"
CU_ATTN_NVFP4_BWD_DKV_MLA192 = "attention/nvfp4/mla192/bwd_dkv.cu"
CU_ATTN_NVFP4_FWD_D256 = "attention/nvfp4/d256/fwd.cu"
CU_ATTN_NVFP4_BWD_DQ_D256 = "attention/nvfp4/d256/bwd_dq.cu"
CU_ATTN_NVFP4_BWD_DKV_D256 = "attention/nvfp4/d256/bwd_dkv.cu"
CU_ATTN_NVFP4_FWD_D512 = "attention/nvfp4/d512/fwd.cu"
CU_ATTN_NVFP4_FWD_D512_QAT = "attention/nvfp4/d512/fwd_qat.cu"
CU_ATTN_NVFP4_FWD_D512_OQUANT = "attention/nvfp4/d512/fwd_oquant.cu"
CU_ATTN_NVFP4_BWD_DQ_D512 = "attention/nvfp4/d512/bwd_dq.cu"
CU_ATTN_NVFP4_BWD_DK_D512 = "attention/nvfp4/d512/bwd_dk.cu"
CU_ATTN_NVFP4_BWD_DV_D512 = "attention/nvfp4/d512/bwd_dv.cu"
CU_ATTN_NVFP4_SP_FWD_D128 = "attention/nvfp4_sp/nvfp4_sp_fwd_d128.cu"
CU_ATTN_NVFP4_SP_BWD_DQ_D128 = "attention/nvfp4_sp/nvfp4_sp_bwd_dq_d128.cu"
CU_ATTN_NVFP4_SP_BWD_DKV_D128 = "attention/nvfp4_sp/nvfp4_sp_bwd_dkv_d128.cu"
CU_ATTN_MXFP8_FWD = "attention/mxfp8/mxfp8_fwd.cu"
CU_ATTN_MXFP8_BWD_DQ = "attention/mxfp8/mxfp8_bwd_dq.cu"
CU_ATTN_MXFP8_BWD_DKV = "attention/mxfp8/mxfp8_bwd_dkv.cu"
CU_ATTN_BF16_FWD = "attention/bf16/bf16_fwd.cu"
CU_ATTN_BF16_BWD_DQ = "attention/bf16/bf16_bwd_dq.cu"
CU_ATTN_BF16_BWD_DKV = "attention/bf16/bf16_bwd_dkv.cu"
CU_ATTN_BF16_UNALIGNED = "attention/bf16/bf16_unaligned.cu"
CU_ATTN_GATHER_BF16_WARP = "attention/gather/bf16/warp_low_gqa.cu"
CU_ATTN_GATHER_BF16_FWD = "attention/gather/bf16/fwd.cu"
CU_ATTN_GATHER_BF16_FWD_WIDE = "attention/gather/bf16/fwd_wide.cu"
CU_ATTN_GATHER_BF16_BWD = "attention/gather/bf16/bwd.cu"
CU_ATTN_GATHER_BF16_BWD_WIDE = "attention/gather/bf16/bwd_wide.cu"
CU_ATTN_GATHER_MXFP8_QUANT = "attention/gather/mxfp8/quant.cu"
CU_ATTN_GATHER_MXFP8_FWD = "attention/gather/mxfp8/fwd.cu"
CU_ATTN_GATHER_MXFP8_FWD_WIDE = "attention/gather/mxfp8/fwd_wide.cu"
CU_ATTN_GATHER_MXFP8_BWD_V2 = "attention/gather/mxfp8/bwd_v2.cu"
CU_ATTN_GATHER_MXFP8_BWD_WIDE = "attention/gather/mxfp8/bwd_wide.cu"
CU_ATTN_GATHER_NVFP4_QUANT = "attention/gather/nvfp4/quant.cu"
CU_ATTN_GATHER_NVFP4_FWD_NARROW = "attention/gather/nvfp4/fwd_narrow.cu"
CU_ATTN_GATHER_NVFP4_FWD_D256 = "attention/gather/nvfp4/fwd_d256.cu"
CU_ATTN_GATHER_NVFP4_FWD_WIDE = "attention/gather/nvfp4/fwd_wide.cu"
CU_ATTN_GATHER_NVFP4_BWD_NARROW = "attention/gather/nvfp4/bwd_narrow.cu"
CU_ATTN_GATHER_NVFP4_BWD_D256 = "attention/gather/nvfp4/bwd_d256.cu"
CU_ATTN_GATHER_NVFP4_BWD_WIDE = "attention/gather/nvfp4/bwd_wide.cu"

# Modular SM121A CUDA compilation units (indexer/)
CU_IDX_META_QUANT = "indexer/meta_quant.cu"
CU_IDX_SCORE_NVFP4 = "indexer/score/score_nvfp4.cu"
CU_IDX_SCORE_SP4 = "indexer/score/score_sp4.cu"
CU_IDX_SCORE_MXFP8 = "indexer/score/score_mxfp8.cu"
CU_IDX_HIRE_RERANK = "indexer/score/hire_rerank.cu"
CU_IDX_RADIX_TOPK = "indexer/score/radix_topk.cu"
CU_IDX_KPOOL = "indexer/distill/kpool.cu"
CU_IDX_KL_SPARSE = "indexer/distill/kl_sparse.cu"
CU_IDX_KL_DENSE = "indexer/distill/kl_dense.cu"

OP_SPARSE_INDEX_KL = getattr(OpKind, "SPARSE_INDEX_KL", None)
OP_BWD_SPARSE_INDEX_KL = getattr(OpKind, "BWD_SPARSE_INDEX_KL", None)
SM121A_NUM_SMS = 48


def meta_kw(node: Node, vals):
    kw_names = node.attrs.get("_kw_tensors", ())
    n_kw = len(kw_names)
    if n_kw == 0:
        return list(vals), {}
    return list(vals[: len(vals) - n_kw]), dict(zip(kw_names, vals[len(vals) - n_kw :]))


def resolve_attn_mode(node: Node, T: int, D_k: int, D_v: int, has_indices: bool) -> str:
    """Resolve Tensor Core attention engine mode (never falls back to scalar)."""
    raw = str(node.attrs.get("precision", "auto") or "auto").lower().strip()
    if raw in ("auto", ""):
        return "nvfp4" if (64 <= D_k <= 576 and 64 <= D_v <= 512 and T >= 128) else "bf16"
    if raw in ("bf16", "bfloat16", "fp16", "hmma"):
        return "bf16"
    if raw in ("mxfp8", "fp8", "qmma"):
        return "mxfp8" if (D_k <= 576 and D_v <= 512) else "bf16"
    if raw in ("nvfp4_qat", "qat"):
        return "nvfp4_qat"
    if raw in ("nvfp4_sp", "sp4_nvfp4", "nvfp4_sparse", "sp4"):
        return "nvfp4_sp" if (not has_indices and D_k <= 128 and D_v <= 128) else "nvfp4"
    if raw in ("nvfp4", "nvfp4_fast", "nvfp4_dense", "fp4", "omma"):
        return "nvfp4"
    return "nvfp4" if (64 <= D_k <= 576 and 64 <= D_v <= 512 and T >= 128) else "bf16"


def gather_mla_bucket(D_k: int, D_v: int) -> tuple[int, int]:
    """Return decoupled (DK_PAD, DV_PAD) for Gather-Sparse BF16/MXFP8 (<= 576, 512)."""
    if D_k <= 64 and D_v <= 64:
        return (64, 64)
    if D_k <= 128 and D_v <= 64:
        return (128, 64)
    if D_k <= 128 and D_v <= 128:
        return (128, 128)
    if D_k <= 192 and D_v <= 128:
        return (192, 128)
    if D_k <= 256 and D_v <= 128:
        return (256, 128)
    if D_k <= 256 and D_v <= 256:
        return (256, 256)
    if D_k <= 320 and D_v <= 256:
        return (320, 256)
    if D_k <= 512 and D_v <= 512:
        return (512, 512)
    if D_k <= 576 and D_v <= 512:
        return (576, 512)
    raise ValueError(f"Unsupported Gather-Sparse head dims ({D_k}, {D_v}); max supported is (576, 512)")


def gather_nvfp4_bucket(D_k: int, D_v: int) -> tuple[int, int]:
    """Return decoupled (DK_PAD, DV_PAD) for Gather-Sparse NVFP4 (10 buckets up to (576, 512))."""
    if D_k <= 64 and D_v <= 64:
        return (64, 64)
    if D_k <= 128 and D_v <= 64:
        return (128, 64)
    if D_k <= 128 and D_v <= 128:
        return (128, 128)
    if D_k <= 192 and D_v <= 128:
        return (192, 128)
    if D_k <= 256 and D_v <= 128:
        return (256, 128)
    if D_k <= 256 and D_v <= 256:
        return (256, 256)
    if D_k <= 320 and D_v <= 256:
        return (320, 256)
    if D_k <= 512 and D_v <= 256:
        return (512, 256)
    if D_k <= 512 and D_v <= 512:
        return (512, 512)
    if D_k <= 576 and D_v <= 512:
        return (576, 512)
    raise ValueError(f"Unsupported Gather-Sparse NVFP4 head dims ({D_k}, {D_v}); max supported is (576, 512)")


def gather_nvfp4_bwd_buckets(T: int, D_k: int, D_v: int, K_sp: int) -> int:
    """Return L2-windowed token bucket count for Gather NVFP4 backward (GB10 24 MB L2)."""
    dkv_hk_bytes = T * 2 * (D_k + D_v)
    if dkv_hk_bytes <= 20 * 1024 * 1024 or K_sp < 256:
        return 1
    return min(16, max(2, cdiv(dkv_hk_bytes, 8 * 1024 * 1024)))


def nvfp4_bucket(D_k: int, D_v: int) -> str:
    if D_k <= 128 and D_v <= 128:
        return "d128"
    if D_k <= 192 and D_v <= 128:
        return "mla192"
    if D_k <= 256 and D_v <= 256:
        return "d256"
    if D_k <= 576 and D_v <= 512:
        return "d512"
    raise ValueError(f"Unsupported attention head dims ({D_k}, {D_v}); max supported is (576, 512)")


def nvfp4_dense_bucket(D_k: int, D_v: int, mode: str) -> str:
    if D_k <= 64 and D_v <= 64:
        return "d64"
    if D_k <= 96 and D_v <= 96:
        return "d96"
    return nvfp4_bucket(D_k, D_v)


def nvfp4_narrow_dims(D_k: int, D_v: int, mode: str) -> tuple[int, int, str]:
    """Return decoupled (DK_PAD, DV_PAD, kernel_tag) for narrow NVFP4 dense/QAT (D_k, D_v <= 128)."""
    if mode == "nvfp4_sp":
        bkt = nvfp4_dense_bucket(D_k, D_v, mode)
        d_pad = 64 if bkt == "d64" else (96 if bkt == "d96" else 128)
        return (d_pad, d_pad, bkt)
    dk_pad = 64 if D_k <= 64 else (96 if D_k <= 96 else 128)
    dv_pad = 64 if D_v <= 64 else (96 if D_v <= 96 else 128)
    if dv_pad > dk_pad:
        dk_pad = dv_pad
    tag = f"d{dk_pad}" if dk_pad == dv_pad else f"d{dk_pad}_v{dv_pad}"
    return (dk_pad, dv_pad, tag)


def nvfp4_d256_dv_pad(D_v: int) -> int:
    """Return decoupled DV_PAD (128 or 256) for mid-wide NVFP4 D_k <= 256 attention."""
    return 128 if D_v <= 128 else 256


def nvfp4_wide_dims(D_k: int, D_v: int) -> tuple[int, int, str]:
    """Return decoupled (DK_PAD, DV_PAD, kernel_tag) for wide/absorbed MLA NVFP4 (D_k <= 576, D_v <= 512)."""
    dv_pad = 128 if D_v <= 128 else (256 if D_v <= 256 else 512)
    if dv_pad == 512:
        dk_pad = 512 if D_k <= 512 else 576
    else:
        dk_pad = min(576, max(320, cdiv(D_k, 64) * 64))
    tag = "d512" if (dk_pad == 512 and dv_pad == 512) else f"d{dk_pad}_v{dv_pad}"
    return (dk_pad, dv_pad, tag)


def _decoupled_mla_bucket(D_k: int, D_v: int, label: str) -> tuple[int, int]:
    if D_k <= 64 and D_v <= 64:
        return (64, 64)
    if D_k <= 96 and D_v <= 64:
        return (96, 64)
    if D_k <= 96 and D_v <= 96:
        return (96, 96)
    if D_k <= 128 and D_v <= 64:
        return (128, 64)
    if D_k <= 128 and D_v <= 128:
        return (128, 128)
    if D_k <= 192 and D_v <= 128:
        return (192, 128)
    if D_k <= 256 and D_v <= 128:
        return (256, 128)
    if D_k <= 256 and D_v <= 256:
        return (256, 256)
    if D_k <= 320 and D_v <= 256:
        return (320, 256)
    if D_k <= 512 and D_v <= 256:
        return (512, 256)
    if D_k <= 512 and D_v <= 512:
        return (512, 512)
    if D_k <= 576 and D_v <= 256:
        return (576, 256)
    if D_k <= 576 and D_v <= 512:
        return (576, 512)
    raise ValueError(f"Unsupported {label} attention head dims ({D_k}, {D_v}); max supported is (576, 512)")


def bf16_bucket(D_k: int, D_v: int) -> tuple[int, int]:
    """Return decoupled (DK_PAD, DV_PAD) for SM121A 3D-TMA BF16 attention (DK_PAD<=576, DV_PAD<=512)."""
    return _decoupled_mla_bucket(D_k, D_v, "BF16")


def mxfp8_bucket(D_k: int, D_v: int) -> tuple[int, int]:
    """Return decoupled (DK_PAD, DV_PAD) for SM121A 3D-TMA MXFP8 attention (13 buckets, <=576/512)."""
    return _decoupled_mla_bucket(D_k, D_v, "MXFP8")


def resolve_idx_act(node: Node) -> int:
    act = node.attrs.get("act", node.attrs.get("activation", None))
    if act is not None:
        s = str(act).lower().strip()
        if s in ("relu", "0"):
            return 0
        if s in ("linear", "none", "id", "identity", "1"):
            return 1
        if s in ("abs", "2"):
            return 2
        if s in ("silu", "swish", "3"):
            return 3
    return 0 if bool(node.attrs.get("relu", True)) else 1


def idx_wpt_tpc(engine: str, d_pad: int, h_pad: int) -> tuple[int, int]:
    max_hw = (32 if d_pad <= 128 else 16) if engine == "mxfp8" else (64 if d_pad <= 128 else 32)
    wpt = max(1, cdiv(h_pad, max_hw))
    if wpt == 3:
        wpt = 4
    elif wpt > 4:
        wpt = 8
    return wpt, 8 // wpt


def idx_chunk_sizes(T: int, M_key: int) -> tuple[int, int]:
    """L2-resident SM-wave-aligned (B_q_chunk, B_k_chunk) keeping score tile <= 12 MiB."""
    bk = min(M_key, 16384)
    if bk < M_key:
        bk = max(128, (bk // 128) * 128)
    raw_bq = (6 * 1024 * 1024) // max(1, bk)
    bq = min(T, max(48, (raw_bq // 48) * 48))
    bq = max(1, min(T, bq))
    return bq, bk


def parse_kl_inputs(node: Node, vals):
    """Parse sparse_index_kl positional & kw inputs for both sparse (idx!=None) and dense warmup."""
    pos, kws = meta_kw(node, vals)
    has_indices = bool(node.attrs.get("has_indices", len(pos) >= 5 or ("indices" in kws)))
    if has_indices:
        if len(pos) >= 5:
            q_i, k_i, w_i, idx, p_t = pos[0], pos[1], pos[2], pos[3], pos[4]
        elif len(pos) == 4:
            q_i, k_i, w_i, idx, p_t = pos[0], pos[1], None, pos[2], pos[3]
        else:
            raise ValueError(f"sparse_index_kl (sparse) expected 4-5 positional inputs, got {len(pos)}")
    else:
        idx = None
        if len(pos) >= 4:
            q_i, k_i, w_i, p_t = pos[0], pos[1], pos[2], pos[3]
        elif len(pos) == 3:
            q_i, k_i, w_i, p_t = pos[0], pos[1], None, pos[2]
        else:
            raise ValueError(f"sparse_index_kl (dense warmup) expected 3-4 positional inputs, got {len(pos)}")
    return has_indices, q_i, k_i, w_i, idx, p_t, kws


def resolve_idx_mode(node: Node, D_idx: int) -> tuple[str, int, int, int]:
    """Return (engine, D_pad, pool_size, use_hire_c2f) for SPARSE_INDEX."""
    raw = str(node.attrs.get("precision", "auto") or "auto").lower().strip()
    pool_size = int(node.attrs.get("pool_size", node.attrs.get("kpool", 1)) or 1)
    if raw in ("hire", "hire_c2f", "c2f"):
        return ("hire_c2f", 128 if D_idx <= 128 else 256, max(pool_size, 16), 1)
    if raw in ("mxfp8", "fp8"):
        d_pad = 64 if D_idx <= 64 else (128 if D_idx <= 128 else 256)
        return ("mxfp8", d_pad, pool_size, 0)
    if raw in ("sp4", "sp4_nvfp4", "nvfp4_sp") or (raw in ("auto", "") and D_idx >= 128):
        d_pad = 128 if D_idx <= 128 else 256
        return ("sp4_nvfp4", d_pad, pool_size, 0)
    d_pad = 64 if D_idx <= 64 else (128 if D_idx <= 128 else 256)
    return ("nvfp4", d_pad, pool_size, 0)


def idx_score_cu(engine: str) -> str:
    if engine == "sp4_nvfp4":
        return CU_IDX_SCORE_SP4
    if engine == "nvfp4":
        return CU_IDX_SCORE_NVFP4
    return CU_IDX_SCORE_MXFP8
