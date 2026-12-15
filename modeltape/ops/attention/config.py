"""Kernel module paths, mode resolution, and tiling helpers for Flex-Attention & Sparse Indexer."""

from __future__ import annotations

from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import cdiv

# Modular SM121A CUDA compilation units (attention/)
CU_ATTN_META = "attention/meta.cu"
CU_ATTN_PACK_D128 = "attention/pack/pack_nvfp4_d128.cu"
CU_ATTN_PACK_WIDE = "attention/pack/pack_nvfp4_wide.cu"
CU_ATTN_PACK_MXFP8 = "attention/pack/pack_mxfp8.cu"
CU_ATTN_NVFP4_FWD_D128 = "attention/nvfp4/nvfp4_fwd_d128.cu"
CU_ATTN_NVFP4_SP_FWD_D128 = "attention/nvfp4_sp/nvfp4_sp_fwd_d128.cu"
CU_ATTN_NVFP4_FWD_WIDE = "attention/nvfp4/nvfp4_fwd_wide.cu"
CU_ATTN_NVFP4_BWD_DQ_D128 = "attention/nvfp4/nvfp4_bwd_dq_d128.cu"
CU_ATTN_NVFP4_SP_BWD_DQ_D128 = "attention/nvfp4_sp/nvfp4_sp_bwd_dq_d128.cu"
CU_ATTN_NVFP4_BWD_DKV_D128 = "attention/nvfp4/nvfp4_bwd_dkv_d128.cu"
CU_ATTN_NVFP4_SP_BWD_DKV_D128 = "attention/nvfp4_sp/nvfp4_sp_bwd_dkv_d128.cu"
CU_ATTN_NVFP4_BWD_DQ_WIDE = "attention/nvfp4/nvfp4_bwd_dq_wide.cu"
CU_ATTN_NVFP4_BWD_MLA_DK = "attention/nvfp4/nvfp4_bwd_mla_dk.cu"
CU_ATTN_NVFP4_BWD_MLA_DV = "attention/nvfp4/nvfp4_bwd_mla_dv.cu"
CU_ATTN_NVFP4_BWD_D256_DKV = "attention/nvfp4/nvfp4_bwd_d256_dkv.cu"
CU_ATTN_MXFP8_FWD = "attention/mxfp8/mxfp8_fwd.cu"
CU_ATTN_MXFP8_BWD_DQ = "attention/mxfp8/mxfp8_bwd_dq.cu"
CU_ATTN_MXFP8_BWD_DKV = "attention/mxfp8/mxfp8_bwd_dkv.cu"
CU_ATTN_BF16_FWD = "attention/bf16/bf16_fwd.cu"
CU_ATTN_BF16_BWD_DQ = "attention/bf16/bf16_bwd_dq.cu"
CU_ATTN_BF16_BWD_DKV = "attention/bf16/bf16_bwd_dkv.cu"
CU_ATTN_GATHER_NVFP4_FWD = "attention/gather/gather_nvfp4_fwd.cu"
CU_ATTN_GATHER_NVFP4_BWD = "attention/gather/gather_nvfp4_bwd.cu"
CU_ATTN_GATHER_BF16_FWD = "attention/gather/gather_bf16_fwd.cu"
CU_ATTN_GATHER_BF16_BWD = "attention/gather/gather_bf16_bwd.cu"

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
        return "nvfp4" if (D_k >= 64 and D_v >= 64 and T >= 128) else "bf16"
    if raw in ("bf16", "bfloat16", "fp16", "hmma"):
        return "bf16"
    if raw in ("mxfp8", "fp8", "qmma"):
        return "mxfp8" if (not has_indices and D_k <= 128 and D_v <= 128) else "bf16"
    if raw in ("nvfp4_qat", "qat"):
        return "nvfp4_qat"
    if raw in ("nvfp4_sp", "sp4_nvfp4", "nvfp4_sparse", "sp4"):
        return "nvfp4_sp" if (not has_indices and D_k <= 128 and D_v <= 128) else "nvfp4"
    if raw in ("nvfp4", "nvfp4_fast", "nvfp4_dense", "fp4", "omma"):
        return "nvfp4"
    return "nvfp4" if (D_k >= 64 and D_v >= 64 and T >= 128) else "bf16"


def nvfp4_bucket(D_k: int, D_v: int) -> str:
    if D_k <= 128 and D_v <= 128:
        return "d128"
    if D_k <= 192 and D_v <= 128:
        return "mla192"
    if D_k <= 256 and D_v <= 256:
        return "d256"
    raise ValueError(f"Unsupported attention head dims ({D_k}, {D_v}); max supported is (256, 256)")


def nvfp4_dense_bucket(D_k: int, D_v: int, mode: str) -> str:
    if mode != "nvfp4_sp" and D_k <= 64 and D_v <= 64:
        return "d64"
    return nvfp4_bucket(D_k, D_v)


def bf16_bucket(D_k: int, D_v: int) -> tuple[int, int, int, int, int]:
    """Return (DK_PAD, DV_PAD, BK_FWD, STG_DQ, BK_DKV_tag)."""
    if D_k <= 64 and D_v <= 64:
        return (64, 64, 64, 2, 0)
    if D_k <= 128 and D_v <= 128:
        return (128, 128, 64, 2, 1)
    if D_k <= 192 and D_v <= 128:
        return (192, 128, 32, 2, 2)
    if D_k <= 256 and D_v <= 256:
        return (256, 256, 32, 1, 3)
    raise ValueError(f"Unsupported BF16 attention head dims ({D_k}, {D_v}); max supported is (256, 256)")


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
