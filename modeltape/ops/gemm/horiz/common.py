"""Shared kernel tables, SMEM calculators, and chunk-dimension helpers for horizontal GEMMs."""

from __future__ import annotations

from modeltape.ir.graph import Node

_HORIZ_SRC = "gemm/fused/gemm_horiz.cu"
_HORIZ_GATED_SRC = "gemm/fused/gemm_horiz_gated.cu"
_BWD_HORIZ_DX_SRC = "gemm/fused/gemm_bwd_horiz_dx.cu"
_BWD_HORIZ_DW_SRC = "gemm/fused/gemm_bwd_horiz_dw.cu"
_RUIZ_SRC = "gemm/quant/ruiz_equil.cu"

_HG_ACT_MAP = {"swiglu": 0, "silu": 0, "geglu": 1, "gelu": 1, "gelu_tanh": 1, "relu2": 2}
_HG_FN_MAP = {
    (0, 0): "mt_gemm_horiz_gated_nvfp4_nvfp4",
    (2, 2): "mt_gemm_horiz_gated_mxfp8_mxfp8",
    (0, 2): "mt_gemm_horiz_gated_nvfp4_mxfp8",
    (2, 0): "mt_gemm_horiz_gated_mxfp8_nvfp4",
    (5, 5): "mt_gemm_horiz_gated_nvfp4e8_nvfp4e8",
    (5, 2): "mt_gemm_horiz_gated_nvfp4e8_mxfp8",
    (2, 5): "mt_gemm_horiz_gated_mxfp8_nvfp4e8",
}

_HORIZ_FWD_FN_MAP = {
    (0, 256, True):  "mt_gemm_horiz_nvfp4_d_256_tma",
    (0, 256, False): "mt_gemm_horiz_nvfp4_d_256_stg",
    (0, 128, False): "mt_gemm_horiz_nvfp4_d_128_stg",
    (2, 256, True):  "mt_gemm_horiz_mxfp8_d_256_tma",
    (2, 256, False): "mt_gemm_horiz_mxfp8_d_256_stg",
    (2, 128, False): "mt_gemm_horiz_mxfp8_d_128_stg",
    (5, 256, True):  "mt_gemm_horiz_nvfp4_e8_256_tma",
    (5, 256, False): "mt_gemm_horiz_nvfp4_e8_256_stg",
    (5, 128, False): "mt_gemm_horiz_nvfp4_e8_128_stg",
}

_KCAT_FN_MAP = {
    (0, 256, True):  "mt_gemm_kcat_nvfp4_d_256_tma",
    (0, 256, False): "mt_gemm_kcat_nvfp4_d_256_stg",
    (0, 128, False): "mt_gemm_kcat_nvfp4_d_128_stg",
    (2, 256, True):  "mt_gemm_kcat_mxfp8_d_256_tma",
    (2, 256, False): "mt_gemm_kcat_mxfp8_d_256_stg",
    (2, 128, False): "mt_gemm_kcat_mxfp8_d_128_stg",
    (5, 256, True):  "mt_gemm_kcat_nvfp4_e8_256_tma",
    (5, 256, False): "mt_gemm_kcat_nvfp4_e8_256_stg",
    (5, 128, False): "mt_gemm_kcat_nvfp4_e8_128_stg",
}

_VCAT_SK_FN_MAP = {
    (0, 256): "mt_gemm_vcat_nvfp4_d_256_sk",
    (0, 128): "mt_gemm_vcat_nvfp4_d_128_sk",
    (2, 256): "mt_gemm_vcat_mxfp8_d_256_sk",
    (2, 128): "mt_gemm_vcat_mxfp8_d_128_sk",
    (5, 256): "mt_gemm_vcat_nvfp4_e8_256_sk",
    (5, 128): "mt_gemm_vcat_nvfp4_e8_128_sk",
}

_VCAT_FN_MAP = {
    (0, 256, True):  "mt_gemm_vcat_nvfp4_d_256_tma",
    (0, 256, False): "mt_gemm_vcat_nvfp4_d_256_stg",
    (0, 128, False): "mt_gemm_vcat_nvfp4_d_128_stg",
    (2, 256, True):  "mt_gemm_vcat_mxfp8_d_256_tma",
    (2, 256, False): "mt_gemm_vcat_mxfp8_d_256_stg",
    (2, 128, False): "mt_gemm_vcat_mxfp8_d_128_stg",
    (5, 256, True):  "mt_gemm_vcat_nvfp4_e8_256_tma",
    (5, 256, False): "mt_gemm_vcat_nvfp4_e8_256_stg",
    (5, 128, False): "mt_gemm_vcat_nvfp4_e8_128_stg",
}

BS_SK_FN_MAP = {
    (0, 256): "mt_gemm_nvfp4_d_256_sk",
    (0, 128): "mt_gemm_nvfp4_d_128_sk",
    (2, 256): "mt_gemm_mxfp8_d_256_sk",
    (2, 128): "mt_gemm_mxfp8_d_128_sk",
    (5, 256): "mt_gemm_nvfp4_e8_256_sk",
    (5, 128): "mt_gemm_nvfp4_e8_128_sk",
    (6, 256): "mt_gemm_fp8_d_256_sk",
    (6, 128): "mt_gemm_fp8_d_128_sk",
}


def _horiz_gated_smem_bytes(mode: int) -> int:
    sf_b = 4 if mode == 2 else 8
    raw = 2 * (128 * 64 + 2 * 64 * 64 + 128 * sf_b + 2 * 64 * sf_b)
    off_sh = ((raw + 127) // 128) * 128
    off_meta = ((off_sh + 128 * 36 * 2 + 127) // 128) * 128
    return off_meta + 2 * 16 + 128


def _horiz_smem_bytes(mode: int, tm: int, use_tma_epi: bool) -> int:
    is_fp8 = (mode == 2)
    stages = 3 if tm == 256 else 4
    sf_b = 4 if is_fp8 else 8
    sc_b = 16384 if use_tma_epi else 8192
    raw = stages * (tm * 64 + 128 * 64) + sc_b + stages * (tm * sf_b + 128 * sf_b)
    return ((raw + 127) // 128) * 128 + stages * 16 + 128


def _l2_chunk_m_cands(node: Node, M: int, x_shape: tuple[int, ...]) -> list[int]:
    """Return deduplicated candidate M sizes (full + L2 chunk + remainder chunk)."""
    m_cands = [M]
    if "_l2_chunk_t" in node.attrs:
        scale_r = max(1, M // max(1, int(x_shape[0])))
        m_cands.append(int(node.attrs["_l2_chunk_t"]) * scale_r)
        if "_l2_chunk_rem_t" in node.attrs:
            m_cands.append(int(node.attrs["_l2_chunk_rem_t"]) * scale_r)
    return list(dict.fromkeys(m_cands))
