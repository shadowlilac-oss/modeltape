"""Format specification dataclasses and shape/block inference for HF FP8, NVFP4, and OCP MXFP4 weights."""

from __future__ import annotations

from dataclasses import dataclass

from modeltape.ir.graph import numel
from modeltape.weights.safetensors.slice import SafeTensorSlice
from modeltape.weights.quant.staging import _cdiv


@dataclass(frozen=True)
class _Fp8Spec:
    w_slice: SafeTensorSlice
    s_slice: SafeTensorSlice
    bm: int
    bk: int
    row_off: int
    col_off: int
    batch_rows: int
    batch_s_rows: int
    s_cols: int
    scale_dtype_mode: int  # 0=f32, 1=bf16, 2=f16


@dataclass(frozen=True)
class _Nvfp4Spec:
    w_slice: SafeTensorSlice
    s_slice: SafeTensorSlice
    ts_source: SafeTensorSlice | float | None
    logical_shape: tuple[int, ...]


@dataclass(frozen=True)
class _Mxfp4Spec:
    w_slice: SafeTensorSlice
    s_slice: SafeTensorSlice
    block_size: int
    logical_shape: tuple[int, ...]


def _infer_fp8_spec(w_slice: SafeTensorSlice, s_slice: SafeTensorSlice, block: int | tuple[int, int]) -> _Fp8Spec:
    if w_slice.has_gpu_ops or s_slice.has_gpu_ops:
        raise ValueError("wl.fp8() requires unsliced base SafeTensorSlice keys; apply slicing to the returned object")
    req_bm, req_bk = (int(block), int(block)) if isinstance(block, int) else (int(block[0]), int(block[1]))
    s_mode = {"f32": 0, "bf16": 1, "f16": 2}.get(s_slice.dtype)
    if s_mode is None:
        raise ValueError(f"Unsupported FP8 scale_inv dtype {s_slice.raw_dtype!r} for {s_slice.key!r}")

    w_sh, s_sh = w_slice.shape, s_slice.shape
    if len(w_sh) == 1:
        batch, M, K = 1, 1, w_sh[0]
    elif len(w_sh) == 2:
        batch, M, K = 1, w_sh[0], w_sh[1]
    else:
        batch, M, K = numel(w_sh[:-2]), w_sh[-2], w_sh[-1]

    if numel(s_sh) == 1:
        return _Fp8Spec(w_slice, s_slice, M, K, 0, 0, batch * M, 1, 1, s_mode)

    if batch == 1:
        if s_sh == (M,) or s_sh == (M, 1):
            bm, bk, sm, sk = 1, K, M, 1
        elif s_sh == (1, K):
            bm, bk, sm, sk = M, 1, 1, K
        elif len(s_sh) == 2:
            sm, sk = s_sh
            if _cdiv(M, req_bm) == sm and _cdiv(K, req_bk) == sk:
                bm, bk = req_bm, req_bk
            else:
                bm, bk = _cdiv(M, sm), _cdiv(K, sk)
                if _cdiv(M, bm) != sm or _cdiv(K, bk) != sk:
                    raise ValueError(f"FP8 scale_inv shape {s_sh} incompatible with weight shape {w_sh} (block={block})")
        else:
            raise ValueError(f"Unsupported 2D FP8 scale_inv shape {s_sh} for weight shape {w_sh}")
        return _Fp8Spec(w_slice, s_slice, bm, bk, 0, 0, M, sm, sk, s_mode)

    if s_sh == (batch,) or s_sh == (batch, 1, 1):
        bm, bk, sm, sk = M, K, 1, 1
    elif s_sh == (batch, M) or s_sh == (batch, M, 1):
        bm, bk, sm, sk = 1, K, M, 1
    elif len(s_sh) >= 3 and numel(s_sh[:-2]) == batch:
        sm, sk = s_sh[-2], s_sh[-1]
        if _cdiv(M, req_bm) == sm and _cdiv(K, req_bk) == sk:
            bm, bk = req_bm, req_bk
        else:
            bm, bk = _cdiv(M, sm), _cdiv(K, sk)
            if _cdiv(M, bm) != sm or _cdiv(K, bk) != sk:
                raise ValueError(f"Batched FP8 scale_inv shape {s_sh} incompatible with {w_sh} (block={block})")
    else:
        raise ValueError(f"Unsupported batched FP8 scale_inv shape {s_sh} for {w_sh}")
    return _Fp8Spec(w_slice, s_slice, bm, bk, 0, 0, M, sm, sk, s_mode)


def _infer_nvfp4_spec(
    w_slice: SafeTensorSlice, s_slice: SafeTensorSlice, ts_source: SafeTensorSlice | float | None
) -> _Nvfp4Spec:
    if w_slice.has_gpu_ops or s_slice.has_gpu_ops:
        raise ValueError("wl.nvfp4() requires base SafeTensorSlice keys; apply slicing to the returned object")
    if w_slice.elem_bytes != 1 or s_slice.elem_bytes != 1:
        raise ValueError(
            f"wl.nvfp4() expects 1-byte U8 weight & UE4M3 scales, got {w_slice.raw_dtype}/{s_slice.raw_dtype}"
        )
    if len(w_slice.shape) < 1:
        raise ValueError(f"NVFP4 weight must be >= 1D, got shape {w_slice.shape}")
    logical_shape = w_slice.shape[:-1] + (w_slice.shape[-1] * 2,)
    if logical_shape[-1] % 16 != 0:
        raise ValueError(f"NVFP4 last dim must be divisible by 16, got logical shape {logical_shape}")
    expected_blks = numel(logical_shape) // 16
    if s_slice.numel != expected_blks:
        raise ValueError(f"NVFP4 block scale numel {s_slice.numel} != expected {expected_blks} for {logical_shape}")
    return _Nvfp4Spec(w_slice, s_slice, ts_source, logical_shape)


def _infer_mxfp4_spec(w_slice: SafeTensorSlice, s_slice: SafeTensorSlice) -> _Mxfp4Spec:
    if w_slice.has_gpu_ops or s_slice.has_gpu_ops:
        raise ValueError("wl.mxfp4() requires base SafeTensorSlice keys; apply slicing to the returned object")
    if w_slice.elem_bytes != 1 or s_slice.elem_bytes != 1:
        raise ValueError(
            f"wl.mxfp4() expects 1-byte U8 weight & U8/F8_E8M0 scales, got {w_slice.raw_dtype}/{s_slice.raw_dtype}"
        )
    if len(w_slice.shape) >= 2 and w_slice.shape[-1] == 16 and s_slice.shape == w_slice.shape[:-1]:
        logical_shape = w_slice.shape[:-2] + (w_slice.shape[-2] * 32,)
        block_size = 32
    else:
        logical_shape = w_slice.shape[:-1] + (w_slice.shape[-1] * 2,)
        total_elems = numel(logical_shape)
        if s_slice.numel * 32 == total_elems:
            block_size = 32
        elif s_slice.numel * 16 == total_elems:
            block_size = 16
        else:
            raise ValueError(f"MXFP4 scale shape {s_slice.shape} incompatible with weight shape {w_slice.shape}")
    return _Mxfp4Spec(w_slice, s_slice, block_size, logical_shape)
