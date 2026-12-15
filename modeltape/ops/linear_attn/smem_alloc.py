"""Byte-exact SMEM sizing and CUDA-Graph-safe static buffer allocators for SM121A linear attention."""

from __future__ import annotations

import struct
from typing import Any

from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.ops.linear_attn.config import CHUNK_SIZE
from modeltape.runtime.tensor import GpuTensor


# ---------------- Exact SMEM Calculations (Byte-Exact with csrc/linear_attn/*.cu) ----------------

def smem_wy_prep(mode_id: int, dk_max: int) -> int:
    sep_w = 0 if (mode_id == 0 and dk_max <= 128) else (64 * dk_max * 2)
    sz = (
        64 * dk_max * 2
        + sep_w
        + 64 * 64 * 2
        + 64 * 64 * 4
        + 64 * 4
        + (64 * dk_max * 4 if mode_id == 1 else 64 * 4)
    )
    return (sz + 255) & ~255


def smem_state_scan(mode_id: int, dk_max: int, bv: int) -> int:
    sz = (
        64 * dk_max * 2
        + 64 * bv * 2
        + dk_max * bv * 2
        + (dk_max * 4 if mode_id == 1 else 64 * 4)
        + (64 * 4 if mode_id == 2 else 0)
    )
    return (sz + 255) & ~255


def smem_fwd_o(mode_id: int, dk_max: int, prec: int) -> int:
    bv = 32 if dk_max == 256 else 64
    fixed = (
        64 * dk_max * 2
        + 64 * 64 * 2
        + (0 if mode_id == 1 else 64 * 4)
        + (64 * 4 if mode_id == 2 else 0)
    )
    fixed = (fixed + 31) & ~31
    if mode_id == 1:
        kda_scr = 32 * dk_max * 2 + 512
        ph1 = 64 * dk_max * 2 + 16384 + kda_scr + 64 * dk_max * 4
    elif prec == 2:
        ph1 = 64 * dk_max * 2 + 64 * (dk_max >> 1) + 2 * 64 * (dk_max >> 4)
    elif prec == 1 and dk_max <= 128:
        ph1 = 64 * dk_max * 2 + 64 * dk_max + 2 * 64 * (dk_max >> 5)
    else:
        ph1 = 64 * dk_max * 2
    ph2 = 64 * bv * 2 + dk_max * bv * 2
    return ((fixed + max(ph1, ph2)) + 255) & ~255


def smem_bwd_prep(mode_id: int, dk_max: int, prec: int) -> int:
    fixed = (
        64 * dk_max * 2
        + (64 * 64 * 2 + 512 if mode_id == 1 else 64 * 64 * 2)
        + (0 if mode_id == 1 else 64 * 4)
    )
    fixed = (fixed + 31) & ~31
    if mode_id == 1:
        ph1 = 64 * dk_max * 2 + 16384 + 64 * dk_max * 4
    elif prec == 2:
        ph1 = 64 * dk_max * 2 + 64 * (dk_max >> 1) + 2 * 64 * (dk_max >> 4)
    elif prec == 1 and dk_max <= 128:
        ph1 = 64 * dk_max * 2 + 64 * dk_max + 2 * 64 * (dk_max >> 5)
    else:
        ph1 = 64 * dk_max * 2
    ph2 = 16384
    return ((fixed + max(ph1, ph2)) + 255) & ~255


def smem_bwd_dhu_scan(mode_id: int, dk_max: int, bv: int) -> int:
    sz = (
        64 * dk_max * 2
        + 64 * bv * 2 * 2
        + dk_max * bv * 2
        + (dk_max * 4 if mode_id == 1 else 64 * 4)
    )
    return (sz + 255) & ~255


def smem_bwd_dqkg(mode_id: int, dk_max: int, fp8_tc: int) -> int:
    bv = 64 if dk_max <= 128 else 32
    if mode_id == 2:
        tbf_sz = (64 * 64 * 2) if dk_max > 128 else 0
        fixed = (64 * 64 * 4 + tbf_sz + dk_max * 4 + 3 * 64 * 4 + 127) & ~127
        if fp8_tc:
            n_v32 = bv >> 5
            ph_b = 3 * (64 * bv + 64 * n_v32) + (dk_max * bv + dk_max * n_v32)
        else:
            ph_b = (64 * bv * 2) * 2 + (dk_max * bv * 2)
        ph_c = (64 * dk_max * 2) * 2
        return ((fixed + max(ph_b, ph_c)) + 255) & ~255
    fixed = (
        64 * dk_max * 2
        + 64 * 64 * 2
        + 64 * 64 * 4
        + 64 * 4
        + 64 * 4
        + dk_max * 4
        + (dk_max if mode_id == 1 else 64) * 4
    )
    fixed = (fixed + 127) & ~127
    if fp8_tc:
        n_v32 = bv >> 5
        fp8_sz = 3 * (64 * bv + 64 * n_v32) + (dk_max * bv + dk_max * n_v32)
        b5_sz = 2 * (64 * bv + 64 * n_v32) + 3 * (64 * bv * 2)
        ph_b = max(fp8_sz, b5_sz)
    else:
        ph_b = (64 * bv * 2) * 3 + (dk_max * bv * 2)
    ph_c = 64 * dk_max * 2 + (64 * dk_max * 4 if mode_id == 1 else 0)
    return ((fixed + max(ph_b, ph_c, 8192)) + 255) & ~255


# ---------------- Buffer Allocation Helpers (100% Static & CUDA-Graph Safe) ----------------

def alloc_shared(ctx: ExecContext, bucket: int, tag: str, shape: tuple[int, ...], dtype: str) -> GpuTensor:
    key = f"{tag}_{shape}_{dtype}"
    return ctx.alloc_scratch(bucket, key, shape, dtype)


def get_shared(ctx: ExecContext, bucket: int, tag: str, shape: tuple[int, ...], dtype: str) -> GpuTensor:
    key = f"{tag}_{shape}_{dtype}"
    return ctx.get_scratch(bucket, key)


def alloc_compact_pair(
    alloc_fn: Any, prefix: tuple[int, ...], D: int, compact: bool, name: str
) -> tuple[GpuTensor, GpuTensor | None]:
    if not compact:
        return alloc_fn(name, (*prefix, D), "bf16"), None
    d_pad32 = (D + 31) & ~31
    return (
        alloc_fn(f"{name}_d", (*prefix, d_pad32), "u8"),
        alloc_fn(f"{name}_s", (*prefix, d_pad32 >> 5), "u8"),
    )


def alloc_T_pair(
    alloc_fn: Any, total_chunks: int, H_v: int, compact: bool
) -> tuple[GpuTensor, GpuTensor | None]:
    if not compact:
        return alloc_fn("T_d", (total_chunks, H_v, 64, 64), "bf16"), None
    return (
        alloc_fn("T_d", (total_chunks, H_v, 64, 64), "u8"),
        alloc_fn("T_s", (total_chunks, H_v, 64, 2), "u8"),
    )


def alloc_ckpt_pair(
    alloc_fn: Any, total_chunks: int, H_v: int, D_k: int, D_v: int, ckpt_mxfp8: int, name: str
) -> tuple[GpuTensor, GpuTensor | None]:
    if ckpt_mxfp8:
        d_v_pad32 = (D_v + 31) & ~31
        return (
            alloc_fn(f"{name}_d", (total_chunks, H_v, D_k, d_v_pad32), "u8"),
            alloc_fn(f"{name}_s", (total_chunks, H_v, D_k, d_v_pad32 >> 5), "u8"),
        )
    return alloc_fn(f"{name}_d", (total_chunks, H_v, D_k, D_v), "bf16"), None


def upload_static_meta(
    cu_t: GpuTensor,
    dco_t: GpuTensor,
    cs_t: GpuTensor,
    cl_t: GpuTensor,
    B: int,
    T: int,
    seg_cu_t: GpuTensor | None,
    seg_co_t: GpuTensor | None,
    doc_so_t: GpuTensor | None,
    p_target: int,
    min_ch_per_seg: int,
) -> None:
    cu_cpu = [i * T for i in range(B + 1)]
    doc_chunk_off = [0]
    chunk_starts: list[int] = []
    chunk_lens: list[int] = []
    for d in range(B):
        s, e = cu_cpu[d], cu_cpu[d + 1]
        nc = cdiv(e - s, CHUNK_SIZE)
        for c in range(nc):
            cs = s + c * CHUNK_SIZE
            chunk_starts.append(cs)
            chunk_lens.append(min(CHUNK_SIZE, e - cs))
        doc_chunk_off.append(doc_chunk_off[-1] + nc)

    cu_t.copy_from_bytes(struct.pack(f"<{len(cu_cpu)}q", *cu_cpu))
    dco_t.copy_from_bytes(struct.pack(f"<{len(doc_chunk_off)}i", *doc_chunk_off))
    cs_t.copy_from_bytes(struct.pack(f"<{len(chunk_starts)}q", *chunk_starts))
    cl_t.copy_from_bytes(struct.pack(f"<{len(chunk_lens)}i", *chunk_lens))

    if seg_cu_t is not None and seg_co_t is not None and doc_so_t is not None:
        seg_cu = [cu_cpu[0]]
        seg_chunk_off: list[int] = []
        doc_seg_off = [0]
        for d in range(B):
            s, e = cu_cpu[d], cu_cpu[d + 1]
            c_base = doc_chunk_off[d]
            nc = doc_chunk_off[d + 1] - c_base
            p_d = min(p_target, max(1, nc // min_ch_per_seg))
            for p in range(p_d):
                c0 = (p * nc) // p_d
                c1 = ((p + 1) * nc) // p_d
                t1 = min(e, s + c1 * CHUNK_SIZE) if p < p_d - 1 else e
                seg_chunk_off.append(c_base + c0)
                seg_cu.append(t1)
            doc_seg_off.append(doc_seg_off[-1] + p_d)
        seg_cu_t.copy_from_bytes(struct.pack(f"<{len(seg_cu)}q", *seg_cu))
        seg_co_t.copy_from_bytes(struct.pack(f"<{len(seg_chunk_off)}i", *seg_chunk_off))
        doc_so_t.copy_from_bytes(struct.pack(f"<{len(doc_seg_off)}i", *doc_seg_off))
