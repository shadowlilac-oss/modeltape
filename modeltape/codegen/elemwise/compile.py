"""CUDA kernel artifact metadata, SM121A helper preamble, hashing, and compilation glue."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from modeltape.ir.passes.fuse_elemwise import SubOp
from modeltape.ir.graph import Value


@dataclass(frozen=True)
class GeneratedElemwiseKernel:
    kernel_name: str
    cuda_source: str
    is_row_reduce: bool
    has_dropout: bool = False


COMMON_EW_HELPERS = r"""#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_quant.cuh"
#include "common/reduce.cuh"

__device__ __forceinline__ u32x8 ew_load_bf16_16_pk(const __nv_bfloat16* ptr) {
    if (((uintptr_t)ptr & 31u) == 0u) {
        return ld_global_256_ef(ptr);
    }
    u32x8 v;
    if (((uintptr_t)ptr & 3u) == 0u) {
        const uint32_t* pu = reinterpret_cast<const uint32_t*>(ptr);
        v.x0 = pu[0]; v.x1 = pu[1]; v.x2 = pu[2]; v.x3 = pu[3];
        v.x4 = pu[4]; v.x5 = pu[5]; v.x6 = pu[6]; v.x7 = pu[7];
    } else {
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ptr);
        v.x0 = (uint32_t)p16[0]  | ((uint32_t)p16[1]  << 16);
        v.x1 = (uint32_t)p16[2]  | ((uint32_t)p16[3]  << 16);
        v.x2 = (uint32_t)p16[4]  | ((uint32_t)p16[5]  << 16);
        v.x3 = (uint32_t)p16[6]  | ((uint32_t)p16[7]  << 16);
        v.x4 = (uint32_t)p16[8]  | ((uint32_t)p16[9]  << 16);
        v.x5 = (uint32_t)p16[10] | ((uint32_t)p16[11] << 16);
        v.x6 = (uint32_t)p16[12] | ((uint32_t)p16[13] << 16);
        v.x7 = (uint32_t)p16[14] | ((uint32_t)p16[15] << 16);
    }
    return v;
}

__device__ __forceinline__ void ew_store_bf16_16_pk(__nv_bfloat16* ptr, const u32x8& v) {
    if (((uintptr_t)ptr & 31u) == 0u) {
        st_global_256_ef(ptr, v);
    } else if (((uintptr_t)ptr & 3u) == 0u) {
        uint32_t* pu = reinterpret_cast<uint32_t*>(ptr);
        pu[0] = v.x0; pu[1] = v.x1; pu[2] = v.x2; pu[3] = v.x3;
        pu[4] = v.x4; pu[5] = v.x5; pu[6] = v.x6; pu[7] = v.x7;
    } else {
        uint16_t* p16 = reinterpret_cast<uint16_t*>(ptr);
        p16[0]  = (uint16_t)(v.x0 & 0xffffu); p16[1]  = (uint16_t)(v.x0 >> 16);
        p16[2]  = (uint16_t)(v.x1 & 0xffffu); p16[3]  = (uint16_t)(v.x1 >> 16);
        p16[4]  = (uint16_t)(v.x2 & 0xffffu); p16[5]  = (uint16_t)(v.x2 >> 16);
        p16[6]  = (uint16_t)(v.x3 & 0xffffu); p16[7]  = (uint16_t)(v.x3 >> 16);
        p16[8]  = (uint16_t)(v.x4 & 0xffffu); p16[9]  = (uint16_t)(v.x4 >> 16);
        p16[10] = (uint16_t)(v.x5 & 0xffffu); p16[11] = (uint16_t)(v.x5 >> 16);
        p16[12] = (uint16_t)(v.x6 & 0xffffu); p16[13] = (uint16_t)(v.x6 >> 16);
        p16[14] = (uint16_t)(v.x7 & 0xffffu); p16[15] = (uint16_t)(v.x7 >> 16);
    }
}

__device__ __forceinline__ void ew_load_f32_16(const float* ptr, float out[16]) {
    if (((uintptr_t)ptr & 31u) == 0u) {
        u32x8 a = ld_global_256_ef(ptr);
        u32x8 b = ld_global_256_ef(ptr + 8);
        out[0] = __uint_as_float(a.x0); out[1] = __uint_as_float(a.x1);
        out[2] = __uint_as_float(a.x2); out[3] = __uint_as_float(a.x3);
        out[4] = __uint_as_float(a.x4); out[5] = __uint_as_float(a.x5);
        out[6] = __uint_as_float(a.x6); out[7] = __uint_as_float(a.x7);
        out[8] = __uint_as_float(b.x0); out[9] = __uint_as_float(b.x1);
        out[10] = __uint_as_float(b.x2); out[11] = __uint_as_float(b.x3);
        out[12] = __uint_as_float(b.x4); out[13] = __uint_as_float(b.x5);
        out[14] = __uint_as_float(b.x6); out[15] = __uint_as_float(b.x7);
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) out[i] = ptr[i];
    }
}

__device__ __forceinline__ void ew_store_f32_16(float* ptr, const float in[16]) {
    if (((uintptr_t)ptr & 31u) == 0u) {
        u32x8 a, b;
        a.x0 = __float_as_uint(in[0]);  a.x1 = __float_as_uint(in[1]);
        a.x2 = __float_as_uint(in[2]);  a.x3 = __float_as_uint(in[3]);
        a.x4 = __float_as_uint(in[4]);  a.x5 = __float_as_uint(in[5]);
        a.x6 = __float_as_uint(in[6]);  a.x7 = __float_as_uint(in[7]);
        b.x0 = __float_as_uint(in[8]);  b.x1 = __float_as_uint(in[9]);
        b.x2 = __float_as_uint(in[10]); b.x3 = __float_as_uint(in[11]);
        b.x4 = __float_as_uint(in[12]); b.x5 = __float_as_uint(in[13]);
        b.x6 = __float_as_uint(in[14]); b.x7 = __float_as_uint(in[15]);
        st_global_256_ef(ptr, a);
        st_global_256_ef(ptr + 8, b);
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) ptr[i] = in[i];
    }
}

__device__ __forceinline__ float ew_dropout_apply(
    float v, const uint32_t* rng_state, uint32_t salt, int64_t pos, float p, float inv_keep
) {
    if (!rng_state[1]) return v;
    uint64_t upos = static_cast<uint64_t>(pos);
    uint32_t c0 = static_cast<uint32_t>(upos);
    uint32_t c1 = salt ^ static_cast<uint32_t>(upos >> 32);
    uint32_t k0 = rng_state[0] ^ 0x9E3779B9u;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        uint32_t hi = __umulhi(0xD2511F53u, c0);
        uint32_t lo = 0xD2511F53u * c0;
        c0 = hi ^ k0 ^ c1;
        c1 = lo;
        k0 += 0x9E3779B9u;
    }
    float u = static_cast<float>(c0 >> 8) * (1.0f / 16777216.0f);
    return (u >= p) ? (v * inv_keep) : 0.0f;
}

__device__ __forceinline__ void ew_tma_reduce_add_f32_cta(float* g_dst, const float* s_src, uint32_t nbytes) {
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if (threadIdx.x == 0 && nbytes > 0) {
        uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(s_src));
        asm volatile(
            "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;\n"
            "cp.async.bulk.commit_group;\n"
            "cp.async.bulk.wait_group.sync_restrict::proxy::async 0;\n"
            :: "l"(g_dst), "r"(saddr), "r"(nbytes) : "memory"
        );
    }
    __syncthreads();
}
"""


def dropout_base_salt(sub_ops: Sequence[SubOp]) -> int:
    """Base dropout salt passed as a runtime kernel arg so identical layers share 1 cubin."""
    for s in sub_ops:
        if "dropout_salt" in s.attrs:
            return int(s.attrs["dropout_salt"])
    return 0


def _sig_attrs(s: SubOp, base_salt: int) -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []
    for k, v in sorted(s.attrs.items()):
        if k == "dropout_salt":
            out.append((k, (int(v) - base_salt) & 0xFFFFFFFF))
        else:
            out.append((k, v))
    return out


def make_fwd_kernel_name(
    has_rn: bool,
    out_dt: str,
    in_kinds: Sequence[str],
    inputs: Sequence[Value],
    sub_ops: Sequence[SubOp],
) -> str:
    """Deterministic SHA-256 kernel symbol for a FUSED_ELEMWISE forward subgraph."""
    bs = dropout_base_salt(sub_ops)
    sig_str = (
        "v4_fwd_"
        + f"{has_rn}_{out_dt}_"
        + "_".join(f"{k}:{v.dtype}" for k, v in zip(in_kinds, inputs))
        + "_"
        + "_".join(f"{s.op.name}{s.in_slots}{_sig_attrs(s, bs)}" for s in sub_ops)
    )
    return f"mt_ew_fwd_{hashlib.sha256(sig_str.encode()).hexdigest()[:10]}"


def make_bwd_kernel_name(
    has_rn: bool,
    dy_dtype: str,
    diff_indices: Sequence[int],
    in_kinds: Sequence[str],
    in_dtypes: Sequence[str],
    sub_ops: Sequence[SubOp],
    extra_tag: str = "",
) -> str:
    """Deterministic SHA-256 kernel symbol for a FUSED_ELEMWISE_BWD backward subgraph."""
    bs = dropout_base_salt(sub_ops)
    sig_str = (
        "v5_bwd_"
        + f"{has_rn}_{dy_dtype}_{list(diff_indices)}_{extra_tag}_"
        + "_".join(f"{k}:{dt}" for k, dt in zip(in_kinds, in_dtypes))
        + "_"
        + "_".join(f"{s.op.name}{s.in_slots}{_sig_attrs(s, bs)}" for s in sub_ops)
    )
    return f"mt_ew_bwd_{hashlib.sha256(sig_str.encode()).hexdigest()[:10]}"


def compile_elemwise_kernel(
    gen: GeneratedElemwiseKernel,
    compile_inline_fn: Callable[[str, str, str], tuple[Any, Any]],
) -> tuple[str, Any, bool]:
    """Compile a generated elementwise kernel via the caller's inline nvcc cache callback."""
    cubin, _ = compile_inline_fn(gen.kernel_name, gen.cuda_source, gen.kernel_name)
    return gen.kernel_name, cubin, gen.is_row_reduce
