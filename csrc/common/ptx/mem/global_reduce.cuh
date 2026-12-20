#pragma once
// Shared SM121A (Blackwell GB10) hardware global reductions (REDG & TMA UBLKRED).

#include <stdint.h>
#include "common/ptx/ptx_tma.cuh"

// ----------------------------------------------------------------------------
// Hardware Global Reductions (REDG & TMA UBLKRED)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void red_global_add_f32(float* ptr, float val) {
    asm volatile("red.relaxed.gpu.global.add.noftz.f32 [%0], %1;\n" :: "l"(ptr), "f"(val) : "memory");
}

__device__ __forceinline__ void red_global_add_f32x4(float* ptr, float a, float b, float c, float d) {
    asm volatile(
        "red.relaxed.gpu.global.add.noftz.v4.f32 [%0], {%1, %2, %3, %4};\n"
        :: "l"(ptr), "f"(a), "f"(b), "f"(c), "f"(d) : "memory"
    );
}

__device__ __forceinline__ void red_global_add_bf16x8(
    void* ptr, uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3
) {
    asm volatile(
        "red.global.v4.bf16x2.add.noftz [%0], {%1, %2, %3, %4};\n"
        :: "l"(ptr), "r"(v0), "r"(v1), "r"(v2), "r"(v3) : "memory"
    );
}

__device__ __forceinline__ void red_global_add_f16x8(
    void* ptr, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3
) {
    asm volatile(
        "red.global.v4.f16x2.add.noftz [%0], {%1, %2, %3, %4};\n"
        :: "l"(ptr), "r"(p0), "r"(p1), "r"(p2), "r"(p3) : "memory"
    );
}

// SM121A PTX 9.4 L2-hinted relaxed.gpu hardware global reductions (Bible §2.6 L166)
__device__ __forceinline__ void red_global_add_f32_noftz_hint(float* ptr, float val, uint64_t pol) {
    asm volatile(
        "red.relaxed.gpu.global.add.noftz.L2::cache_hint.f32 [%0], %1, %2;\n"
        :: "l"(ptr), "f"(val), "l"(pol) : "memory"
    );
}

__device__ __forceinline__ void red_global_add_f32x4_noftz_hint(
    float* ptr, float a, float b, float c, float d, uint64_t pol
) {
    asm volatile(
        "red.relaxed.gpu.global.add.noftz.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;\n"
        :: "l"(ptr), "f"(a), "f"(b), "f"(c), "f"(d), "l"(pol) : "memory"
    );
}

__device__ __forceinline__ void red_global_add_bf16x8_hint(
    void* ptr, uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3, uint64_t pol
) {
    asm volatile(
        "red.relaxed.gpu.global.L2::cache_hint.v4.bf16x2.add.noftz [%0], {%1, %2, %3, %4}, %5;\n"
        :: "l"(ptr), "r"(v0), "r"(v1), "r"(v2), "r"(v3), "l"(pol) : "memory"
    );
}

__device__ __forceinline__ void red_global_add_f16x8_hint(
    void* ptr, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3, uint64_t pol
) {
    asm volatile(
        "red.relaxed.gpu.global.L2::cache_hint.v4.f16x2.add.noftz [%0], {%1, %2, %3, %4}, %5;\n"
        :: "l"(ptr), "r"(p0), "r"(p1), "r"(p2), "r"(p3), "l"(pol) : "memory"
    );
}

// SM121A 1D TMA hardware bulk BF16 atomic add (UBLKRED.G.S.ADD.BF16.RN.STRONG.GPU, Bible §2.5 L140)
__device__ __forceinline__ void ptx_tma_reduce_add_bf16_hint(
    void* gmem_dst, uint32_t smem_saddr, uint32_t nbytes, uint64_t pol
) {
    asm volatile(
        "cp.reduce.async.bulk.relaxed.gpu.global.shared::cta.bulk_group.L2::cache_hint.add.noftz.bf16 [%0], [%1], %2, %3;\n"
        :: "l"(gmem_dst), "r"(smem_saddr), "r"(nbytes), "l"(pol) : "memory"
    );
}

__device__ __forceinline__ void ptx_tma_reduce_add_f32_hint(
    void* gmem_dst, uint32_t smem_saddr, uint32_t nbytes, uint64_t pol
) {
    asm volatile(
        "cp.reduce.async.bulk.relaxed.gpu.global.shared::cta.bulk_group.L2::cache_hint.add.f32 [%0], [%1], %2, %3;\n"
        :: "l"(gmem_dst), "r"(smem_saddr), "r"(nbytes), "l"(pol) : "memory"
    );
}

__device__ __forceinline__ uint32_t ptx_match_any_sync_u32(uint32_t mask, uint32_t val) {
    uint32_t out;
    asm("match.any.sync.b32 %0, %1, %2;" : "=r"(out) : "r"(val), "r"(mask));
    return out;
}

__device__ __forceinline__ void tma_reduce_add_f32_cta(float* gmem_dst, float* smem_src, uint32_t nbytes) {
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_src));
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile(
            "cp.reduce.async.bulk.relaxed.gpu.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;\n"
            "cp.async.bulk.commit_group;\n"
            "cp.async.bulk.wait_group.read 0;\n"
            :: "l"(gmem_dst), "r"(saddr), "r"(nbytes) : "memory"
        );
    }
    __syncthreads();
}

__device__ __forceinline__ void tma_reduce_add_f32_cta_async(
    float* gmem_dst, const float* smem_src, uint32_t nbytes
) {
    __syncthreads();
    if (threadIdx.x == 0 && nbytes > 0u) {
        uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_src));
        uint64_t pol = ptx_createpolicy_l2_evict_last();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile(
            "cp.reduce.async.bulk.relaxed.gpu.global.shared::cta.bulk_group.L2::cache_hint.add.f32 [%0], [%1], %2, %3;\n"
            "cp.async.bulk.commit_group;\n"
            "cp.async.bulk.wait_group.read 0;\n"
            :: "l"(gmem_dst), "r"(saddr), "r"(nbytes), "l"(pol) : "memory"
        );
    }
    __syncthreads();
}
