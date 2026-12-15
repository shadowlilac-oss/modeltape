#pragma once
// Shared SM121A (Blackwell GB10) PTX 9.5 streaming memory & async bulk reduction primitives.

#include <stdint.h>

struct __align__(32) u32x8 {
    uint32_t x0, x1, x2, x3, x4, x5, x6, x7;
};
struct __align__(16) u32x4 {
    uint32_t x0, x1, x2, x3;
};

__device__ __forceinline__ u32x8 ld_global_256_ef(const void* ptr) {
    u32x8 v;
    asm volatile(
        "ld.global.L1::evict_first.L2::256B.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
        : "=r"(v.x0), "=r"(v.x1), "=r"(v.x2), "=r"(v.x3),
          "=r"(v.x4), "=r"(v.x5), "=r"(v.x6), "=r"(v.x7)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ void st_global_256_ef(void* ptr, const u32x8& v) {
    asm volatile(
        "st.global.L1::evict_first.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};\n"
        :
        : "l"(ptr),
          "r"(v.x0), "r"(v.x1), "r"(v.x2), "r"(v.x3),
          "r"(v.x4), "r"(v.x5), "r"(v.x6), "r"(v.x7)
        : "memory"
    );
}

__device__ __forceinline__ u32x4 ld_global_128_ef(const void* ptr) {
    u32x4 v;
    asm volatile(
        "ld.global.L1::evict_first.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(v.x0), "=r"(v.x1), "=r"(v.x2), "=r"(v.x3)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ void st_global_128_ef(void* ptr, const u32x4& v) {
    asm volatile(
        "st.global.L1::evict_first.v4.u32 [%0], {%1,%2,%3,%4};\n"
        :
        : "l"(ptr), "r"(v.x0), "r"(v.x1), "r"(v.x2), "r"(v.x3)
        : "memory"
    );
}

__device__ __forceinline__ void red_global_add_f32x4(float* ptr, float a, float b, float c, float d) {
    asm volatile(
        "red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n"
        :
        : "l"(ptr), "f"(a), "f"(b), "f"(c), "f"(d)
        : "memory"
    );
}

__device__ __forceinline__ void tma_reduce_add_f32_cta(float* gmem_dst, float* smem_src, uint32_t nbytes) {
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_src));
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile(
            "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;\n"
            "cp.async.bulk.commit_group;\n"
            "cp.async.bulk.wait_group.read 0;\n"
            :
            : "l"(gmem_dst), "r"(saddr), "r"(nbytes)
            : "memory"
        );
    }
    __syncthreads();
}
