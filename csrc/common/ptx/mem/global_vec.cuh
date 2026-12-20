#pragma once
// Shared SM121A (Blackwell GB10) PTX 9.5 256-bit, 128-bit & 64-bit aligned global vector loads/stores.

#include <stdint.h>

struct __align__(32) u32x8 {
    uint32_t x0, x1, x2, x3, x4, x5, x6, x7;
};
struct __align__(16) u32x4 {
    uint32_t x0, x1, x2, x3;
};

// ----------------------------------------------------------------------------
// 256-Bit & 128-Bit / 64-Bit Global Loads & Stores
// ----------------------------------------------------------------------------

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

// PTX 8.8+ (sm_121a): 256-bit global load with L2::evict_last (for Phase-1 -> Phase-2 L2 reuse)
__device__ __forceinline__ u32x8 ld_global_256_el(const void* ptr) {
    u32x8 v;
    asm volatile(
        "ld.global.L1::evict_normal.L2::evict_last.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
        : "=r"(v.x0), "=r"(v.x1), "=r"(v.x2), "=r"(v.x3),
          "=r"(v.x4), "=r"(v.x5), "=r"(v.x6), "=r"(v.x7)
        : "l"(ptr)
    );
    return v;
}

// PTX 8.8+ (sm_121a): 256-bit streaming store with L1::no_allocate + L2::evict_first
__device__ __forceinline__ void st_global_256_na_ef(void* ptr, const u32x8& v) {
    asm volatile(
        "st.global.L1::no_allocate.L2::evict_first.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};\n"
        :
        : "l"(ptr),
          "r"(v.x0), "r"(v.x1), "r"(v.x2), "r"(v.x3),
          "r"(v.x4), "r"(v.x5), "r"(v.x6), "r"(v.x7)
        : "memory"
    );
}

// PTX 8.8+ (sm_121a): 256-bit global store with L2::evict_last (keeps sum_out L2-hot for immediate consumer)
__device__ __forceinline__ void st_global_256_el(void* ptr, const u32x8& v) {
    asm volatile(
        "st.global.L1::evict_normal.L2::evict_last.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};\n"
        :
        : "l"(ptr),
          "r"(v.x0), "r"(v.x1), "r"(v.x2), "r"(v.x3),
          "r"(v.x4), "r"(v.x5), "r"(v.x6), "r"(v.x7)
        : "memory"
    );
}

__device__ __forceinline__ u32x8 ld_global_256_ef_en(const void* ptr) {
    u32x8 v;
    asm volatile(
        "ld.global.L1::evict_first.L2::evict_normal.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
        : "=r"(v.x0), "=r"(v.x1), "=r"(v.x2), "=r"(v.x3),
          "=r"(v.x4), "=r"(v.x5), "=r"(v.x6), "=r"(v.x7)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ void st_global_256_ef_en(void* ptr, const u32x8& v) {
    asm volatile(
        "st.global.L1::evict_first.L2::evict_normal.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};\n"
        :
        : "l"(ptr),
          "r"(v.x0), "r"(v.x1), "r"(v.x2), "r"(v.x3),
          "r"(v.x4), "r"(v.x5), "r"(v.x6), "r"(v.x7)
        : "memory"
    );
}

__device__ __forceinline__ u32x8 ld_global_256_nc(const void* ptr) {
    u32x8 v;
    asm volatile(
        "ld.global.nc.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
        : "=r"(v.x0), "=r"(v.x1), "=r"(v.x2), "=r"(v.x3),
          "=r"(v.x4), "=r"(v.x5), "=r"(v.x6), "=r"(v.x7)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ u32x8 ld_global_256_ef_efl2(const void* ptr) {
    u32x8 v;
    asm volatile(
        "ld.global.L1::evict_first.L2::evict_first.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
        : "=r"(v.x0), "=r"(v.x1), "=r"(v.x2), "=r"(v.x3),
          "=r"(v.x4), "=r"(v.x5), "=r"(v.x6), "=r"(v.x7)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ u32x8 ld_global_256_ef_efl2_128b(const void* ptr) {
    u32x8 v;
    asm volatile(
        "ld.global.L1::evict_first.L2::evict_first.L2::128B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
        : "=r"(v.x0), "=r"(v.x1), "=r"(v.x2), "=r"(v.x3),
          "=r"(v.x4), "=r"(v.x5), "=r"(v.x6), "=r"(v.x7)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ void st_global_256_na_efl2(void* ptr, const u32x8& v) {
    asm volatile(
        "st.global.L1::no_allocate.L2::evict_first.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};\n"
        :
        : "l"(ptr),
          "r"(v.x0), "r"(v.x1), "r"(v.x2), "r"(v.x3),
          "r"(v.x4), "r"(v.x5), "r"(v.x6), "r"(v.x7)
        : "memory"
    );
}

// PTX 8.8+ (sm_121a): 256-bit streaming store with L1::no_allocate + L2::evict_last
__device__ __forceinline__ void st_global_256_na_ell2(void* ptr, const u32x8& v) {
    asm volatile(
        "st.global.L1::no_allocate.L2::evict_last.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};\n"
        :
        : "l"(ptr),
          "r"(v.x0), "r"(v.x1), "r"(v.x2), "r"(v.x3),
          "r"(v.x4), "r"(v.x5), "r"(v.x6), "r"(v.x7)
        : "memory"
    );
}

__device__ __forceinline__ u32x4 ld_global_128_ef_efl2(const void* ptr) {
    u32x4 v;
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    asm volatile(
        "ld.global.L1::evict_first.L2::cache_hint.L2::128B.v4.b32 {%0,%1,%2,%3}, [%4], %5;\n"
        : "=r"(v.x0), "=r"(v.x1), "=r"(v.x2), "=r"(v.x3)
        : "l"(ptr), "l"(pol)
    );
    return v;
}

__device__ __forceinline__ float ld_global_f32_ef_efl2(const float* ptr) {
    float v;
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    asm volatile(
        "ld.global.L1::evict_first.L2::cache_hint.f32 %0, [%1], %2;\n"
        : "=f"(v) : "l"(ptr), "l"(pol)
    );
    return v;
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

__device__ __forceinline__ u32x4 ld_global_128_ca(const void* ptr) {
    u32x4 v;
    asm volatile(
        "ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(v.x0), "=r"(v.x1), "=r"(v.x2), "=r"(v.x3)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ u32x4 ld_global_128(const void* ptr) {
    u32x4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x0), "=r"(v.x1), "=r"(v.x2), "=r"(v.x3) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_global_128_na(void* ptr, uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {
    asm volatile(
        "st.global.L1::no_allocate.v4.b32 [%0], {%1,%2,%3,%4};\n"
        :: "l"(ptr), "r"(v0), "r"(v1), "r"(v2), "r"(v3) : "memory"
    );
}

__device__ __forceinline__ void st_global_128_na_hint(
    void* ptr, uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3, uint64_t l2_policy
) {
    asm volatile(
        "st.global.L1::no_allocate.L2::cache_hint.v4.b32 [%0], {%1,%2,%3,%4}, %5;\n"
        :: "l"(ptr), "r"(v0), "r"(v1), "r"(v2), "r"(v3), "l"(l2_policy) : "memory"
    );
}

__device__ __forceinline__ void ld_global_64(const void* ptr, uint32_t& v0, uint32_t& v1) {
    asm volatile("ld.global.v2.u32 {%0,%1}, [%2];\n" : "=r"(v0), "=r"(v1) : "l"(ptr));
}

__device__ __forceinline__ void st_global_64(void* ptr, uint32_t v0, uint32_t v1) {
    asm volatile("st.global.v2.u32 [%0], {%1,%2};\n" :: "l"(ptr), "r"(v0), "r"(v1) : "memory");
}

__device__ __forceinline__ void st_global_64_na_hint(void* ptr, uint2 v, uint64_t l2_policy) {
    asm volatile(
        "st.global.L1::no_allocate.L2::cache_hint.v2.b32 [%0], {%1, %2}, %3;\n"
        :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(l2_policy) : "memory"
    );
}

__device__ __forceinline__ void st_global_32_cs(void* ptr, uint32_t v) {
    asm volatile("st.global.cs.b32 [%0], %1;\n" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ void st_global_32_na_hint(void* ptr, uint32_t v, uint64_t l2_policy) {
    asm volatile(
        "st.global.L1::no_allocate.L2::cache_hint.b32 [%0], %1, %2;\n"
        :: "l"(ptr), "r"(v), "l"(l2_policy) : "memory"
    );
}

__device__ __forceinline__ void st_global_f32_na_ef(float* ptr, float v) {
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    st_global_32_na_hint(ptr, __float_as_uint(v), pol);
}
