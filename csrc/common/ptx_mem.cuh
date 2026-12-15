#pragma once
// Shared SM121A (Blackwell GB10) PTX 9.5 streaming memory, cp.async, prefetch & REDG/UBLKRED primitives.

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

__device__ __forceinline__ u32x8 ld_global_256_ef_en(const void* ptr) {
    u32x8 v;
    asm(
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
    asm(
        "ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(v.x0), "=r"(v.x1), "=r"(v.x2), "=r"(v.x3)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ u32x4 ld_global_128(const void* ptr) {
    u32x4 v;
    asm("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];\n"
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
    asm("ld.global.v2.u32 {%0,%1}, [%2];\n" : "=r"(v0), "=r"(v1) : "l"(ptr));
}

__device__ __forceinline__ void st_global_64(void* ptr, uint32_t v0, uint32_t v1) {
    asm volatile("st.global.v2.u32 [%0], {%1,%2};\n" :: "l"(ptr), "r"(v0), "r"(v1) : "memory");
}

// ----------------------------------------------------------------------------
// Alignment-Guarded 256-Bit / 128-Bit / 64-Bit Global Load & Store Helpers
// ----------------------------------------------------------------------------

__device__ __forceinline__ u32x8 ld_global_256_safe(const void* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 31u) == 0u) return ld_global_256_ef(ptr);
    u32x8 v;
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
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

__device__ __forceinline__ u32x8 ld_global_256_nc_safe(const void* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 31u) == 0u) return ld_global_256_nc(ptr);
    return ld_global_256_safe(ptr);
}

__device__ __forceinline__ void st_global_256_safe(void* ptr, const u32x8& v) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 31u) == 0u) {
        st_global_256_ef(ptr, v);
        return;
    }
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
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

__device__ __forceinline__ u32x4 ld_global_128_safe(const void* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) return ld_global_128_ef(ptr);
    const uint8_t* pb = reinterpret_cast<const uint8_t*>(ptr);
    u32x4 v;
    v.x0 = (uint32_t)pb[0]  | ((uint32_t)pb[1]  << 8) | ((uint32_t)pb[2]  << 16) | ((uint32_t)pb[3]  << 24);
    v.x1 = (uint32_t)pb[4]  | ((uint32_t)pb[5]  << 8) | ((uint32_t)pb[6]  << 16) | ((uint32_t)pb[7]  << 24);
    v.x2 = (uint32_t)pb[8]  | ((uint32_t)pb[9]  << 8) | ((uint32_t)pb[10] << 16) | ((uint32_t)pb[11] << 24);
    v.x3 = (uint32_t)pb[12] | ((uint32_t)pb[13] << 8) | ((uint32_t)pb[14] << 16) | ((uint32_t)pb[15] << 24);
    return v;
}

__device__ __forceinline__ void st_global_128_safe(void* ptr, const u32x4& v) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
        st_global_128_ef(ptr, v);
        return;
    }
    uint32_t* pu = reinterpret_cast<uint32_t*>(ptr);
    pu[0] = v.x0; pu[1] = v.x1; pu[2] = v.x2; pu[3] = v.x3;
}

__device__ __forceinline__ uint64_t ld_global_64_safe(const uint8_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) return *reinterpret_cast<const uint64_t*>(p);
    uint32_t lo = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    uint32_t hi = (uint32_t)p[4] | ((uint32_t)p[5] << 8) | ((uint32_t)p[6] << 16) | ((uint32_t)p[7] << 24);
    return (uint64_t)lo | ((uint64_t)hi << 32);
}

__device__ __forceinline__ void st_global_64_safe(uint8_t* p, uint64_t v) {
    if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) {
        *reinterpret_cast<uint64_t*>(p) = v;
        return;
    }
    p[0] = (uint8_t)(v >> 0);  p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
    p[4] = (uint8_t)(v >> 32); p[5] = (uint8_t)(v >> 40);
    p[6] = (uint8_t)(v >> 48); p[7] = (uint8_t)(v >> 56);
}

// ----------------------------------------------------------------------------
// Direct Shared-Address Loads & Stores (uint32_t saddr from __cvta_generic_to_shared)
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint16_t ptx_lds_u16(uint32_t saddr) {
    uint16_t v;
    asm("ld.shared.u16 %0, [%1];\n" : "=h"(v) : "r"(saddr));
    return v;
}

__device__ __forceinline__ uint32_t ptx_lds_u32(uint32_t saddr) {
    uint32_t v;
    asm("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(saddr));
    return v;
}

__device__ __forceinline__ void ptx_lds_v4_u32(
    uint32_t saddr, uint32_t& v0, uint32_t& v1, uint32_t& v2, uint32_t& v3
) {
    asm("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3) : "r"(saddr));
}

__device__ __forceinline__ void ptx_lds_v4_f32(
    uint32_t saddr, float& v0, float& v1, float& v2, float& v3
) {
    asm("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];\n"
        : "=f"(v0), "=f"(v1), "=f"(v2), "=f"(v3) : "r"(saddr));
}

__device__ __forceinline__ void ptx_sts_u16(uint32_t saddr, uint16_t v) {
    asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(saddr), "h"(v) : "memory");
}

__device__ __forceinline__ void ptx_sts_u32(uint32_t saddr, uint32_t v) {
    asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(saddr), "r"(v) : "memory");
}

__device__ __forceinline__ void ptx_sts_f32(uint32_t saddr, float v) {
    asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(saddr), "f"(v) : "memory");
}

__device__ __forceinline__ void ptx_sts_v2_u32(uint32_t saddr, uint32_t v0, uint32_t v1) {
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" :: "r"(saddr), "r"(v0), "r"(v1) : "memory");
}

__device__ __forceinline__ void ptx_sts_v4_u32(
    uint32_t saddr, uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3
) {
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n"
                 :: "r"(saddr), "r"(v0), "r"(v1), "r"(v2), "r"(v3) : "memory");
}

// ----------------------------------------------------------------------------
// Async Global -> Shared Copies (cp.async / LDGSTS) & L2 Prefetch (UBLKPF)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void ptx_cp_async_cg_16(void* smem_dst, const void* gmem_src) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_src) : "memory");
}

__device__ __forceinline__ void ptx_cp_async_cg_16_pred(void* smem_dst, const void* gmem_src, int src_bytes) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void ptx_cp_async_ca_16(void* smem_dst, const void* gmem_src) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_src) : "memory");
}

__device__ __forceinline__ void ptx_cp_async_ca_8(void* smem_dst, const void* gmem_src) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(saddr), "l"(gmem_src) : "memory");
}

__device__ __forceinline__ void ptx_cp_async_ca_4(void* smem_dst, const void* gmem_src) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(saddr), "l"(gmem_src) : "memory");
}

__device__ __forceinline__ void ptx_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N_WAIT>
__device__ __forceinline__ void ptx_cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}

__device__ __forceinline__ void ptx_cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void ptx_prefetch_l2_bulk(const void* ptr, uint32_t nbytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(ptr), "r"(nbytes));
}

__device__ __forceinline__ void ptx_prefetch_l2_persist(const void* ptr) {
    asm volatile("prefetch.global.L2::evict_last [%0];\n" :: "l"(ptr));
}

// ----------------------------------------------------------------------------
// Hardware Global Reductions (REDG & TMA UBLKRED)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void red_global_add_f32(float* ptr, float val) {
    asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(ptr), "f"(val) : "memory");
}

__device__ __forceinline__ void red_global_add_f32x4(float* ptr, float a, float b, float c, float d) {
    asm volatile(
        "red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n"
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

__device__ __forceinline__ void tma_reduce_add_f32_cta(float* gmem_dst, float* smem_src, uint32_t nbytes) {
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_src));
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile(
            "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;\n"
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
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    if (threadIdx.x == 0 && nbytes > 0u) {
        uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_src));
        asm volatile(
            "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;\n"
            "cp.async.bulk.commit_group;\n"
            "cp.async.bulk.wait_group.sync_restrict::proxy::async 0;\n"
            :: "l"(gmem_dst), "r"(saddr), "r"(nbytes) : "memory"
        );
    }
    __syncthreads();
}
