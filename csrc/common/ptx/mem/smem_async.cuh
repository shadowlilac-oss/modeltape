#pragma once
// Direct SMEM loads/stores, cp.async (LDGSTS), SMEM bulk zero, and L2 cache-control/prefetch primitives.

#include <stdint.h>

// ----------------------------------------------------------------------------
// Direct Shared-Address Loads & Stores (uint32_t saddr from __cvta_generic_to_shared)
// MUST be `asm volatile` so NVCC/LLVM never CSEs/hoists/sinks SMEM loads across mbarrier.wait/arrive!
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint16_t ptx_lds_u16(uint32_t saddr) {
    uint16_t v;
    asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(v) : "r"(saddr));
    return v;
}

__device__ __forceinline__ uint32_t ptx_lds_u32(uint32_t saddr) {
    uint32_t v;
    asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(saddr));
    return v;
}

__device__ __forceinline__ void ptx_lds_v4_u32(
    uint32_t saddr, uint32_t& v0, uint32_t& v1, uint32_t& v2, uint32_t& v3
) {
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3) : "r"(saddr));
}

__device__ __forceinline__ void ptx_lds_v4_f32(
    uint32_t saddr, float& v0, float& v1, float& v2, float& v3
) {
    asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];\n"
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

__device__ __forceinline__ void ptx_cp_async_cg_16_saddr_pred(
    uint32_t saddr, const void* gmem_src, int src_bytes
) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void ptx_cp_async_cg_16_saddr_l2_256b_hint_pred(
    uint32_t saddr, const void* gmem_src, int src_bytes, uint64_t pol
) {
    asm volatile(
        "cp.async.cg.shared::cta.global.L2::cache_hint.L2::256B [%0], [%1], 16, %2, %3;\n"
        :: "r"(saddr), "l"(gmem_src), "r"(src_bytes), "l"(pol) : "memory"
    );
}

__device__ __forceinline__ void ptx_cp_async_cg_16_pred(void* smem_dst, const void* gmem_src, int src_bytes) {
    ptx_cp_async_cg_16_saddr_pred(static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst)), gmem_src, src_bytes);
}

__device__ __forceinline__ void ptx_cp_async_cg_16_l2_256b_hint(
    void* smem_dst, const void* gmem_src, uint64_t pol
) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile(
        "cp.async.cg.shared::cta.global.L2::cache_hint.L2::256B [%0], [%1], 16, %2;\n"
        :: "r"(saddr), "l"(gmem_src), "l"(pol) : "memory"
    );
}

__device__ __forceinline__ void ptx_cp_async_cg_16_l2_256b_hint_pred(
    void* smem_dst, const void* gmem_src, int src_bytes, uint64_t pol
) {
    ptx_cp_async_cg_16_saddr_l2_256b_hint_pred(
        static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst)), gmem_src, src_bytes, pol
    );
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

__device__ __forceinline__ void ptx_cp_async_ca_4_hint(void* smem_dst, const void* gmem_src, uint64_t pol) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile(
        "cp.async.ca.shared::cta.global.L2::cache_hint [%0], [%1], 4, %2;\n"
        :: "r"(saddr), "l"(gmem_src), "l"(pol) : "memory"
    );
}

__device__ __forceinline__ void ptx_cp_async_ca_8_hint(void* smem_dst, const void* gmem_src, uint64_t pol) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile(
        "cp.async.ca.shared::cta.global.L2::cache_hint [%0], [%1], 8, %2;\n"
        :: "r"(saddr), "l"(gmem_src), "l"(pol) : "memory"
    );
}

__device__ __forceinline__ void ptx_cp_async_ca_16_hint(void* smem_dst, const void* gmem_src, uint64_t pol) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile(
        "cp.async.ca.shared::cta.global.L2::cache_hint [%0], [%1], 16, %2;\n"
        :: "r"(saddr), "l"(gmem_src), "l"(pol) : "memory"
    );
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

__device__ __forceinline__ void ptx_discard_l2(const void* ptr) {
    asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(ptr) : "memory");
}

__device__ __forceinline__ void ptx_applypriority_l2_normal(const void* ptr) {
    asm volatile("applypriority.global.L2::evict_normal [%0], 128;\n" :: "l"(ptr) : "memory");
}

__device__ __forceinline__ void ptx_st_bulk_zero(uint32_t saddr, uint32_t nbytes) {
    asm volatile("st.bulk.weak.shared::cta [%0], %1, 0;\n" :: "r"(saddr), "r"(nbytes) : "memory");
}

__device__ __forceinline__ void ptx_prefetch_l2_bulk(const void* ptr, uint32_t nbytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(ptr), "r"(nbytes));
}

__device__ __forceinline__ void ptx_prefetch_l2_persist(const void* ptr) {
    asm volatile("prefetch.global.L2::evict_last [%0];\n" :: "l"(ptr));
}
