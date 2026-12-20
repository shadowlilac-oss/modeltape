#pragma once
// Shared SM121A (Blackwell GB10) 2D TMA, 1D Bulk OOB Async Copy, L2 Cache Policy,
// and Hardware Cluster Launch Control (CLC / UGETNEXTWORKID.SELFCAST) primitives.

#include <stdint.h>
#include "common/ptx/cluster/cluster_clc.cuh"

struct __align__(64) PtxTensorMap {
    uint64_t opaque[16];
};

// ----------------------------------------------------------------------------
// L2 Fractional Cache Hint Policies & TensorMap Prefetch
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint64_t ptx_createpolicy_l2_evict_last() {
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ uint64_t ptx_createpolicy_l2_evict_first() {
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ void ptx_prefetch_tensormap(const void* tmap_ptr) {
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(tmap_ptr));
}

// ----------------------------------------------------------------------------
// 2D TMA Tensor Load/Store (UTMALDG.2D / UTMASTG.2D) & 1D Bulk OOB Copy
// ----------------------------------------------------------------------------

__device__ __forceinline__ void ptx_tma_load_2d_hint(
    uint32_t smem_dst, const void* tmap_ptr, int32_t c0, int32_t c1,
    uint32_t mbar_s, uint64_t l2_policy
) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {%2, %3}], [%4], %5;\n"
        :: "r"(smem_dst), "l"(tmap_ptr), "r"(c0), "r"(c1), "r"(mbar_s), "l"(l2_policy)
        : "memory"
    );
}

__device__ __forceinline__ void ptx_tma_store_2d_hint(
    const void* tmap_ptr, int32_t c0, int32_t c1, uint32_t smem_src, uint64_t l2_policy
) {
    asm volatile(
        "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint "
        "[%0, {%1, %2}], [%3], %4;\n"
        :: "l"(tmap_ptr), "r"(c0), "r"(c1), "r"(smem_src), "l"(l2_policy)
        : "memory"
    );
}

// Hardware 2D TMA Atomic Reduce-Add (UTMAREDG.2D.ADD): requires typed TensorMap (e.g. BF16/F32).
__device__ __forceinline__ void ptx_tma_reduce_2d_add_hint(
    const void* tmap_ptr, int32_t c0, int32_t c1, uint32_t smem_src, uint64_t l2_policy
) {
    asm volatile(
        "cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group.L2::cache_hint "
        "[%0, {%1, %2}], [%3], %4;\n"
        :: "l"(tmap_ptr), "r"(c0), "r"(c1), "r"(smem_src), "l"(l2_policy)
        : "memory"
    );
}

// Hardware 2D TMA 4-Row Gather (UTMALDG.2D.GATHER4, SM121A native with .shared::cta).
__device__ __forceinline__ void ptx_tma_gather4_2d_hint(
    uint32_t smem_dst, const void* tmap_ptr,
    int32_t col, int32_t r0, int32_t r1, int32_t r2, int32_t r3,
    uint32_t mbar_s, uint64_t l2_policy
) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;\n"
        :: "r"(smem_dst), "l"(tmap_ptr), "r"(col), "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(mbar_s), "l"(l2_policy)
        : "memory"
    );
}

// ----------------------------------------------------------------------------
// 3D TMA Tensor Load/Store/Reduce (UTMALDG.3D / UTMASTG.3D / UTMAREDG.3D.ADD)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void ptx_tma_load_3d_hint(
    uint32_t smem_dst, const void* tmap_ptr, int32_t c0, int32_t c1, int32_t c2,
    uint32_t mbar_s, uint64_t l2_policy
) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {%2, %3, %4}], [%5], %6;\n"
        :: "r"(smem_dst), "l"(tmap_ptr), "r"(c0), "r"(c1), "r"(c2), "r"(mbar_s), "l"(l2_policy)
        : "memory"
    );
}

__device__ __forceinline__ void ptx_tma_store_3d_hint(
    const void* tmap_ptr, int32_t c0, int32_t c1, int32_t c2, uint32_t smem_src, uint64_t l2_policy
) {
    asm volatile(
        "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint "
        "[%0, {%1, %2, %3}], [%4], %5;\n"
        :: "l"(tmap_ptr), "r"(c0), "r"(c1), "r"(c2), "r"(smem_src), "l"(l2_policy)
        : "memory"
    );
}

__device__ __forceinline__ void ptx_tma_reduce_3d_add_hint(
    const void* tmap_ptr, int32_t c0, int32_t c1, int32_t c2, uint32_t smem_src, uint64_t l2_policy
) {
    asm volatile(
        "cp.reduce.async.bulk.tensor.3d.global.shared::cta.add.tile.bulk_group.L2::cache_hint "
        "[%0, {%1, %2, %3}], [%4], %5;\n"
        :: "l"(tmap_ptr), "r"(c0), "r"(c1), "r"(c2), "r"(smem_src), "l"(l2_policy)
        : "memory"
    );
}

__device__ __forceinline__ void ptx_tma_bulk_commit() {
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}

template <int N_WAIT>
__device__ __forceinline__ void ptx_tma_bulk_wait_read() {
    asm volatile("cp.async.bulk.wait_group.read %0;\n" :: "n"(N_WAIT) : "memory");
}

template <int N_WAIT>
__device__ __forceinline__ void ptx_tma_bulk_wait_async() {
    asm volatile("cp.async.bulk.wait_group.sync_restrict::proxy::async %0;\n" :: "n"(N_WAIT) : "memory");
}

__device__ __forceinline__ void ptx_cp_async_bulk_g2s_oob_hint(
    uint32_t smem_dst, const void* gmem_src, uint32_t nbytes,
    uint32_t mbar_s, uint64_t l2_policy
) {
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint.ignore_oob "
        "[%0], [%1], %2, 0, 0, [%3], %4;\n"
        :: "r"(smem_dst), "l"(gmem_src), "r"(nbytes), "r"(mbar_s), "l"(l2_policy)
        : "memory"
    );
}

__device__ __forceinline__ void ptx_cp_async_bulk_g2s_oob_hint(
    uint32_t smem_dst, uint64_t gmem_src, uint32_t nbytes,
    uint32_t mbar_s, uint64_t l2_policy
) {
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint.ignore_oob "
        "[%0], [%1], %2, 0, 0, [%3], %4;\n"
        :: "r"(smem_dst), "l"(gmem_src), "r"(nbytes), "r"(mbar_s), "l"(l2_policy)
        : "memory"
    );
}

// ----------------------------------------------------------------------------
// Hardware Cluster Launch Control (CLC / UGETNEXTWORKID.SELFCAST)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void ptx_clc_try_cancel_selfcast(uint32_t resp_s, uint32_t mbar_s) {
    asm volatile(
        "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%0], [%1];\n"
        :: "r"(resp_s), "r"(mbar_s) : "memory"
    );
}

__device__ __forceinline__ bool ptx_clc_query_ctaid_x(uint32_t resp_s, int32_t& ctaid_x) {
    uint32_t ok_u = 0u;
    int32_t cid = 0;
    asm volatile(
        "{\n"
        "  .reg .b32 r0, r1, r2, r3;\n"
        "  .reg .b128 resp;\n"
        "  .reg .pred p_ok;\n"
        "  ld.shared.v4.b32 {r0, r1, r2, r3}, [%2];\n"
        "  mov.b128 resp, {r0, r1, r2, r3};\n"
        "  clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p_ok, resp;\n"
        "  selp.u32 %0, 1, 0, p_ok;\n"
        "  mov.s32 %1, 0;\n"
        "  @p_ok clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %1, resp;\n"
        "}\n"
        : "=r"(ok_u), "=r"(cid) : "r"(resp_s) : "memory"
    );
    ctaid_x = cid;
    return ok_u != 0u;
}
