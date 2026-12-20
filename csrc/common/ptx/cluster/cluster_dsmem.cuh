#pragma once
// Reusable SM121A (Blackwell GB10) Cluster & Distributed Shared Memory (DSMEM) PTX 9.5 primitives:
// - Cluster rank/grid special registers (%cluster_ctarank, %cluster_nctarank, %is_explicit_cluster, %clusterid)
// - Hardware cluster barriers (barrier.cluster.{arrive,wait}) & cluster/proxy fences
// - DSMEM address mapping (mapa.shared::cluster.u32 / getctarank), synchronous loads/stores
// - Native async DSMEM STAS.128 (st.async.weak.shared::cluster) & REDAS.ADD (red.async.relaxed.cluster)
// - Cluster-scoped local & remote mbarrier arrive / expect_tx primitives
// NOTE (SM121A Bible §2.5 / §3.2): Never use TMA .shared::cluster.global on sm_12x; always pair
// .shared::cta TMA loads with explicit DSMEM mapa + STAS.128 / ld.shared::cluster peer exchange.

#include <stdint.h>

// ----------------------------------------------------------------------------
// Cluster Rank & Grid Special Registers
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint32_t ptx_cluster_ctarank() {
    uint32_t r;
    asm("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
    return r;
}

__device__ __forceinline__ uint32_t ptx_cluster_nctarank() {
    uint32_t n;
    asm("mov.u32 %0, %%cluster_nctarank;\n" : "=r"(n));
    return n;
}

__device__ __forceinline__ bool ptx_is_explicit_cluster() {
    uint32_t out = 0u;
    asm(
        "{\n"
        "  .reg .pred p;\n"
        "  mov.pred p, %%is_explicit_cluster;\n"
        "  selp.u32 %0, 1, 0, p;\n"
        "}\n"
        : "=r"(out)
    );
    return out != 0u;
}

__device__ __forceinline__ uint32_t ptx_cluster_id_x() {
    uint32_t cid;
    asm("mov.u32 %0, %%clusterid.x;\n" : "=r"(cid));
    return cid;
}

__device__ __forceinline__ uint32_t ptx_cluster_ncluster_x() {
    uint32_t ncid;
    asm("mov.u32 %0, %%nclusterid.x;\n" : "=r"(ncid));
    return ncid;
}

__device__ __forceinline__ uint32_t ptx_cluster_ctaid_x() {
    uint32_t cx;
    asm("mov.u32 %0, %%cluster_ctaid.x;\n" : "=r"(cx));
    return cx;
}

__device__ __forceinline__ uint32_t ptx_cluster_nctaid_x() {
    uint32_t ncx;
    asm("mov.u32 %0, %%cluster_nctaid.x;\n" : "=r"(ncx));
    return ncx;
}

// ----------------------------------------------------------------------------
// Cluster Barriers & Cluster / Async-Proxy Memory Fences
// ----------------------------------------------------------------------------

__device__ __forceinline__ void ptx_barrier_cluster_arrive() {
    asm volatile("barrier.cluster.arrive.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void ptx_barrier_cluster_arrive_relaxed() {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void ptx_barrier_cluster_wait() {
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void ptx_barrier_cluster_sync() {
    ptx_barrier_cluster_arrive();
    ptx_barrier_cluster_wait();
}

__device__ __forceinline__ void ptx_barrier_cluster_sync_relaxed() {
    ptx_barrier_cluster_arrive_relaxed();
    ptx_barrier_cluster_wait();
}

__device__ __forceinline__ void ptx_fence_cluster_acq_rel() {
    asm volatile("fence.acq_rel.cluster;\n" ::: "memory");
}

__device__ __forceinline__ void ptx_fence_proxy_async_acquire_cluster() {
    asm volatile("fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;\n" ::: "memory");
}

__device__ __forceinline__ void ptx_fence_proxy_async_release_cta_cluster() {
    asm volatile("fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;\n" ::: "memory");
}

// ----------------------------------------------------------------------------
// DSMEM Address Translation & Synchronous Cluster Shared Memory Access
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint32_t ptx_mapa_shared_cluster_u32(uint32_t local_saddr, uint32_t target_rank) {
    uint32_t remote_saddr;
    asm("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(remote_saddr) : "r"(local_saddr), "r"(target_rank));
    return remote_saddr;
}

__device__ __forceinline__ uint32_t ptx_getctarank_shared_cluster_u32(uint32_t cluster_saddr) {
    uint32_t rank;
    asm("getctarank.shared::cluster.u32 %0, %1;\n" : "=r"(rank) : "r"(cluster_saddr));
    return rank;
}

__device__ __forceinline__ uint32_t ptx_lds_cluster_u32(uint32_t caddr) {
    uint32_t v;
    asm volatile("ld.shared::cluster.b32 %0, [%1];\n" : "=r"(v) : "r"(caddr));
    return v;
}

__device__ __forceinline__ void ptx_lds_cluster_v4_u32(
    uint32_t caddr, uint32_t& v0, uint32_t& v1, uint32_t& v2, uint32_t& v3
) {
    asm volatile(
        "ld.shared::cluster.v4.b32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3) : "r"(caddr)
    );
}

__device__ __forceinline__ void ptx_sts_cluster_u32(uint32_t caddr, uint32_t v) {
    asm volatile("st.shared::cluster.b32 [%0], %1;\n" :: "r"(caddr), "r"(v) : "memory");
}

__device__ __forceinline__ void ptx_sts_cluster_v4_u32(
    uint32_t caddr, uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3
) {
    asm volatile(
        "st.shared::cluster.v4.b32 [%0], {%1, %2, %3, %4};\n"
        :: "r"(caddr), "r"(v0), "r"(v1), "r"(v2), "r"(v3) : "memory"
    );
}

// ----------------------------------------------------------------------------
// Native Async DSMEM Stores (STAS.32 / STAS.64 / STAS.128) & Reductions (REDAS.ADD)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void ptx_st_async_shared_cluster_u32(
    uint32_t dst_caddr, uint32_t v, uint32_t mbar_caddr
) {
    asm volatile(
        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
        :: "r"(dst_caddr), "r"(v), "r"(mbar_caddr) : "memory"
    );
}

__device__ __forceinline__ void ptx_st_async_shared_cluster_v2_u32(
    uint32_t dst_caddr, uint32_t v0, uint32_t v1, uint32_t mbar_caddr
) {
    asm volatile(
        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];\n"
        :: "r"(dst_caddr), "r"(v0), "r"(v1), "r"(mbar_caddr) : "memory"
    );
}

__device__ __forceinline__ void ptx_st_async_shared_cluster_v4_u32(
    uint32_t dst_caddr, uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3, uint32_t mbar_caddr
) {
    asm volatile(
        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
        :: "r"(dst_caddr), "r"(v0), "r"(v1), "r"(v2), "r"(v3), "r"(mbar_caddr) : "memory"
    );
}

__device__ __forceinline__ void ptx_red_async_add_shared_cluster_u32(
    uint32_t dst_caddr, uint32_t val, uint32_t mbar_caddr
) {
    asm volatile(
        "red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.add.u32 [%0], %1, [%2];\n"
        :: "r"(dst_caddr), "r"(val), "r"(mbar_caddr) : "memory"
    );
}

__device__ __forceinline__ void ptx_red_async_add_shared_cluster_s32(
    uint32_t dst_caddr, int32_t val, uint32_t mbar_caddr
) {
    asm volatile(
        "red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.add.s32 [%0], %1, [%2];\n"
        :: "r"(dst_caddr), "r"(val), "r"(mbar_caddr) : "memory"
    );
}

__device__ __forceinline__ void ptx_red_async_add_shared_cluster_u64(
    uint32_t dst_caddr, uint64_t val, uint32_t mbar_caddr
) {
    asm volatile(
        "red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.add.u64 [%0], %1, [%2];\n"
        :: "r"(dst_caddr), "l"(val), "r"(mbar_caddr) : "memory"
    );
}

// ----------------------------------------------------------------------------
// Cluster-Scoped Local & Remote MBarrier Primitives
// ----------------------------------------------------------------------------

__device__ __forceinline__ void ptx_mbar_expect_tx_relaxed_cluster_cta(uint32_t mbar_s, uint32_t tx_bytes) {
    asm volatile(
        "mbarrier.expect_tx.relaxed.cluster.shared::cta.b64 [%0], %1;\n"
        :: "r"(mbar_s), "r"(tx_bytes) : "memory"
    );
}

__device__ __forceinline__ void ptx_mbar_expect_tx_relaxed_cluster_remote(uint32_t mbar_caddr, uint32_t tx_bytes) {
    asm volatile(
        "mbarrier.expect_tx.relaxed.cluster.shared::cluster.b64 [%0], %1;\n"
        :: "r"(mbar_caddr), "r"(tx_bytes) : "memory"
    );
}

__device__ __forceinline__ void ptx_mbar_arrive_relaxed_cluster_cta(uint32_t mbar_s) {
    asm volatile("mbarrier.arrive.relaxed.cluster.shared::cta.b64 _, [%0];\n" :: "r"(mbar_s) : "memory");
}

__device__ __forceinline__ void ptx_mbar_arrive_release_cluster_cta(uint32_t mbar_s) {
    asm volatile("mbarrier.arrive.release.cluster.shared::cta.b64 _, [%0];\n" :: "r"(mbar_s) : "memory");
}

__device__ __forceinline__ void ptx_mbar_arrive_relaxed_cluster_remote(uint32_t mbar_caddr) {
    asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];\n" :: "r"(mbar_caddr) : "memory");
}

__device__ __forceinline__ void ptx_mbar_arrive_release_cluster_remote(uint32_t mbar_caddr) {
    asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];\n" :: "r"(mbar_caddr) : "memory");
}

__device__ __forceinline__ void ptx_mbar_arrive_relaxed_cluster_remote_cnt(uint32_t mbar_caddr, uint32_t cnt) {
    asm volatile(
        "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0], %1;\n"
        :: "r"(mbar_caddr), "r"(cnt) : "memory"
    );
}

__device__ __forceinline__ void ptx_mbar_arrive_expect_tx_relaxed_cluster_remote(
    uint32_t mbar_caddr, uint32_t tx_bytes
) {
    asm volatile(
        "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;\n"
        :: "r"(mbar_caddr), "r"(tx_bytes) : "memory"
    );
}

__device__ __forceinline__ void ptx_mbar_arrive_expect_tx_release_cluster_remote(
    uint32_t mbar_caddr, uint32_t tx_bytes
) {
    asm volatile(
        "mbarrier.arrive.expect_tx.release.cluster.shared::cluster.b64 _, [%0], %1;\n"
        :: "r"(mbar_caddr), "r"(tx_bytes) : "memory"
    );
}
