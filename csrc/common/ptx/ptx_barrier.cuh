#pragma once
// Shared SM121A (Blackwell GB10) mbarrier, named CTA barriers, async/cluster fences,
// warp-specialization register reallocation, and compile-time unroll utilities.

#include <stdint.h>
#include "common/ptx/cluster/cluster_dsmem.cuh"

// ----------------------------------------------------------------------------
// Compile-Time Static Loop & SMEM Pointer / Epoch / Scheduler Hints
// ----------------------------------------------------------------------------

template <int I>
struct PtxIntConst {
    static constexpr int value = I;
};

template <int N, int I = 0, typename Fn>
__device__ __forceinline__ void ptx_static_for(Fn&& fn) {
    if constexpr (I < N) {
        fn(PtxIntConst<I>{});
        ptx_static_for<N, I + 1>(fn);
    }
}

__device__ __forceinline__ uint32_t ptx_smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint32_t ptx_smem_epoch_u32(uint32_t saddr) {
    asm volatile("// smem_epoch" : "+r"(saddr) :: "memory");
    return saddr;
}

__device__ __forceinline__ void ptx_compiler_barrier() {
    asm volatile("// compiler_barrier" ::: "memory");
}

__device__ __forceinline__ void ptx_pragma_mma_throughput() {
    asm volatile(".pragma \"mma_throughput\";\n" ::: "memory");
}

template <int NREGS>
__device__ __forceinline__ void ptx_setmaxnreg_dec() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(NREGS) : "memory");
}

template <int NREGS>
__device__ __forceinline__ void ptx_setmaxnreg_inc() {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(NREGS) : "memory");
}

// ----------------------------------------------------------------------------
// Named Hardware CTA Barriers, Uniform Warp Election & Programmatic Dependent Launch (PDL)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void ptx_bar_warp_sync() {
    asm volatile("bar.warp.sync 0xffffffff;\n" ::: "memory");
}

__device__ __forceinline__ bool ptx_elect_sync() {
    uint32_t pred = 0u;
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  elect.sync _|p, 0xffffffff;\n"
        "  selp.u32 %0, 1, 0, p;\n"
        "}\n"
        : "=r"(pred)
    );
    return pred != 0u;
}

__device__ __forceinline__ void ptx_pdl_launch_dependents() {
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}

__device__ __forceinline__ void ptx_pdl_wait() {
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
}

__device__ __forceinline__ void ptx_bar_sync(int bar_id, int nthreads) {
    if (__builtin_constant_p(bar_id)) {
        switch (bar_id) {
            case 0:  asm volatile("barrier.sync 0, %0;\n"  :: "r"(nthreads) : "memory"); return;
            case 1:  asm volatile("barrier.sync 1, %0;\n"  :: "r"(nthreads) : "memory"); return;
            case 2:  asm volatile("barrier.sync 2, %0;\n"  :: "r"(nthreads) : "memory"); return;
            case 3:  asm volatile("barrier.sync 3, %0;\n"  :: "r"(nthreads) : "memory"); return;
            case 4:  asm volatile("barrier.sync 4, %0;\n"  :: "r"(nthreads) : "memory"); return;
            case 5:  asm volatile("barrier.sync 5, %0;\n"  :: "r"(nthreads) : "memory"); return;
            case 6:  asm volatile("barrier.sync 6, %0;\n"  :: "r"(nthreads) : "memory"); return;
            case 7:  asm volatile("barrier.sync 7, %0;\n"  :: "r"(nthreads) : "memory"); return;
            case 8:  asm volatile("barrier.sync 8, %0;\n"  :: "r"(nthreads) : "memory"); return;
            case 9:  asm volatile("barrier.sync 9, %0;\n"  :: "r"(nthreads) : "memory"); return;
            case 10: asm volatile("barrier.sync 10, %0;\n" :: "r"(nthreads) : "memory"); return;
            case 11: asm volatile("barrier.sync 11, %0;\n" :: "r"(nthreads) : "memory"); return;
            case 12: asm volatile("barrier.sync 12, %0;\n" :: "r"(nthreads) : "memory"); return;
            case 13: asm volatile("barrier.sync 13, %0;\n" :: "r"(nthreads) : "memory"); return;
            case 14: asm volatile("barrier.sync 14, %0;\n" :: "r"(nthreads) : "memory"); return;
            case 15: asm volatile("barrier.sync 15, %0;\n" :: "r"(nthreads) : "memory"); return;
            default: asm volatile("barrier.sync %0, %1;\n" :: "r"(bar_id), "r"(nthreads) : "memory"); return;
        }
    }
    // Single-asm single-entry/single-exit uniform-branch dispatch over immediate barrier IDs 0..5:
    // avoids PTX .aligned subset UB, drops ptxas barrier allocation from 16 to <= 6,
    // and avoids CFG splitting / BSSY convergence registers (strict 0 B spills on sm_121a).
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.eq.s32 p, %0, 1; @p bra.uni L_BS1_%=;\n"
        "  setp.eq.s32 p, %0, 2; @p bra.uni L_BS2_%=;\n"
        "  setp.eq.s32 p, %0, 3; @p bra.uni L_BS3_%=;\n"
        "  setp.eq.s32 p, %0, 4; @p bra.uni L_BS4_%=;\n"
        "  setp.eq.s32 p, %0, 5; @p bra.uni L_BS5_%=;\n"
        "  barrier.sync 0, %1; bra.uni L_BSE_%=;\n"
        "L_BS1_%=: barrier.sync 1, %1; bra.uni L_BSE_%=;\n"
        "L_BS2_%=: barrier.sync 2, %1; bra.uni L_BSE_%=;\n"
        "L_BS3_%=: barrier.sync 3, %1; bra.uni L_BSE_%=;\n"
        "L_BS4_%=: barrier.sync 4, %1; bra.uni L_BSE_%=;\n"
        "L_BS5_%=: barrier.sync 5, %1;\n"
        "L_BSE_%=:\n"
        "}\n"
        :: "r"(bar_id), "r"(nthreads) : "memory"
    );
}

__device__ __forceinline__ void ptx_bar_arrive(int bar_id, int nthreads) {
    if (__builtin_constant_p(bar_id)) {
        switch (bar_id) {
            case 0:  asm volatile("barrier.arrive 0, %0;\n"  :: "r"(nthreads) : "memory"); return;
            case 1:  asm volatile("barrier.arrive 1, %0;\n"  :: "r"(nthreads) : "memory"); return;
            case 2:  asm volatile("barrier.arrive 2, %0;\n"  :: "r"(nthreads) : "memory"); return;
            case 3:  asm volatile("barrier.arrive 3, %0;\n"  :: "r"(nthreads) : "memory"); return;
            case 4:  asm volatile("barrier.arrive 4, %0;\n"  :: "r"(nthreads) : "memory"); return;
            case 5:  asm volatile("barrier.arrive 5, %0;\n"  :: "r"(nthreads) : "memory"); return;
            case 6:  asm volatile("barrier.arrive 6, %0;\n"  :: "r"(nthreads) : "memory"); return;
            case 7:  asm volatile("barrier.arrive 7, %0;\n"  :: "r"(nthreads) : "memory"); return;
            case 8:  asm volatile("barrier.arrive 8, %0;\n"  :: "r"(nthreads) : "memory"); return;
            case 9:  asm volatile("barrier.arrive 9, %0;\n"  :: "r"(nthreads) : "memory"); return;
            case 10: asm volatile("barrier.arrive 10, %0;\n" :: "r"(nthreads) : "memory"); return;
            case 11: asm volatile("barrier.arrive 11, %0;\n" :: "r"(nthreads) : "memory"); return;
            case 12: asm volatile("barrier.arrive 12, %0;\n" :: "r"(nthreads) : "memory"); return;
            case 13: asm volatile("barrier.arrive 13, %0;\n" :: "r"(nthreads) : "memory"); return;
            case 14: asm volatile("barrier.arrive 14, %0;\n" :: "r"(nthreads) : "memory"); return;
            case 15: asm volatile("barrier.arrive 15, %0;\n" :: "r"(nthreads) : "memory"); return;
            default: asm volatile("barrier.arrive %0, %1;\n" :: "r"(bar_id), "r"(nthreads) : "memory"); return;
        }
    }
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.eq.s32 p, %0, 1; @p bra.uni L_BA1_%=;\n"
        "  setp.eq.s32 p, %0, 2; @p bra.uni L_BA2_%=;\n"
        "  setp.eq.s32 p, %0, 3; @p bra.uni L_BA3_%=;\n"
        "  setp.eq.s32 p, %0, 4; @p bra.uni L_BA4_%=;\n"
        "  setp.eq.s32 p, %0, 5; @p bra.uni L_BA5_%=;\n"
        "  barrier.arrive 0, %1; bra.uni L_BAE_%=;\n"
        "L_BA1_%=: barrier.arrive 1, %1; bra.uni L_BAE_%=;\n"
        "L_BA2_%=: barrier.arrive 2, %1; bra.uni L_BAE_%=;\n"
        "L_BA3_%=: barrier.arrive 3, %1; bra.uni L_BAE_%=;\n"
        "L_BA4_%=: barrier.arrive 4, %1; bra.uni L_BAE_%=;\n"
        "L_BA5_%=: barrier.arrive 5, %1;\n"
        "L_BAE_%=:\n"
        "}\n"
        :: "r"(bar_id), "r"(nthreads) : "memory"
    );
}

__device__ __forceinline__ bool ptx_bar_cta_red_or_pred(bool cond) {
    uint32_t c = cond ? 1u : 0u;
    uint32_t out = 0u;
    asm volatile(
        "{\n"
        "  .reg .pred p_in, p_out;\n"
        "  setp.ne.u32 p_in, %1, 0;\n"
        "  bar.cta.red.or.pred p_out, 0, p_in;\n"
        "  selp.u32 %0, 1, 0, p_out;\n"
        "}\n"
        : "=r"(out) : "r"(c) : "memory"
    );
    return out != 0u;
}

// ----------------------------------------------------------------------------
// Shared Async Proxy & Cluster Memory Fences (PTX 9.4 Read-Release Included)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void ptx_fence_proxy_async_cta() {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ __forceinline__ void ptx_fence_proxy_async_read_release_cluster() {
    asm volatile("fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster;\n" ::: "memory");
}

__device__ __forceinline__ void ptx_fence_mbarrier_init_cluster() {
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

// ----------------------------------------------------------------------------
// Shared MBarrier Primitives (Relaxed & Release/Acquire CTA Scopes)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void ptx_mbar_init(uint32_t mbar_s, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mbar_s), "r"(count) : "memory");
}

__device__ __forceinline__ void ptx_mbar_arrive(uint32_t mbar_s) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(mbar_s) : "memory");
}

__device__ __forceinline__ void ptx_mbar_arrive_release_cta(uint32_t mbar_s) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(mbar_s) : "memory");
}

__device__ __forceinline__ void ptx_mbar_arrive_expect_tx(uint32_t mbar_s, uint32_t tx_bytes) {
    asm volatile(
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
        :: "r"(mbar_s), "r"(tx_bytes) : "memory"
    );
}

__device__ __forceinline__ void ptx_mbar_arrive_expect_tx_release_cta(uint32_t mbar_s, uint32_t tx_bytes) {
    asm volatile(
        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
        :: "r"(mbar_s), "r"(tx_bytes) : "memory"
    );
}

__device__ __forceinline__ void ptx_mbar_arrive_expect_tx_relaxed_cluster(uint32_t mbar_s, uint32_t tx_bytes) {
    asm volatile(
        "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;\n"
        :: "r"(mbar_s), "r"(tx_bytes) : "memory"
    );
}

__device__ __forceinline__ void ptx_cp_async_mbar_arrive(uint32_t mbar_s) {
    asm volatile("cp.async.mbarrier.arrive.shared::cta.b64 [%0];\n" :: "r"(mbar_s) : "memory");
}

__device__ __forceinline__ void ptx_cp_async_mbar_arrive_noinc(uint32_t mbar_s) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(mbar_s) : "memory");
}

__device__ __forceinline__ void ptx_mbar_wait_parity(uint32_t mbar_s, uint32_t parity) {
    asm volatile(
        "{\n"
        "  .reg .pred p_done;\n"
        "  mbarrier.test_wait.parity.shared::cta.b64 p_done, [%0], %1;\n"
        "  @p_done bra MBAR_DONE_%=;\n"
        "MBAR_WAIT_%=:\n"
        "  mbarrier.try_wait.parity.shared::cta.b64 p_done, [%0], %1, 10000000;\n"
        "  @!p_done bra MBAR_WAIT_%=;\n"
        "MBAR_DONE_%=:\n"
        "}\n"
        :: "r"(mbar_s), "r"(parity) : "memory"
    );
}

__device__ __forceinline__ void ptx_mbar_wait_parity_acquire_cta(uint32_t mbar_s, uint32_t parity) {
    asm volatile(
        "{\n"
        "  .reg .pred p_done;\n"
        "  mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 p_done, [%0], %1;\n"
        "  @p_done bra MBAR_DONE_ACQ_%=;\n"
        "MBAR_WAIT_ACQ_%=:\n"
        "  mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p_done, [%0], %1, 10000000;\n"
        "  @!p_done bra MBAR_WAIT_ACQ_%=;\n"
        "MBAR_DONE_ACQ_%=:\n"
        "}\n"
        :: "r"(mbar_s), "r"(parity) : "memory"
    );
}

__device__ __forceinline__ void ptx_mbar_wait_parity_acquire_cluster(uint32_t mbar_s, uint32_t parity) {
    asm volatile(
        "{\n"
        "  .reg .pred p_done;\n"
        "  mbarrier.test_wait.parity.acquire.cluster.shared::cta.b64 p_done, [%0], %1;\n"
        "  @p_done bra MBAR_DONE_ACQ_CL_%=;\n"
        "MBAR_WAIT_ACQ_CL_%=:\n"
        "  mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p_done, [%0], %1, 10000000;\n"
        "  @!p_done bra MBAR_WAIT_ACQ_CL_%=;\n"
        "MBAR_DONE_ACQ_CL_%=:\n"
        "}\n"
        :: "r"(mbar_s), "r"(parity) : "memory"
    );
}
