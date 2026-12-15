#pragma once
// Shared SM121A (Blackwell GB10) mbarrier, named CTA barriers, async/cluster fences,
// warp-specialization register reallocation, and compile-time unroll utilities.

#include <stdint.h>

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
// Named Hardware CTA Barriers (Warpgroup Ping-Pong / Producer-Consumer)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void ptx_bar_sync(int bar_id, int nthreads) {
    asm volatile("bar.sync %0, %1;\n" :: "r"(bar_id), "r"(nthreads) : "memory");
}

__device__ __forceinline__ void ptx_bar_arrive(int bar_id, int nthreads) {
    asm volatile("bar.arrive %0, %1;\n" :: "r"(bar_id), "r"(nthreads) : "memory");
}

// ----------------------------------------------------------------------------
// Shared Async Proxy & Cluster Memory Fences
// ----------------------------------------------------------------------------

__device__ __forceinline__ void ptx_fence_proxy_async_cta() {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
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

__device__ __forceinline__ void ptx_mbar_wait_parity(uint32_t mbar_s, uint32_t parity) {
    asm volatile(
        "{\n"
        "  .reg .pred p_done;\n"
        "MBAR_WAIT_%=:\n"
        "  mbarrier.try_wait.parity.shared::cta.b64 p_done, [%0], %1;\n"
        "  @!p_done bra MBAR_WAIT_%=;\n"
        "}\n"
        :: "r"(mbar_s), "r"(parity) : "memory"
    );
}

__device__ __forceinline__ void ptx_mbar_wait_parity_acquire_cta(uint32_t mbar_s, uint32_t parity) {
    asm volatile(
        "{\n"
        "  .reg .pred p_done;\n"
        "MBAR_WAIT_ACQ_%=:\n"
        "  mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p_done, [%0], %1;\n"
        "  @!p_done bra MBAR_WAIT_ACQ_%=;\n"
        "}\n"
        :: "r"(mbar_s), "r"(parity) : "memory"
    );
}
