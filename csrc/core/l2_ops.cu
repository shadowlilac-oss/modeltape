// SM121A (Blackwell GB10) Hardware L2 Cache Control Utilities:
//   - mt_l2_discard_range / _multi: discard.global.L2 [p], 128 -> CCTL.E.RML2 (zero dirty LPDDR5X writeback!)
//   - mt_l2_demote_range  / _multi: applypriority.global.L2::evict_normal [p], 128 -> CCTL.E.DML2
//   - mt_l2_prefetch_persist_range: prefetch.global.L2::evict_last [p]
// Strictly inward-aligned to 128B cache-line boundaries so adjacent buffers are NEVER touched.
// PDL-aware (griddepcontrol.wait -> cache ops -> griddepcontrol.launch_dependents). 0B spills.
#include <stdint.h>
#include "common/ptx/ptx_barrier.cuh"
#include "common/ptx/ptx_mem.cuh"

template <int OP>
__device__ __forceinline__ void l2_apply_range_128(
    const void* ptr, int64_t nbytes, int64_t& cursor, int64_t stride
) {
    if (ptr == nullptr || nbytes < 128) return;
    uintptr_t raw = reinterpret_cast<uintptr_t>(ptr);
    uintptr_t beg = (raw + 127u) & ~static_cast<uintptr_t>(127u);
    uintptr_t end = (raw + static_cast<uintptr_t>(nbytes)) & ~static_cast<uintptr_t>(127u);
    if (end <= beg) return;
    int64_t n_lines = static_cast<int64_t>((end - beg) >> 7);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(beg);
    int64_t i = cursor;
    for (; i < n_lines; i += stride) {
        if constexpr (OP == 0) {
            ptx_discard_l2(base + (i << 7));
        } else if constexpr (OP == 1) {
            ptx_applypriority_l2_normal(base + (i << 7));
        } else {
            ptx_prefetch_l2_persist(base + (i << 7));
        }
    }
    cursor = i - n_lines;
}

extern "C" __global__ __launch_bounds__(256) void mt_l2_discard_range(
    const void* __restrict__ ptr,
    int64_t nbytes
) {
    int64_t cursor = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    ptx_pdl_wait();
    l2_apply_range_128<0>(ptr, nbytes, cursor, stride);
    ptx_pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(256) void mt_l2_demote_range(
    const void* __restrict__ ptr,
    int64_t nbytes
) {
    int64_t cursor = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    ptx_pdl_wait();
    l2_apply_range_128<1>(ptr, nbytes, cursor, stride);
    ptx_pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(256) void mt_l2_prefetch_persist_range(
    const void* __restrict__ ptr,
    int64_t nbytes
) {
    int64_t cursor = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    ptx_pdl_wait();
    l2_apply_range_128<2>(ptr, nbytes, cursor, stride);
    ptx_pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(256) void mt_l2_discard_multi(
    const void* p0, int64_t n0,
    const void* p1, int64_t n1,
    const void* p2, int64_t n2,
    const void* p3, int64_t n3,
    const void* p4, int64_t n4,
    const void* p5, int64_t n5,
    int count
) {
    int64_t cursor = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    ptx_pdl_wait();
    if (count > 0) l2_apply_range_128<0>(p0, n0, cursor, stride);
    if (count > 1) l2_apply_range_128<0>(p1, n1, cursor, stride);
    if (count > 2) l2_apply_range_128<0>(p2, n2, cursor, stride);
    if (count > 3) l2_apply_range_128<0>(p3, n3, cursor, stride);
    if (count > 4) l2_apply_range_128<0>(p4, n4, cursor, stride);
    if (count > 5) l2_apply_range_128<0>(p5, n5, cursor, stride);
    ptx_pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(256) void mt_l2_demote_multi(
    const void* p0, int64_t n0,
    const void* p1, int64_t n1,
    const void* p2, int64_t n2,
    const void* p3, int64_t n3,
    const void* p4, int64_t n4,
    const void* p5, int64_t n5,
    int count
) {
    int64_t cursor = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    ptx_pdl_wait();
    if (count > 0) l2_apply_range_128<1>(p0, n0, cursor, stride);
    if (count > 1) l2_apply_range_128<1>(p1, n1, cursor, stride);
    if (count > 2) l2_apply_range_128<1>(p2, n2, cursor, stride);
    if (count > 3) l2_apply_range_128<1>(p3, n3, cursor, stride);
    if (count > 4) l2_apply_range_128<1>(p4, n4, cursor, stride);
    if (count > 5) l2_apply_range_128<1>(p5, n5, cursor, stride);
    ptx_pdl_launch_dependents();
}
