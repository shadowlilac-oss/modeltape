#pragma once
// Reusable SM121A (Blackwell GB10) Multicast Hardware Cluster Launch Control (CLC) primitives:
// - clusterlaunchcontrol.try_cancel...multicast::cluster::all (native UGETNEXTWORKID.BROADCAST)
// - clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 multi-dimensional cancel decode

#include <stdint.h>

__device__ __forceinline__ void ptx_clc_try_cancel_multicast_all(uint32_t resp_s, uint32_t mbar_s) {
    asm volatile(
        "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes"
        ".multicast::cluster::all.b128 [%0], [%1];\n"
        :: "r"(resp_s), "r"(mbar_s) : "memory"
    );
}

__device__ __forceinline__ bool ptx_clc_query_ctaid_v4(
    uint32_t resp_s, int32_t& ctaid_x, int32_t& ctaid_y, int32_t& ctaid_z
) {
    uint32_t ok_u = 0u;
    int32_t cx = 0;
    int32_t cy = 0;
    int32_t cz = 0;
    asm volatile(
        "{\n"
        "  .reg .b32 r0, r1, r2, r3;\n"
        "  .reg .b128 resp;\n"
        "  .reg .pred p_ok;\n"
        "  ld.shared.v4.b32 {r0, r1, r2, r3}, [%4];\n"
        "  mov.b128 resp, {r0, r1, r2, r3};\n"
        "  clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p_ok, resp;\n"
        "  selp.u32 %0, 1, 0, p_ok;\n"
        "  mov.s32 %1, 0;\n"
        "  mov.s32 %2, 0;\n"
        "  mov.s32 %3, 0;\n"
        "  @p_ok clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {%1, %2, %3, _}, resp;\n"
        "}\n"
        : "=r"(ok_u), "=r"(cx), "=r"(cy), "=r"(cz) : "r"(resp_s) : "memory"
    );
    ctaid_x = cx;
    ctaid_y = cy;
    ctaid_z = cz;
    return ok_u != 0u;
}
