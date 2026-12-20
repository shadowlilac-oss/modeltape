// SM121A (Blackwell GB10) PLE (Gemma 4 Per-Layer Embeddings).
// Epilogue-fused 2-stage 128x64x32 HMMA (common/hmma_gemm.cuh) + UBLKPF.L2 + REDG.E.ADD.F32x4 (0 spills).
// g = x @ w_gate^T;  h = gelu(g) * w_ple[tokens];  out = x + h @ w_proj^T
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/hmma_gemm.cuh"
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_quant.cuh"

__device__ __forceinline__ void ple_store_epilogue_pair(
    __nv_bfloat16* g_out, __nv_bfloat16* h_out, const __nv_bfloat16* ep,
    int r, int c0, int T, int D_ple, float g0, float g1, bool vec2_ok
) {
    if (r >= T) return;
    int64_t row_off = static_cast<int64_t>(r) * D_ple;
    if (vec2_ok && c0 + 1 < D_ple) {
        float e0, e1;
        bf16x2_to_f32x2(*reinterpret_cast<const uint32_t*>(ep + c0), e0, e1);
        if (g_out != nullptr) {
            *reinterpret_cast<uint32_t*>(g_out + row_off + c0) = f32x2_to_bf16x2(g0, g1);
        }
        *reinterpret_cast<uint32_t*>(h_out + row_off + c0) =
            f32x2_to_bf16x2(fast_gelu_f32(g0) * e0, fast_gelu_f32(g1) * e1);
    } else {
        if (c0 < D_ple) {
            if (g_out != nullptr) g_out[row_off + c0] = __float2bfloat16(g0);
            h_out[row_off + c0] = __float2bfloat16(fast_gelu_f32(g0) * __bfloat162float(ep[c0]));
        }
        if (c0 + 1 < D_ple) {
            if (g_out != nullptr) g_out[row_off + c0 + 1] = __float2bfloat16(g1);
            h_out[row_off + c0 + 1] = __float2bfloat16(fast_gelu_f32(g1) * __bfloat162float(ep[c0 + 1]));
        }
    }
}

// Epilogue-fused 2-stage 128x64x32 HMMA.16816.F32: computes g = x @ w_gate^T AND h = gelu(g) * w_ple[tokens].
// Grid: (cdiv(D_ple, 64), cdiv(T, 128), 1), Block: (256, 1, 1)
extern "C" __global__ void mt_ple_gate_gemm_fwd(
    const __nv_bfloat16* __restrict__ x,        // [T, D]
    const __nv_bfloat16* __restrict__ w_gate,   // [D_ple, D]
    const int32_t* __restrict__ tokens,         // [T]
    const __nv_bfloat16* __restrict__ w_ple,    // [V, D_ple]
    __nv_bfloat16* __restrict__ g_out,          // [T, D_ple] (saved for bwd, nullable)
    __nv_bfloat16* __restrict__ h_out,          // [T, D_ple]
    int T, int D_ple, int D, int V
) {
    __shared__ __align__(16) __nv_bfloat16 sA[2][128 * 32];
    __shared__ __align__(16) __nv_bfloat16 sB[2][64 * 32];
    __shared__ int32_t s_tok[128];

    int bm = static_cast<int>(blockIdx.y) * 128;
    int bn = static_cast<int>(blockIdx.x) * 64;
    if (bm >= T || bn >= D_ple) return;
    int tid = threadIdx.x;

    if (tid < 128) {
        int r = bm + tid;
        int tok = (r < T) ? tokens[r] : 0;
        if (tok < 0 || tok >= V) tok = 0;
        s_tok[tid] = tok;
        // Hardware TMA L2 prefetch of w_ple rows while Tensor Cores run K-loop.
        if (r < T) {
            int rem_cols = min(64, D_ple - bn);
            int nbytes = rem_cols * 2;
            const __nv_bfloat16* ptr = w_ple + static_cast<int64_t>(tok) * D_ple + bn;
            if (nbytes > 0 && (nbytes & 15) == 0 && ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u)) {
                ptx_prefetch_l2_bulk(ptr, static_cast<uint32_t>(nbytes));
            }
        }
    }
    __syncthreads();

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    hmma_gemm_accum_k_loop<HMMA_MODE_NT, 128, 64, 256>(
        acc, sA[0], sA[1], sB[0], sB[1], x, w_gate, bm, bn, T, D_ple, D, D, D
    );

    bool vec2_ok = ((D_ple & 1) == 0)
        && ((reinterpret_cast<uintptr_t>(w_ple) & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(h_out) & 3u) == 0u)
        && (g_out == nullptr || (reinterpret_cast<uintptr_t>(g_out) & 3u) == 0u);
    int wid = tid >> 5;
    int lane = tid & 31;
    int wr = wid >> 1;
    int wc = wid & 1;
    int grp = lane >> 2;
    int t4 = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int lr0 = wr * 32 + mi * 16 + grp;
        int lr1 = lr0 + 8;
        int r0 = bm + lr0;
        int r1 = bm + lr1;
        const __nv_bfloat16* ep0 = w_ple + static_cast<int64_t>(s_tok[lr0]) * D_ple;
        const __nv_bfloat16* ep1 = w_ple + static_cast<int64_t>(s_tok[lr1]) * D_ple;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c0 = bn + wc * 32 + ni * 8 + (t4 << 1);
            ple_store_epilogue_pair(g_out, h_out, ep0, r0, c0, T, D_ple, acc[mi][ni][0], acc[mi][ni][1], vec2_ok);
            ple_store_epilogue_pair(g_out, h_out, ep1, r1, c0, T, D_ple, acc[mi][ni][2], acc[mi][ni][3], vec2_ok);
        }
    }
}

// PLE Backward Gate + Sparse 128-bit REDG.E.ADD.F32x4 Scatter into dw_ple_f32 (compact unique-token or full [V, D_ple]).
// Grid: (T, 1, 1), blockDim.x = 32 (1 warp per token)
extern "C" __global__ void mt_ple_bwd_gate_scatter(
    const __nv_bfloat16* __restrict__ dh,       // [T, D_ple]
    const __nv_bfloat16* __restrict__ g,        // [T, D_ple]
    const int32_t* __restrict__ tokens,         // [T]
    const __nv_bfloat16* __restrict__ w_ple,    // [V, D_ple]
    __nv_bfloat16* __restrict__ dg_out,         // [T, D_ple]
    float* __restrict__ dw_ple_f32,             // [U_max, D_ple] if slot_of_t != nullptr else [V, D_ple]
    const int32_t* __restrict__ slot_of_t,      // optional [T] compact unique-token slot
    int T, int D_ple, int V
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int lane = threadIdx.x;
    int tok = tokens[t];
    if (tok < 0 || tok >= V) tok = 0;
    int dst_row = (slot_of_t != nullptr) ? slot_of_t[t] : tok;

    if (lane == 0 && t + 4 < T) {
        int ntok = tokens[t + 4];
        if (ntok >= 0 && ntok < V) {
            const __nv_bfloat16* np = w_ple + static_cast<int64_t>(ntok) * D_ple;
            int nb = D_ple * 2;
            if ((nb & 15) == 0 && ((reinterpret_cast<uintptr_t>(np) & 15u) == 0u)) {
                ptx_prefetch_l2_bulk(np, static_cast<uint32_t>(nb));
            }
        }
    }

    const __nv_bfloat16* dht = dh + static_cast<int64_t>(t) * D_ple;
    const __nv_bfloat16* gt  = g  + static_cast<int64_t>(t) * D_ple;
    const __nv_bfloat16* ep  = w_ple + static_cast<int64_t>(tok) * D_ple;
    __nv_bfloat16* dgt       = dg_out + static_cast<int64_t>(t) * D_ple;
    float* dwep              = (dst_row >= 0) ? (dw_ple_f32 + static_cast<int64_t>(dst_row) * D_ple) : nullptr;

    int n_blk = ((D_ple & 15) == 0) ? (D_ple >> 4) : 0;
    bool red_vec_ok = (dwep != nullptr) && ((D_ple & 3) == 0) && ((reinterpret_cast<uintptr_t>(dwep) & 15u) == 0u);
    for (int blk = lane; blk < n_blk; blk += 32) {
        int p0 = blk * 16;
        float dhv[16], gv[16], ev[16], dgv[16], dep[16];
        ptx_load_bf16x16(dht + p0, dhv);
        ptx_load_bf16x16(gt + p0, gv);
        ptx_load_bf16x16(ep + p0, ev);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float act, dact;
            fast_gelu_val_and_bwd_f32(gv[i], act, dact);
            dgv[i] = dhv[i] * ev[i] * dact;
            dep[i] = dhv[i] * act;
        }
        ptx_store_bf16x16(dgt + p0, dgv);
        if (dwep != nullptr) {
            if (red_vec_ok) {
                float* dp = dwep + p0;
                red_global_add_f32x4(dp + 0,  dep[0],  dep[1],  dep[2],  dep[3]);
                red_global_add_f32x4(dp + 4,  dep[4],  dep[5],  dep[6],  dep[7]);
                red_global_add_f32x4(dp + 8,  dep[8],  dep[9],  dep[10], dep[11]);
                red_global_add_f32x4(dp + 12, dep[12], dep[13], dep[14], dep[15]);
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) atomicAdd(&dwep[p0 + i], dep[i]);
            }
        }
    }
    for (int p = (n_blk << 4) + lane; p < D_ple; p += 32) {
        float act, dact;
        fast_gelu_val_and_bwd_f32(__bfloat162float(gt[p]), act, dact);
        float dhv = __bfloat162float(dht[p]);
        float ev = __bfloat162float(ep[p]);
        dgt[p] = __float2bfloat16(dhv * ev * dact);
        if (dwep != nullptr) atomicAdd(&dwep[p], dhv * act);
    }
}
