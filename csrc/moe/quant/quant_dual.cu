// SM121A (Blackwell GB10) Single-Pass Dual BF16 -> NVFP4 Weight Quantizer
// (256-bit LDG.EF + Bank-Conflict-Free 128x136 SMEM + L1::no_allocate STG, Row + Optional Transposed Col)
// & Gather-Col Wgrad Slab Quantizers (0 spills).
#include "moe/moe_common.cuh"

__device__ __forceinline__ u32x4 moe_load_8_bf16_pred(const __nv_bfloat16* src_row, int col, int K_orig) {
    u32x4 v = {0u, 0u, 0u, 0u};
    if (src_row == nullptr) return v;
    if (col + 8 <= K_orig && ((reinterpret_cast<uintptr_t>(src_row + col) & 15u) == 0u)) {
        return ld_global_128_ef(src_row + col);
    }
    if (col < K_orig) {
        uint16_t tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (col + j < K_orig) tmp[j] = *reinterpret_cast<const uint16_t*>(src_row + col + j);
        }
        v.x0 = static_cast<uint32_t>(tmp[0]) | (static_cast<uint32_t>(tmp[1]) << 16);
        v.x1 = static_cast<uint32_t>(tmp[2]) | (static_cast<uint32_t>(tmp[3]) << 16);
        v.x2 = static_cast<uint32_t>(tmp[4]) | (static_cast<uint32_t>(tmp[5]) << 16);
        v.x3 = static_cast<uint32_t>(tmp[6]) | (static_cast<uint32_t>(tmp[7]) << 16);
    }
    return v;
}

// Single-pass Dual BF16 -> NVFP4 Weight Quantizer (fuses w_gate+w_up interleave & zero-padding).
template <bool SPLIT_W1, int ROW_SF_BLK, int COL_SF_BLK>
__device__ __forceinline__ void mt_moe_dual_quant_w_impl(
    uint16_t* sTile,
    const __nv_bfloat16* __restrict__ w_a,
    const __nv_bfloat16* __restrict__ w_b,
    uint8_t* __restrict__ w_row_fp4,
    uint8_t* __restrict__ w_row_sfb,
    uint8_t* __restrict__ w_col_fp4,
    uint8_t* __restrict__ w_col_sfb,
    const float* __restrict__ scale_ptr, int scale_idx,
    int E, int N_orig, int K_orig, int N_pad, int K_pad, int emit_col
) {
    (void)E;
    uint32_t s_base = ptx_smem_u32(sTile);
    int tidx = threadIdx.x;
    int num_nt = N_pad >> 7;
    int num_kt = K_pad >> 7;
    int blk_nk = blockIdx.x;
    int e = blockIdx.y;
    int n_tile = blk_nk / num_kt;
    int k_tile = blk_nk - n_tile * num_kt;
    float inv_outer = scale_ptr[scale_idx];

    int c_off = (tidx & 7) * 16;
    int r0 = tidx >> 3;
    int k_g = k_tile * 128 + c_off;

    // 1. Coalesced 256-bit LDG.EF load of 128x128 BF16 into bank-conflict-free 128x136 sTile
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int r_loc = r0 + it * 32;
        int r_out = n_tile * 128 + r_loc;
        const __nv_bfloat16* src_row = nullptr;
        if constexpr (SPLIT_W1) {
            int i_row = r_out >> 1;
            int is_up = r_out & 1;
            if (i_row < N_orig) {
                src_row = (is_up ? w_b : w_a) + (static_cast<int64_t>(e) * N_orig + i_row) * K_orig;
            }
        } else {
            if (r_out < N_orig) {
                src_row = w_a + (static_cast<int64_t>(e) * N_orig + r_out) * K_orig;
            }
        }
        u32x4 lo = {0u, 0u, 0u, 0u};
        u32x4 hi = {0u, 0u, 0u, 0u};
        if (src_row != nullptr) {
            if (k_g + 16 <= K_orig && ((reinterpret_cast<uintptr_t>(src_row + k_g) & 31u) == 0u)) {
                u32x8 v = ld_global_256_ef(src_row + k_g);
                lo = {v.x0, v.x1, v.x2, v.x3};
                hi = {v.x4, v.x5, v.x6, v.x7};
            } else {
                lo = moe_load_8_bf16_pred(src_row, k_g, K_orig);
                hi = moe_load_8_bf16_pred(src_row, k_g + 8, K_orig);
            }
        }
        uint32_t s_dst = s_base + static_cast<uint32_t>((r_loc * 136 + c_off) * 2);
        ptx_sts_v4_u32(s_dst,       lo.x0, lo.x1, lo.x2, lo.x3);
        ptx_sts_v4_u32(s_dst + 16u, hi.x0, hi.x1, hi.x2, hi.x3);
    }
    __syncthreads();
    uint32_t s_rd = ptx_smem_epoch_u32(s_base);

    // 2. Pass A: Row-wise quantization (2 threads/row x 64 cols)
    int r_a = tidx >> 1;
    int half_k = tidx & 1;
    int r_glob_a = e * N_pad + n_tile * 128 + r_a;
    uint32_t row_s_base = s_rd + static_cast<uint32_t>((r_a * 136 + half_k * 64) * 2);
    uint8_t* fp4_row_dst = w_row_fp4 + static_cast<int64_t>(r_glob_a) * (K_pad >> 1) + k_tile * 64 + half_k * 32;

    if constexpr (ROW_SF_BLK == 16) {
        uint32_t sf_pack = 0u;
        #pragma unroll
        for (int b2 = 0; b2 < 2; ++b2) {
            uint32_t sa0 = row_s_base + static_cast<uint32_t>(b2 * 64);
            uint32_t u[8];
            ptx_lds_v4_u32(sa0,       u[0], u[1], u[2], u[3]);
            ptx_lds_v4_u32(sa0 + 16u, u[4], u[5], u[6], u[7]);
            float f[16];
            #pragma unroll
            for (int i = 0; i < 8; ++i) bf16x2_to_f32x2(u[i], f[2 * i], f[2 * i + 1]);
            uint32_t p0, p1, sf0;
            moe_quant_16_e2m1(f, inv_outer, false, 0u, 0u, 0u, p0, p1, sf0);

            ptx_lds_v4_u32(sa0 + 32u, u[0], u[1], u[2], u[3]);
            ptx_lds_v4_u32(sa0 + 48u, u[4], u[5], u[6], u[7]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) bf16x2_to_f32x2(u[i], f[2 * i], f[2 * i + 1]);
            uint32_t p2, p3, sf1;
            moe_quant_16_e2m1(f, inv_outer, false, 0u, 0u, 0u, p2, p3, sf1);

            st_global_128_na(fp4_row_dst + b2 * 16, p0, p1, p2, p3);
            sf_pack |= (sf0 << (b2 * 16)) | (sf1 << (b2 * 16 + 8));
        }
        int64_t sf_tile = static_cast<int64_t>(e * num_nt + n_tile) * num_kt + k_tile;
        *reinterpret_cast<uint32_t*>(w_row_sfb + sf_tile * 1024 + r_a * 8 + half_k * 4) = sf_pack;
    } else {
        uint32_t sf_pack16 = 0u;
        #pragma unroll
        for (int b32 = 0; b32 < 2; ++b32) {
            uint32_t sa = row_s_base + static_cast<uint32_t>(b32 * 64);
            float f[32];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t u0, u1, u2, u3;
                ptx_lds_v4_u32(sa + static_cast<uint32_t>(c * 16), u0, u1, u2, u3);
                bf16x2_to_f32x2(u0, f[c * 8 + 0], f[c * 8 + 1]);
                bf16x2_to_f32x2(u1, f[c * 8 + 2], f[c * 8 + 3]);
                bf16x2_to_f32x2(u2, f[c * 8 + 4], f[c * 8 + 5]);
                bf16x2_to_f32x2(u3, f[c * 8 + 6], f[c * 8 + 7]);
            }
            uint32_t p0, p1, p2, p3, sfb;
            moe_quant_32_e2m1_dense(f, inv_outer, false, 0u, 0u, 0u, p0, p1, p2, p3, sfb);
            st_global_128_na(fp4_row_dst + b32 * 16, p0, p1, p2, p3);
            sf_pack16 |= (sfb << (b32 * 8));
        }
        int num_kt256 = K_pad >> 8;
        int64_t sf_tile = static_cast<int64_t>(e * num_nt + n_tile) * num_kt256 + (k_tile >> 1);
        int sub_off = (k_tile & 1) * 4 + half_k * 2;
        *reinterpret_cast<uint16_t*>(w_row_sfb + sf_tile * 1024 + r_a * 8 + sub_off) = static_cast<uint16_t>(sf_pack16);
    }

    // 3. Pass B (optional): Transposed col-wise quantization from SAME SMEM tile
    if (emit_col) {
        int c_b = tidx >> 1;
        int half_n_b = tidx & 1;
        int k_glob_b = e * K_pad + k_tile * 128 + c_b;
        constexpr uint32_t RSB = 272u; // 136 * 2B
        uint32_t col_s_base = s_rd + static_cast<uint32_t>((half_n_b * 64 * 136 + c_b) * 2);
        uint8_t* fp4_col_dst = w_col_fp4 + static_cast<int64_t>(k_glob_b) * (N_pad >> 1) + n_tile * 64 + half_n_b * 32;

        if constexpr (COL_SF_BLK == 16) {
            uint32_t sf_pack = 0u;
            #pragma unroll
            for (int b2 = 0; b2 < 2; ++b2) {
                uint32_t cb0 = col_s_base + static_cast<uint32_t>(b2 * 32) * RSB;
                float f[16];
                #pragma unroll
                for (int i = 0; i < 16; ++i) f[i] = ptx_bf16_u16_to_f32(ptx_lds_u16(cb0 + static_cast<uint32_t>(i) * RSB));
                uint32_t p0, p1, sf0;
                moe_quant_16_e2m1(f, inv_outer, false, 0u, 0u, 0u, p0, p1, sf0);

                uint32_t cb1 = cb0 + 16u * RSB;
                #pragma unroll
                for (int i = 0; i < 16; ++i) f[i] = ptx_bf16_u16_to_f32(ptx_lds_u16(cb1 + static_cast<uint32_t>(i) * RSB));
                uint32_t p2, p3, sf1;
                moe_quant_16_e2m1(f, inv_outer, false, 0u, 0u, 0u, p2, p3, sf1);

                st_global_128_na(fp4_col_dst + b2 * 16, p0, p1, p2, p3);
                sf_pack |= (sf0 << (b2 * 16)) | (sf1 << (b2 * 16 + 8));
            }
            int64_t sf_col_tile = static_cast<int64_t>(e * num_kt + k_tile) * num_nt + n_tile;
            *reinterpret_cast<uint32_t*>(w_col_sfb + sf_col_tile * 1024 + c_b * 8 + half_n_b * 4) = sf_pack;
        } else {
            uint32_t sf_pack16 = 0u;
            #pragma unroll
            for (int b32 = 0; b32 < 2; ++b32) {
                uint32_t cb = col_s_base + static_cast<uint32_t>(b32 * 32) * RSB;
                float f[32];
                #pragma unroll
                for (int i = 0; i < 32; ++i) f[i] = ptx_bf16_u16_to_f32(ptx_lds_u16(cb + static_cast<uint32_t>(i) * RSB));
                uint32_t p0, p1, p2, p3, sfb;
                moe_quant_32_e2m1_dense(f, inv_outer, false, 0u, 0u, 0u, p0, p1, p2, p3, sfb);
                st_global_128_na(fp4_col_dst + b32 * 16, p0, p1, p2, p3);
                sf_pack16 |= (sfb << (b32 * 8));
            }
            int num_nt256 = N_pad >> 8;
            int64_t sf_col_tile = static_cast<int64_t>(e * num_kt + k_tile) * num_nt256 + (n_tile >> 1);
            int sub_off = (n_tile & 1) * 4 + half_n_b * 2;
            *reinterpret_cast<uint16_t*>(w_col_sfb + sf_col_tile * 1024 + c_b * 8 + sub_off) = static_cast<uint16_t>(sf_pack16);
        }
    }
}

extern "C" __global__ void mt_moe_dual_quant_w1_d16(
    const __nv_bfloat16* __restrict__ w_gate, const __nv_bfloat16* __restrict__ w_up,
    uint8_t* __restrict__ w_row_fp4, uint8_t* __restrict__ w_row_sfb,
    uint8_t* __restrict__ w_col_fp4, uint8_t* __restrict__ w_col_sfb,
    const float* __restrict__ scale_ptr, int scale_idx,
    int E, int I_orig, int H_orig, int N1_pad, int H_pad, int emit_col
) {
    __shared__ __align__(128) uint16_t sTile[128 * 136];
    mt_moe_dual_quant_w_impl<true, 16, 16>(
        sTile, w_gate, w_up, w_row_fp4, w_row_sfb, w_col_fp4, w_col_sfb,
        scale_ptr, scale_idx, E, I_orig, H_orig, N1_pad, H_pad, emit_col);
}

extern "C" __global__ void mt_moe_dual_quant_w1_d32(
    const __nv_bfloat16* __restrict__ w_gate, const __nv_bfloat16* __restrict__ w_up,
    uint8_t* __restrict__ w_row_fp4, uint8_t* __restrict__ w_row_sfb,
    uint8_t* __restrict__ w_col_fp4, uint8_t* __restrict__ w_col_sfb,
    const float* __restrict__ scale_ptr, int scale_idx,
    int E, int I_orig, int H_orig, int N1_pad, int H_pad, int emit_col
) {
    __shared__ __align__(128) uint16_t sTile[128 * 136];
    mt_moe_dual_quant_w_impl<true, 32, 32>(
        sTile, w_gate, w_up, w_row_fp4, w_row_sfb, w_col_fp4, w_col_sfb,
        scale_ptr, scale_idx, E, I_orig, H_orig, N1_pad, H_pad, emit_col);
}

extern "C" __global__ void mt_moe_dual_quant_w2_d16_16(
    const __nv_bfloat16* __restrict__ w_down,
    uint8_t* __restrict__ w_row_fp4, uint8_t* __restrict__ w_row_sfb,
    uint8_t* __restrict__ w_col_fp4, uint8_t* __restrict__ w_col_sfb,
    const float* __restrict__ scale_ptr, int scale_idx,
    int E, int H_orig, int I_orig, int H_pad, int I_pad, int emit_col
) {
    __shared__ __align__(128) uint16_t sTile[128 * 136];
    mt_moe_dual_quant_w_impl<false, 16, 16>(
        sTile, w_down, nullptr, w_row_fp4, w_row_sfb, w_col_fp4, w_col_sfb,
        scale_ptr, scale_idx, E, H_orig, I_orig, H_pad, I_pad, emit_col);
}

extern "C" __global__ void mt_moe_dual_quant_w2_d32_16(
    const __nv_bfloat16* __restrict__ w_down,
    uint8_t* __restrict__ w_row_fp4, uint8_t* __restrict__ w_row_sfb,
    uint8_t* __restrict__ w_col_fp4, uint8_t* __restrict__ w_col_sfb,
    const float* __restrict__ scale_ptr, int scale_idx,
    int E, int H_orig, int I_orig, int H_pad, int I_pad, int emit_col
) {
    __shared__ __align__(128) uint16_t sTile[128 * 136];
    mt_moe_dual_quant_w_impl<false, 32, 16>(
        sTile, w_down, nullptr, w_row_fp4, w_row_sfb, w_col_fp4, w_col_sfb,
        scale_ptr, scale_idx, E, H_orig, I_orig, H_pad, I_pad, emit_col);
}

extern "C" __global__ void mt_moe_dual_quant_w2_d32_32(
    const __nv_bfloat16* __restrict__ w_down,
    uint8_t* __restrict__ w_row_fp4, uint8_t* __restrict__ w_row_sfb,
    uint8_t* __restrict__ w_col_fp4, uint8_t* __restrict__ w_col_sfb,
    const float* __restrict__ scale_ptr, int scale_idx,
    int E, int H_orig, int I_orig, int H_pad, int I_pad, int emit_col
) {
    __shared__ __align__(128) uint16_t sTile[128 * 136];
    mt_moe_dual_quant_w_impl<false, 32, 32>(
        sTile, w_down, nullptr, w_row_fp4, w_row_sfb, w_col_fp4, w_col_sfb,
        scale_ptr, scale_idx, E, H_orig, I_orig, H_pad, I_pad, emit_col);
}

// Gather + Transpose + Quantize X or dO directly into tile-major Wgrad B-operand slabs (128 or 256 tokens).
template <int K_CHUNK>
__device__ __forceinline__ void mt_moe_gather_col_impl(
    uint16_t* sBuf,
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ slab_tok_start,
    const int32_t* __restrict__ slab_valid,
    const int32_t* __restrict__ plan_meta,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sfb,
    const float* __restrict__ scale_ptr, int scale_idx,
    int H_orig, int H_pad, int use_sr, uint32_t sr_seed
) {
    int total_slabs = plan_meta[(K_CHUNK == 256) ? 1 : 0];
    int slab = blockIdx.x;
    if (slab >= total_slabs) return;

    int h64 = blockIdx.y;
    int tidx = threadIdx.x;
    uint32_t s_base = ptx_smem_u32(sBuf);
    constexpr uint32_t RSB = 144u; // 72 * 2B
    float inv_outer = scale_ptr[scale_idx];

    int tok_start = slab_tok_start[slab];
    int valid_rows = slab_valid[slab];

    int lane8 = tidx & 7;
    int row_w = tidx >> 3;
    int c_off = lane8 * 8;
    int h_glob_load = h64 * 64 + c_off;

    int col_q = tidx >> 2;
    int t_blk = tidx & 3;
    int h_glob_q = h64 * 64 + col_q;
    int h_tile128 = h_glob_q >> 7;
    int h_in128 = h_glob_q & 127;
    int num_h128 = H_pad >> 7;

    constexpr int N_HALVES = (K_CHUNK == 128) ? 1 : 2;
    constexpr int FP4_ROW_BYTES = (K_CHUNK == 128) ? 64 : 128;

    #pragma unroll
    for (int half = 0; half < N_HALVES; ++half) {
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            int r_loc = row_w + w * 32;
            int r_slab = half * 128 + r_loc;
            u32x4 v = {0u, 0u, 0u, 0u};
            if (r_slab < valid_rows) {
                int tok = sorted_tok[tok_start + r_slab];
                v = moe_load_8_bf16_pred(src + static_cast<int64_t>(tok) * H_orig, h_glob_load, H_orig);
            }
            ptx_sts_v4_u32(s_base + static_cast<uint32_t>((r_loc * 72 + c_off) * 2), v.x0, v.x1, v.x2, v.x3);
        }
        __syncthreads();
        uint32_t s_rd = ptx_smem_epoch_u32(s_base);

        uint32_t cb0 = s_rd + static_cast<uint32_t>((t_blk * 32 * 72 + col_q) * 2);
        uint8_t* fp4_dst = out_fp4 + (static_cast<int64_t>(slab) * H_pad + h_glob_q) * FP4_ROW_BYTES + half * 64 + t_blk * 16;
        uint8_t* sfb_base = out_sfb + static_cast<int64_t>(slab * num_h128 + h_tile128) * 1024 + h_in128 * 8;

        if constexpr (K_CHUNK == 128) {
            float f[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) f[i] = ptx_bf16_u16_to_f32(ptx_lds_u16(cb0 + static_cast<uint32_t>(i) * RSB));
            uint32_t p0, p1, sf0;
            moe_quant_16_e2m1(f, inv_outer, use_sr != 0, sr_seed, static_cast<uint32_t>(slab * 8 + t_blk * 2), static_cast<uint32_t>(h_glob_q), p0, p1, sf0);

            uint32_t cb1 = cb0 + 16u * RSB;
            #pragma unroll
            for (int i = 0; i < 16; ++i) f[i] = ptx_bf16_u16_to_f32(ptx_lds_u16(cb1 + static_cast<uint32_t>(i) * RSB));
            uint32_t p2, p3, sf1;
            moe_quant_16_e2m1(f, inv_outer, use_sr != 0, sr_seed, static_cast<uint32_t>(slab * 8 + t_blk * 2 + 1), static_cast<uint32_t>(h_glob_q), p2, p3, sf1);

            st_global_128_na(fp4_dst, p0, p1, p2, p3);
            *reinterpret_cast<uint16_t*>(sfb_base + t_blk * 2) = static_cast<uint16_t>(sf0 | (sf1 << 8));
        } else {
            float f[32];
            #pragma unroll
            for (int i = 0; i < 32; ++i) f[i] = ptx_bf16_u16_to_f32(ptx_lds_u16(cb0 + static_cast<uint32_t>(i) * RSB));
            uint32_t p0, p1, p2, p3, sf32;
            moe_quant_32_e2m1_dense(f, inv_outer, use_sr != 0, sr_seed, static_cast<uint32_t>(slab * 8 + half * 4 + t_blk), static_cast<uint32_t>(h_glob_q), p0, p1, p2, p3, sf32);
            st_global_128_na(fp4_dst, p0, p1, p2, p3);
            sfb_base[half * 4 + t_blk] = static_cast<uint8_t>(sf32);
        }
        if constexpr (N_HALVES == 2) {
            if (half == 0) __syncthreads();
        }
    }
}

extern "C" __global__ void mt_moe_gather_col_128(
    const __nv_bfloat16* __restrict__ src, const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ slab_tok_start, const int32_t* __restrict__ slab_valid,
    const int32_t* __restrict__ plan_meta, uint8_t* __restrict__ out_fp4, uint8_t* __restrict__ out_sfb,
    const float* __restrict__ scale_ptr, int scale_idx, int H_orig, int H_pad, int use_sr, uint32_t sr_seed
) {
    __shared__ __align__(128) uint16_t sBuf[128 * 72];
    mt_moe_gather_col_impl<128>(sBuf, src, sorted_tok, slab_tok_start, slab_valid, plan_meta, out_fp4, out_sfb, scale_ptr, scale_idx, H_orig, H_pad, use_sr, sr_seed);
}

extern "C" __global__ void mt_moe_gather_col_256(
    const __nv_bfloat16* __restrict__ src, const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ slab_tok_start, const int32_t* __restrict__ slab_valid,
    const int32_t* __restrict__ plan_meta, uint8_t* __restrict__ out_fp4, uint8_t* __restrict__ out_sfb,
    const float* __restrict__ scale_ptr, int scale_idx, int H_orig, int H_pad, int use_sr, uint32_t sr_seed
) {
    __shared__ __align__(128) uint16_t sBuf[128 * 72];
    mt_moe_gather_col_impl<256>(sBuf, src, sorted_tok, slab_tok_start, slab_valid, plan_meta, out_fp4, out_sfb, scale_ptr, scale_idx, H_orig, H_pad, use_sr, sr_seed);
}
