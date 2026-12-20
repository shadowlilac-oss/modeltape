 // SM121A (Blackwell GB10) Stage F1: 16K-CTA Parallel WY Prep (GDN & KDA).
 // Computes L2Norm(K) (+ k_rstd), unit lower-triangular inverse T = (I + L)^{-1},
 // W = T @ K_b, U = T @ V_b, and KDA K_dec / G_last.

#include "linear_attn/common/la_types.cuh"
#include "linear_attn/common/la_chunk_io.cuh"
#include "linear_attn/common/la_qk_gate_io.cuh"
#include "linear_attn/common/la_wy_math.cuh"

template <int MODE, int DK_MAX>
__device__ __forceinline__ void chunk_wy_prep_impl(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const void* __restrict__ g_in,
    const void* __restrict__ beta_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const int64_t* __restrict__ chunk_starts,
    const int32_t* __restrict__ chunk_lens,
    void* __restrict__ w_data, uint8_t* __restrict__ w_sc,
    void* __restrict__ u_data, uint8_t* __restrict__ u_sc,
    void* __restrict__ T_data, uint8_t* __restrict__ T_sc,
    void* __restrict__ k_dec_data, uint8_t* __restrict__ k_dec_sc,
    float* __restrict__ g_last_out,
    float* __restrict__ k_rstd_out,
    int H_k, int H_v, int D_k, int D_v,
    int use_qk_l2norm, int use_gate_in_kernel, int use_beta_sigmoid, float beta_scale, int prec, int io_flags
) {
    extern __shared__ uint8_t smem_raw[];
    int ch = blockIdx.x;
    int h_v = blockIdx.y;
    int c_len = chunk_lens[ch];
    if (c_len <= 0) return;

    int G_ratio = H_v / H_k;
    int h_k = h_v / G_ratio;
    int save_rstd = ((h_v % G_ratio) == 0) ? 1 : 0;

    int64_t t_start = chunk_starts[ch];
    int last_r = c_len - 1;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int grp = lane >> 2;
    int t4 = lane & 3;
    int warp_r = wid >> 1;
    int warp_c = wid & 1;
    int r0 = warp_r * 16;
    int i0 = r0 + grp, i1 = r0 + grp + 8;

    constexpr int NK = DK_MAX / 8;
    constexpr int NK_W = NK / 2;
    int nk_base = warp_c * NK_W;

    size_t off = 0;
    __nv_bfloat16* s_K   = reinterpret_cast<__nv_bfloat16*>(smem_raw + off);
    off += 64 * DK_MAX * 2;
    __nv_bfloat16* s_W_sep = nullptr;
    if constexpr (!(MODE == 0 && DK_MAX <= 128)) {
        s_W_sep = reinterpret_cast<__nv_bfloat16*>(smem_raw + off);
        off += 64 * DK_MAX * 2;
    }
    __nv_bfloat16* s_Tbf = reinterpret_cast<__nv_bfloat16*>(smem_raw + off);
    off += 64 * 64 * 2;
    float*         s_A   = reinterpret_cast<float*>(smem_raw + off);
    off += 64 * 64 * 4;
    float*         s_beta= reinterpret_cast<float*>(smem_raw + off);
    off += 64 * 4;
    float*         s_G   = reinterpret_cast<float*>(smem_raw + off);
    __nv_bfloat16* s_W = (MODE == 0 && DK_MAX <= 128) ? reinterpret_cast<__nv_bfloat16*>(s_A) : s_W_sep;

     // 1. Load K (+ L2Norm, saving k_rstd!) & Gate/Beta
    load_qk_l2norm_smem<DK_MAX>(k, s_K, k_rstd_out, t_start, c_len, h_k, H_k, D_k, use_qk_l2norm, 1.0f, save_rstd);
    load_gate_beta_chunk<MODE, DK_MAX>(g_in, beta_in, A_log, dt_bias, s_G, s_beta,
                                       t_start, c_len, h_v, H_v, D_k, use_gate_in_kernel, use_beta_sigmoid, beta_scale, io_flags);
    if constexpr (MODE == 1) {
        if (g_last_out != nullptr) {
            float* gl_dst = g_last_out + ((int64_t)ch * H_v + h_v) * D_k;
            for (int d = tid; d < D_k; d += 256) gl_dst[d] = s_G[kda_g_idx<DK_MAX>(last_r, d)];
        }
    }
    __syncthreads();

     // 2. Compute L_kk -> HMMA Tensor Core T = (I + L)^{-1} into s_Tbf!
    if constexpr (MODE == 0) {
        int max_nb = (warp_r + 1) * 2;
        for (int nb = warp_c; nb < 8; nb += 2) {
            int c0 = nb * 8;
            if (nb < max_nb) {
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                for (int k0 = 0; k0 < DK_MAX; k0 += 16) {
                    uint32_t a0, a1, a2, a3, b0, b1;
                    load_frag_A_nn<DK_MAX>(a0, a1, a2, a3, s_K, r0, k0, lane);
                    load_frag_B_nt<DK_MAX>(b0, b1, s_K, c0, k0, lane);
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
                int j0 = c0 + 2 * t4, j1 = j0 + 1;
                float gi0 = s_G[i0], gi1 = s_G[i1], gj0 = s_G[j0], gj1 = s_G[j1];
                float bi0 = s_beta[i0], bi1 = s_beta[i1];
                s_A[a_idx(i0, j0)] = (i0 > j0 && i0 < c_len) ? (d0 * bi0 * fast_ex2_f32(gi0 - gj0)) : 0.0f;
                s_A[a_idx(i0, j1)] = (i0 > j1 && i0 < c_len) ? (d1 * bi0 * fast_ex2_f32(gi0 - gj1)) : 0.0f;
                s_A[a_idx(i1, j0)] = (i1 > j0 && i1 < c_len) ? (d2 * bi1 * fast_ex2_f32(gi1 - gj0)) : 0.0f;
                s_A[a_idx(i1, j1)] = (i1 > j1 && i1 < c_len) ? (d3 * bi1 * fast_ex2_f32(gi1 - gj1)) : 0.0f;
            } else {
                int j0 = c0 + 2 * t4;
                s_A[a_idx(i0, j0)] = 0.0f;
                s_A[a_idx(i0, j0 + 1)] = 0.0f;
                s_A[a_idx(i1, j0)] = 0.0f;
                s_A[a_idx(i1, j0 + 1)] = 0.0f;
            }
        }
        __syncthreads();
    } else {
        kda_tril_64x64_tc_v2<DK_MAX>(s_K, s_K, s_G, s_beta, s_A, s_W, c_len, D_k, true, (prec >= 1) ? 1 : 0);
    }
    invert_unit_lower_64x64_tc(s_A, s_Tbf);

    if (T_data != nullptr) {
        store_T_compact(s_Tbf, T_data, T_sc, (int64_t)ch * H_v + h_v);
    }

     // 3. Build K_b into s_W; for KDA also build K_dec in-place in s_K & store k_dec_out!
    for (int idx = tid; idx < 64 * DK_MAX; idx += 256) {
        int r = idx / DK_MAX;
        int d = idx - r * DK_MAX;
        float val = 0.0f;
        float k_dec_v = 0.0f;
        if (r < c_len && d < D_k) {
            float kv = __bfloat162float(s_K[swz_idx<DK_MAX>(r, d)]);
            float gv = (MODE == 0) ? s_G[r] : s_G[kda_g_idx<DK_MAX>(r, d)];
            val = kv * s_beta[r] * fast_ex2_f32(gv);
            if constexpr (MODE == 1) {
                k_dec_v = kv * fast_ex2_f32(s_G[kda_g_idx<DK_MAX>(last_r, d)] - gv);
            }
        }
        s_W[swz_idx<DK_MAX>(r, d)] = __float2bfloat16(val);
        if constexpr (MODE == 1) {
            s_K[swz_idx<DK_MAX>(r, d)] = __float2bfloat16(k_dec_v);
        }
    }
    __syncthreads();
    if constexpr (MODE == 1) {
        if (k_dec_data != nullptr) {
            store_chunk_compact<DK_MAX>(s_K, k_dec_data, k_dec_sc, t_start, c_len, h_v, H_v, D_k, 0);
            __syncthreads();
        }
    }

     // Compute W = T @ K_b -> overwrite s_K -> compact store to w_data/w_sc!
    #pragma unroll
    for (int lk = 0; lk < NK_W; ++lk) {
        int nk = nk_base + lk;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int k0 = 0; k0 <= r0; k0 += 16) {
            uint32_t a0, a1, a2, a3, b0, b1;
            load_frag_A_nn<64>(a0, a1, a2, a3, s_Tbf, r0, k0, lane);
            load_frag_B_nn<DK_MAX>(b0, b1, s_W, k0, nk * 8, lane);
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        int c0 = nk * 8 + 2 * t4;
        *reinterpret_cast<uint32_t*>(s_K + swz_idx<DK_MAX>(i0, c0)) = f32x2_to_bf16x2(d0, d1);
        *reinterpret_cast<uint32_t*>(s_K + swz_idx<DK_MAX>(i1, c0)) = f32x2_to_bf16x2(d2, d3);
    }
    __syncthreads();
    store_chunk_compact<DK_MAX>(s_K, w_data, w_sc, t_start, c_len, h_v, H_v, D_k, 0);
    __syncthreads();

     // 4. Loop D_v in tiles of BV=64 (reusing dead s_A as s_Vb + s_U): U = T @ V_b!
    __nv_bfloat16* s_Vb = reinterpret_cast<__nv_bfloat16*>(s_A);
    __nv_bfloat16* s_Uo = s_Vb + 64 * 64;
    for (int v_off = 0; v_off < D_v; v_off += 64) {
        load_v_chunk_smem<64>(v, s_Vb, t_start, c_len, h_v, H_v, D_v, v_off, s_beta);
        __syncthreads();
        #pragma unroll
        for (int li = 0; li < 4; ++li) {
            int ni = warp_c * 4 + li;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int k0 = 0; k0 <= r0; k0 += 16) {
                uint32_t a0, a1, a2, a3, b0, b1;
                load_frag_A_nn<64>(a0, a1, a2, a3, s_Tbf, r0, k0, lane);
                load_frag_B_nn<64>(b0, b1, s_Vb, k0, ni * 8, lane);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            int c0 = ni * 8 + 2 * t4;
            *reinterpret_cast<uint32_t*>(s_Uo + swz_idx<64>(i0, c0)) = f32x2_to_bf16x2(d0, d1);
            *reinterpret_cast<uint32_t*>(s_Uo + swz_idx<64>(i1, c0)) = f32x2_to_bf16x2(d2, d3);
        }
        __syncthreads();
        store_chunk_compact<64>(s_Uo, u_data, u_sc, t_start, c_len, h_v, H_v, D_v, v_off);
        __syncthreads();
    }
}

#define DEF_WY_PREP(NAME, MODE, DK) \
extern "C" __global__ void NAME( \
    const __nv_bfloat16* k, const __nv_bfloat16* v, const void* g_in, const void* beta_in, \
    const float* A_log, const float* dt_bias, const int64_t* cs, const int32_t* cl, \
    void* w_d, uint8_t* w_s, void* u_d, uint8_t* u_s, void* T_d, uint8_t* T_s, \
    void* kd_d, uint8_t* kd_s, float* gl_out, float* k_rstd_out, \
    int H_k, int H_v, int D_k, int D_v, int l2n, int gk, int bsig, float bsc, int prec, int iof \
) { \
    chunk_wy_prep_impl<MODE, DK>(k,v,g_in,beta_in,A_log,dt_bias,cs,cl,w_d,w_s,u_d,u_s,T_d,T_s,kd_d,kd_s,gl_out,k_rstd_out,H_k,H_v,D_k,D_v,l2n,gk,bsig,bsc,prec,iof); \
}

DEF_WY_PREP(gdn_wy_prep_dk64,   0,  64)
DEF_WY_PREP(gdn_wy_prep_dk128,  0, 128)
DEF_WY_PREP(gdn_wy_prep_dk256,  0, 256)
DEF_WY_PREP(kda_wy_prep_dk64,   1,  64)
DEF_WY_PREP(kda_wy_prep_dk128,  1, 128)
