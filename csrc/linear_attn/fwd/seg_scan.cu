 // SM121A (Blackwell GB10) On-GPU Ragged Chunk Metadata Builder & 2-Level Parallel Segment Prefix Scan.
 // Covers mt_build_chunk_meta_kernel, gdn_seg_M_dk{64,128,256}, ssd_seg_gtot_kernel, linear_seg_combine_kernel.

#include "linear_attn/common/la_types.cuh"
#include "linear_attn/common/la_chunk_io.cuh"
#include "linear_attn/common/la_qk_gate_io.cuh"

 // ============================================================================
 // ON-GPU CUDA-GRAPH-SAFE CHUNK & SEGMENT METADATA BUILDER (RAGGED cu_seqlens)
 // ============================================================================
extern "C" __global__ void mt_build_chunk_meta_kernel(
    const void* __restrict__ cu_in, // [n_docs + 1] (i32 or i64)
    int64_t* __restrict__ cu_i64_out, // [n_docs + 1]
    int32_t* __restrict__ doc_chunk_off_out, // [n_docs + 1]
    int64_t* __restrict__ chunk_starts_out, // [max_chunks]
    int32_t* __restrict__ chunk_lens_out, // [max_chunks]
    int64_t* __restrict__ seg_cu_out, // optional [max_segs + 1]
    int32_t* __restrict__ seg_chunk_off_out, // optional [max_segs]
    int32_t* __restrict__ doc_seg_off_out, // optional [n_docs + 1]
    int n_docs, int max_chunks, int cu_is_i64,
    int max_segs, int p_target, int min_ch_per_seg
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    for (int d = 0; d <= n_docs; ++d) {
        int64_t v = cu_is_i64
            ? reinterpret_cast<const int64_t*>(cu_in)[d]
            : static_cast<int64_t>(reinterpret_cast<const int32_t*>(cu_in)[d]);
        cu_i64_out[d] = v;
    }

    int c_off = 0;
    doc_chunk_off_out[0] = 0;
    for (int d = 0; d < n_docs; ++d) {
        int64_t s = cu_i64_out[d];
        int64_t e = cu_i64_out[d + 1];
        int nc = (e > s) ? (int)((e - s + BT - 1) / BT) : 0;
        for (int c = 0; c < nc; ++c) {
            int64_t cs = s + (int64_t)c * BT;
            if (c_off + c < max_chunks) {
                chunk_starts_out[c_off + c] = cs;
                chunk_lens_out[c_off + c] = (int)min((int64_t)BT, e - cs);
            }
        }
        c_off += nc;
        doc_chunk_off_out[d + 1] = c_off;
    }
    for (int c = c_off; c < max_chunks; ++c) {
        chunk_starts_out[c] = 0;
        chunk_lens_out[c] = 0;
    }

    if (max_segs > 0 && seg_cu_out != nullptr && seg_chunk_off_out != nullptr && doc_seg_off_out != nullptr) {
        int s_off = 0;
        seg_cu_out[0] = cu_i64_out[0];
        doc_seg_off_out[0] = 0;
        for (int d = 0; d < n_docs; ++d) {
            int64_t s = cu_i64_out[d];
            int64_t e = cu_i64_out[d + 1];
            int c_base = doc_chunk_off_out[d];
            int nc = doc_chunk_off_out[d + 1] - c_base;
            int p_d = (nc > 0) ? min(p_target, max(1, nc / max(1, min_ch_per_seg))) : 0;
            if (s_off + p_d > max_segs) p_d = max(0, max_segs - s_off);
            if (p_d == 0 && nc > 0 && s_off < max_segs) p_d = 1;
            for (int p = 0; p < p_d; ++p) {
                int c0 = (p * nc) / p_d;
                int c1 = ((p + 1) * nc) / p_d;
                int64_t t1 = (p < p_d - 1) ? min(e, s + (int64_t)c1 * BT) : e;
                seg_chunk_off_out[s_off + p] = c_base + c0;
                seg_cu_out[s_off + p + 1] = t1;
            }
            s_off += p_d;
            doc_seg_off_out[d + 1] = s_off;
        }
        int64_t t_end_all = cu_i64_out[n_docs];
        for (int s = s_off; s < max_segs; ++s) {
            seg_chunk_off_out[s] = c_off;
            seg_cu_out[s + 1] = t_end_all;
        }
    }
}

 // ============================================================================
 // 2-LEVEL PARALLEL SEGMENT PREFIX SCAN (GDN TRANSITION M, SSD GTOT, COMBINE)
 // ============================================================================
template <int DK_MAX>
__device__ __forceinline__ void gdn_seg_M_impl(
    const __nv_bfloat16* __restrict__ k,
    const void* __restrict__ w_data, const uint8_t* __restrict__ w_sc,
    const void* __restrict__ g_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ k_rstd_in,
    const int64_t* __restrict__ seg_starts,
    const int64_t* __restrict__ seg_ends,
    float* __restrict__ M_seg_out,
    int H_k, int H_v, int D_k, int use_gate_in_kernel, int io_flags
) {
    extern __shared__ uint8_t smem_raw[];
    constexpr int BV = 32;
    int k_tiles = (D_k + BV - 1) / BV;
    int kh = blockIdx.x;
    int seg = blockIdx.y;
    int h_v = kh / k_tiles;
    int k_off = (kh - h_v * k_tiles) * BV;
    int h_k = h_v / (H_v / H_k);

    int64_t seq_s = seg_starts[seg];
    int64_t seq_e = seg_ends[seg];
    if (seq_e <= seq_s) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int grp = lane >> 2;
    int t4 = lane & 3;

    size_t off = 0;
    __nv_bfloat16* s_KW = reinterpret_cast<__nv_bfloat16*>(smem_raw + off);
    off += 64 * DK_MAX * 2;
    __nv_bfloat16* s_Z  = reinterpret_cast<__nv_bfloat16*>(smem_raw + off);
    off += 64 * BV * 2;
    __nv_bfloat16* s_M  = reinterpret_cast<__nv_bfloat16*>(smem_raw + off);
    off += DK_MAX * BV * 2;
    float*         s_G  = reinterpret_cast<float*>(smem_raw + off);

    constexpr int M_PER_W = DK_MAX / 64;
    constexpr int N_BLKS  = BV / 8;
    float frag_M[M_PER_W][N_BLKS][4];

    #pragma unroll
    for (int mi = 0; mi < M_PER_W; ++mi) {
        int r0 = (wid * M_PER_W + mi) * 16;
        #pragma unroll
        for (int ni = 0; ni < N_BLKS; ++ni) {
            int c0 = k_off + ni * 8 + 2 * t4;
            int r_lo = r0 + grp, r_hi = r0 + grp + 8;
            frag_M[mi][ni][0] = (r_lo == c0     && r_lo < D_k) ? 1.0f : 0.0f;
            frag_M[mi][ni][1] = (r_lo == c0 + 1 && r_lo < D_k) ? 1.0f : 0.0f;
            frag_M[mi][ni][2] = (r_hi == c0     && r_hi < D_k) ? 1.0f : 0.0f;
            frag_M[mi][ni][3] = (r_hi == c0 + 1 && r_hi < D_k) ? 1.0f : 0.0f;
        }
    }

    int n_chunks = (int)((seq_e - seq_s + BT - 1) / BT);
    for (int ch = 0; ch < n_chunks; ++ch) {
        int64_t t_start = seq_s + (int64_t)ch * BT;
        int c_len = (int)min((int64_t)BT, seq_e - t_start);
        int last_r = c_len - 1;

        #pragma unroll
        for (int mi = 0; mi < M_PER_W; ++mi) {
            int r0 = (wid * M_PER_W + mi) * 16;
            #pragma unroll
            for (int ni = 0; ni < N_BLKS; ++ni) {
                int c0 = ni * 8 + 2 * t4;
                *reinterpret_cast<uint32_t*>(s_M + swz_idx<BV>(r0 + grp,     c0)) = f32x2_to_bf16x2(frag_M[mi][ni][0], frag_M[mi][ni][1]);
                *reinterpret_cast<uint32_t*>(s_M + swz_idx<BV>(r0 + grp + 8, c0)) = f32x2_to_bf16x2(frag_M[mi][ni][2], frag_M[mi][ni][3]);
            }
        }
        load_gate_beta_chunk<0, DK_MAX>(g_in, nullptr, A_log, dt_bias, s_G, nullptr,
                                        t_start, c_len, h_v, H_v, D_k, use_gate_in_kernel, 0, 1.0f, io_flags);
        load_chunk_compact<DK_MAX>(w_data, w_sc, s_KW, t_start, c_len, h_v, H_v, D_k, 0);
        __syncthreads();

        {
            int r0 = wid * 16;
            #pragma unroll
            for (int ni = 0; ni < N_BLKS; ++ni) {
                float z0 = 0.0f, z1 = 0.0f, z2 = 0.0f, z3 = 0.0f;
                for (int k0 = 0; k0 < DK_MAX; k0 += 16) {
                    uint32_t a0, a1, a2, a3, b0, b1;
                    load_frag_A_nn<DK_MAX>(a0, a1, a2, a3, s_KW, r0, k0, lane);
                    load_frag_B_nn<BV>(b0, b1, s_M, k0, ni * 8, lane);
                    mma_m16n8k16_bf16(z0, z1, z2, z3, a0, a1, a2, a3, b0, b1);
                }
                int c0 = ni * 8 + 2 * t4;
                int i0 = r0 + grp, i1 = r0 + grp + 8;
                *reinterpret_cast<uint32_t*>(s_Z + swz_idx<BV>(i0, c0)) = (i0 < c_len) ? f32x2_to_bf16x2(z0, z1) : 0u;
                *reinterpret_cast<uint32_t*>(s_Z + swz_idx<BV>(i1, c0)) = (i1 < c_len) ? f32x2_to_bf16x2(z2, z3) : 0u;
            }
        }
        __syncthreads();

        load_qk_rstd_smem<DK_MAX>(k, s_KW, k_rstd_in, t_start, c_len, h_k, H_k, D_k, 1.0f, s_G, 2, last_r);
        float decay_last = fast_ex2_f32(s_G[last_r]);
        #pragma unroll
        for (int mi = 0; mi < M_PER_W; ++mi)
            #pragma unroll
            for (int ni = 0; ni < N_BLKS; ++ni) {
                frag_M[mi][ni][0] *= decay_last;
                frag_M[mi][ni][1] *= decay_last;
                frag_M[mi][ni][2] *= decay_last;
                frag_M[mi][ni][3] *= decay_last;
            }
        __syncthreads();

        #pragma unroll
        for (int mi = 0; mi < M_PER_W; ++mi) {
            int m0 = (wid * M_PER_W + mi) * 16;
            float kz[N_BLKS][4];
            #pragma unroll
            for (int ni = 0; ni < N_BLKS; ++ni) kz[ni][0] = kz[ni][1] = kz[ni][2] = kz[ni][3] = 0.0f;
            for (int k0 = 0; k0 < 64; k0 += 16) {
                uint32_t a0, a1, a2, a3;
                load_frag_A_tn<DK_MAX>(a0, a1, a2, a3, s_KW, m0, k0, lane);
                #pragma unroll
                for (int ni = 0; ni < N_BLKS; ++ni) {
                    uint32_t b0, b1;
                    load_frag_B_nn<BV>(b0, b1, s_Z, k0, ni * 8, lane);
                    mma_m16n8k16_bf16(kz[ni][0], kz[ni][1], kz[ni][2], kz[ni][3], a0, a1, a2, a3, b0, b1);
                }
            }
            #pragma unroll
            for (int ni = 0; ni < N_BLKS; ++ni) {
                frag_M[mi][ni][0] -= kz[ni][0];
                frag_M[mi][ni][1] -= kz[ni][1];
                frag_M[mi][ni][2] -= kz[ni][2];
                frag_M[mi][ni][3] -= kz[ni][3];
            }
        }
        __syncthreads();
    }

    float* mo = M_seg_out + ((int64_t)seg * H_v + h_v) * ((int64_t)D_k * D_k);
    #pragma unroll
    for (int mi = 0; mi < M_PER_W; ++mi) {
        int r0 = (wid * M_PER_W + mi) * 16;
        #pragma unroll
        for (int ni = 0; ni < N_BLKS; ++ni) {
            int c0 = k_off + ni * 8 + 2 * t4;
            int r_lo = r0 + grp, r_hi = r0 + grp + 8;
            if (r_lo < D_k && c0     < D_k) mo[(int64_t)r_lo * D_k + c0    ] = frag_M[mi][ni][0];
            if (r_lo < D_k && c0 + 1 < D_k) mo[(int64_t)r_lo * D_k + c0 + 1] = frag_M[mi][ni][1];
            if (r_hi < D_k && c0     < D_k) mo[(int64_t)r_hi * D_k + c0    ] = frag_M[mi][ni][2];
            if (r_hi < D_k && c0 + 1 < D_k) mo[(int64_t)r_hi * D_k + c0 + 1] = frag_M[mi][ni][3];
        }
    }
}

extern "C" __global__ void ssd_seg_gtot_kernel(
    const void* __restrict__ g_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const int64_t* __restrict__ seg_starts,
    const int64_t* __restrict__ seg_ends,
    float* __restrict__ seg_g_tot,
    int H_v, int use_gate_in_kernel, int io_flags
) {
    int seg = blockIdx.x;
    int h_v = blockIdx.y;
    int64_t s = seg_starts[seg];
    int64_t e = seg_ends[seg];
    if (e <= s) return;
    int tid = threadIdx.x;
    int g_bf16 = io_flags & IO_G_BF16;
    float a_neg = (use_gate_in_kernel && A_log != nullptr) ? -expf(A_log[h_v]) : -1.0f;
    float b_val = (use_gate_in_kernel && dt_bias != nullptr) ? dt_bias[h_v] : 0.0f;
    float acc = 0.0f;
    for (int64_t t = s + tid; t < e; t += blockDim.x) {
        float gv = (g_in != nullptr) ? read_f32_or_bf16(g_in, t * H_v + h_v, g_bf16) : 0.0f;
        if (use_gate_in_kernel) gv = a_neg * safe_softplus_f32(gv + b_val);
        acc += gv * LOG2E_F;
    }
    float total = block_reduce_sum_128(acc);
    if (tid == 0) {
        seg_g_tot[(int64_t)seg * H_v + h_v] = total;
    }
}

extern "C" __global__ void linear_seg_combine_kernel(
    const float* __restrict__ M_seg,
    const float* __restrict__ seg_g_tot,
    const float* __restrict__ seg_BD,
    const float* __restrict__ init_or_dht,
    const int32_t* __restrict__ doc_seg_off,
    float* __restrict__ seg_in_out,
    float* __restrict__ final_or_dh0,
    int H_v, int D_k, int D_v, int is_bwd
) {
    extern __shared__ float smem_f[];
    constexpr int BV = 32;
    int v_tiles = (D_v + BV - 1) / BV;
    int vh = blockIdx.x;
    int doc = blockIdx.y;
    int h_v = vh / v_tiles;
    int v_off = (vh - h_v * v_tiles) * BV;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int v_col = v_off + lane;

    float* s_S     = smem_f;
    float* s_S_new = smem_f + D_k * BV;

    if (init_or_dht != nullptr) {
        const float* s0 = init_or_dht + ((int64_t)doc * H_v + h_v) * ((int64_t)D_k * D_v);
        for (int r = wid; r < D_k; r += 4) {
            s_S[r * BV + lane] = (v_col < D_v) ? s0[(int64_t)r * D_v + v_col] : 0.0f;
        }
    } else {
        for (int r = wid; r < D_k; r += 4) s_S[r * BV + lane] = 0.0f;
    }
    __syncthreads();

    int p0 = doc_seg_off[doc];
    int p1 = doc_seg_off[doc + 1];
    int n_segs_doc = p1 - p0;
    int64_t kv_stride = (int64_t)D_k * D_v;
    int64_t kk_stride = (int64_t)D_k * D_k;

    for (int step = 0; step < n_segs_doc; ++step) {
        int p = is_bwd ? (p1 - 1 - step) : (p0 + step);
        int64_t ph = (int64_t)p * H_v + h_v;
        float* dst_in = seg_in_out + ph * kv_stride;
        if (v_col < D_v) {
            for (int r = wid; r < D_k; r += 4) dst_in[(int64_t)r * D_v + v_col] = s_S[r * BV + lane];
        }
        if (step == n_segs_doc - 1 && final_or_dh0 == nullptr) break;
        const float* bd = seg_BD + ph * kv_stride;
        if (M_seg == nullptr) {
            float alpha = fast_ex2_f32(seg_g_tot[ph]);
            for (int r = wid; r < D_k; r += 4) {
                float b_val = (v_col < D_v) ? bd[(int64_t)r * D_v + v_col] : 0.0f;
                s_S[r * BV + lane] = __fmaf_rn(alpha, s_S[r * BV + lane], b_val);
            }
            __syncthreads();
        } else {
            const float* M = M_seg + ph * kk_stride;
            for (int r = wid; r < D_k; r += 4) {
                float acc = (v_col < D_v) ? bd[(int64_t)r * D_v + v_col] : 0.0f;
                if (!is_bwd) {
                    const float* m_row = M + (int64_t)r * D_k;
                    for (int k = 0; k < D_k; ++k) acc = __fmaf_rn(m_row[k], s_S[k * BV + lane], acc);
                } else {
                    for (int k = 0; k < D_k; ++k) acc = __fmaf_rn(M[(int64_t)k * D_k + r], s_S[k * BV + lane], acc);
                }
                s_S_new[r * BV + lane] = acc;
            }
            __syncthreads();
            float* tmp = s_S;
            s_S = s_S_new;
            s_S_new = tmp;
        }
    }

    if (final_or_dh0 != nullptr && v_col < D_v) {
        float* fo = final_or_dh0 + ((int64_t)doc * H_v + h_v) * kv_stride;
        for (int r = wid; r < D_k; r += 4) fo[(int64_t)r * D_v + v_col] = s_S[r * BV + lane];
    }
}

#define DEF_GDN_SEG_M(NAME, DK) \
extern "C" __global__ void NAME( \
    const __nv_bfloat16* k, const void* w_d, const uint8_t* w_s, const void* g_in, \
    const float* A_log, const float* dt_bias, const float* kr_in, \
    const int64_t* seg_s, const int64_t* seg_e, float* M_out, \
    int H_k, int H_v, int D_k, int gk, int iof \
) { \
    gdn_seg_M_impl<DK>(k,w_d,w_s,g_in,A_log,dt_bias,kr_in,seg_s,seg_e,M_out,H_k,H_v,D_k,gk,iof); \
}

DEF_GDN_SEG_M(gdn_seg_M_dk64,   64)
DEF_GDN_SEG_M(gdn_seg_M_dk128, 128)
DEF_GDN_SEG_M(gdn_seg_M_dk256, 256)
