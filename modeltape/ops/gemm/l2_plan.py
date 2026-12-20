"""Closed-form SM121A L2 cache swizzle, eviction policy, and Parallel/Serial Split-K GEMM planner."""

from __future__ import annotations

from modeltape.ops._ctx import cdiv

SM121_NUM_SMS = 48
_L2_CAP_BYTES = 23 * 1024 * 1024
_L2_EFF_BYTES = 20 * 1024 * 1024
_L2_PIN_BYTES = 16 * 1024 * 1024
_L2_PIN_BUDGET = 19.5 * 1024 * 1024
_L2_STRIP_CAP = 12 * 1024 * 1024
_MAX_PARALLEL_SK_BYTES = 128 * 1024 * 1024


def _choose_tile_m(M: int, N: int) -> int:
    return 256 if (cdiv(M, 256) * cdiv(N, 128) >= 96) else 128


def _bs_smem_bytes(mode: int, tile_m: int, use_tma_epi: bool) -> int:
    is_sparse, is_mxfp8 = mode in (1, 3), mode in (2, 3)
    b_kb = 128 if is_sparse else 64
    sf_b = 0 if mode == 6 else (4 if is_mxfp8 else 8)
    e_b = 16 if is_sparse else 0
    stages = (2 if tile_m == 256 else 3) if is_sparse else (3 if tile_m == 256 else 4)
    sc_b = 16384 if use_tma_epi else 8192
    raw = stages * (tile_m * 64 + 128 * b_kb + tile_m * sf_b + 128 * sf_b + tile_m * e_b) + sc_b + 512
    return ((raw + 127) // 128) * 128


def _hmma_smem_bytes(tile_m: int) -> int:
    stages = 3 if tile_m == 256 else 4
    raw = stages * (tile_m * 64 + 128 * 64) + 8192 + 512
    return ((raw + 127) // 128) * 128


def _plan_l2_single_pass(
    num_m: int,
    num_n: int,
    total_a: float,
    total_b: float,
    bytes_per_m: float,
    bytes_per_n: float,
) -> tuple[int, int, int, float]:
    """Closed-form L2 swizzle & cache-policy planner -> (swz_grp, sweep_m, pol_flags, est_dram_bytes)."""
    if (total_a + total_b) <= _L2_CAP_BYTES:
        if total_b >= total_a:
            sweep_m = 1
            num_stat, num_sweep = num_n, num_m
        else:
            sweep_m = 0
            num_stat, num_sweep = num_m, num_n
        wave_stat = max(4, cdiv(SM121_NUM_SMS, num_sweep))
        grp = max(1, min(num_stat, min(8, wave_stat)))
        return grp, sweep_m, 3, total_a + total_b

    if total_a <= _L2_PIN_BYTES and total_b > total_a:
        grp_n = max(1, min(num_n, 8, int((_L2_PIN_BUDGET - total_a) // max(1.0, bytes_per_n))))
        # Never mark B evict_first when num_m > 1: each active strip of B is reused num_m times!
        pol = 1 if num_m <= 1 else 3
        return grp_n, 1, pol, total_a + total_b
    if total_b <= _L2_PIN_BYTES and total_a >= total_b:
        grp_m = max(1, min(num_m, 8, int((_L2_PIN_BUDGET - total_b) // max(1.0, bytes_per_m))))
        # Never mark A evict_first when num_n > 1: each active strip of A is reused num_n times!
        pol = 2 if num_n <= 1 else 3
        return grp_m, 0, pol, total_a + total_b

    grp_m = max(1, min(num_m, 8, int(_L2_STRIP_CAP // max(1.0, bytes_per_m))))
    grp_n = max(1, min(num_n, 8, int(_L2_STRIP_CAP // max(1.0, bytes_per_n))))
    miss_b = min(1.0, max(0.0, (total_b + grp_m * bytes_per_m - _L2_EFF_BYTES) / max(1.0, total_b)))
    miss_a = min(1.0, max(0.0, (total_a + grp_n * bytes_per_n - _L2_EFF_BYTES) / max(1.0, total_a)))
    dram_m = total_a + total_b * (1.0 + (cdiv(num_m, grp_m) - 1) * miss_b)
    dram_n = total_b + total_a * (1.0 + (cdiv(num_n, grp_n) - 1) * miss_a)
    if dram_n < dram_m:
        return grp_n, 1, 3, dram_n
    return grp_m, 0, 3, dram_m


def _compute_l2_swizzle(M: int, N: int, K: int, tile_m: int, tile_n: int, a_bpe: float, b_bpe: float) -> tuple[int, int]:
    num_m = max(1, cdiv(M, tile_m))
    num_n = max(1, cdiv(N, tile_n))
    grp, sweep_m, _, _ = _plan_l2_single_pass(
        num_m, num_n, M * K * a_bpe, N * K * b_bpe, tile_m * K * a_bpe, tile_n * K * b_bpe
    )
    return grp, sweep_m


def _plan_l2_and_splitk(
    M: int,
    N: int,
    K: int,
    tile_m: int,
    tile_n: int,
    num_k_tiles: int,
    a_bpe: float,
    b_bpe: float,
    *,
    allow_parallel_sk: bool = False,
) -> tuple[int, int, int, int, bool]:
    """General L2 swizzle + Parallel/Serial Split-K planner -> (swz_grp, sweep_m, pol_flags, split_k, parallel)."""
    num_m = max(1, cdiv(M, tile_m))
    num_n = max(1, cdiv(N, tile_n))
    total_tiles = num_m * num_n
    total_a = M * K * a_bpe
    total_b = N * K * b_bpe
    bpm = tile_m * K * a_bpe
    bpn = tile_n * K * b_bpe
    best_grp, best_sw, best_pol, base_dram = _plan_l2_single_pass(num_m, num_n, total_a, total_b, bpm, bpn)
    best_s = 1
    best_par = False

    # Base runtime proxy (seconds): max(wave-scaled compute, DRAM bandwidth)
    peak_flops = 420e12 if a_bpe < 0.8 else 240e12
    bw_bps = 240e9
    flops = 2.0 * M * N * K
    wave_eff1 = total_tiles / float(cdiv(total_tiles, SM121_NUM_SMS) * SM121_NUM_SMS)
    best_time = max((flops / peak_flops) / wave_eff1, base_dram / bw_bps)

    # 1. Parallel FP32 Split-K: wins when SMs are starved OR wave-quantized (wave_eff < 0.85) and C fits in budget
    if allow_parallel_sk and (total_tiles < SM121_NUM_SMS or wave_eff1 < 0.85) and num_k_tiles >= 16:
        c_f32_bytes = M * N * 4
        for s in (2, 3, 4, 6, 8):
            if num_k_tiles < s * 4 or (s * c_f32_bytes) > 24 * 1024 * 1024:
                continue
            g_s, sw_s, pol_s, slice_dram = _plan_l2_single_pass(
                num_m, num_n, total_a / s, total_b / s, bpm / s, bpn / s
            )
            eff_s = (total_tiles * s) / float(cdiv(total_tiles * s, SM121_NUM_SMS) * SM121_NUM_SMS)
            gemm_t = max((flops / peak_flops) / eff_s, (s * slice_dram + s * c_f32_bytes) / bw_bps)
            red_t = ((s * c_f32_bytes + M * N * 2) / bw_bps) + 1.5e-5
            tot_t = gemm_t + red_t
            if tot_t < best_time * 0.85:
                best_time = tot_t
                best_grp, best_sw, best_pol, best_s, best_par = g_s, sw_s, pol_s, s, True

    # 2. Serial L2-slice Split-K fallback when M*N is huge and min(A, B) exceeds L2
    if (not best_par) and min(total_a, total_b) > _L2_CAP_BYTES and num_k_tiles >= 8:
        best_cost = base_dram
        c_bytes = float(M * N * 2)
        for s in (2, 4, 8):
            if num_k_tiles < s * 4:
                break
            g_s, sw_s, pol_s, slice_dram = _plan_l2_single_pass(
                num_m, num_n, total_a / s, total_b / s, bpm / s, bpn / s
            )
            tot_cost = s * slice_dram + (s - 1) * 2.0 * c_bytes
            if tot_cost < best_cost * 0.85:
                best_cost = tot_cost
                best_grp, best_sw, best_pol, best_s, best_par = g_s, sw_s, pol_s, s, False

    return best_grp, best_sw, best_pol, best_s, best_par
