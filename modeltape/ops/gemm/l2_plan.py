"""Closed-form SM121A L2 cache swizzle, eviction policy, and sequential Split-K GEMM planner."""

from __future__ import annotations

from modeltape.ops._ctx import cdiv

SM121_NUM_SMS = 48
_L2_CAP_BYTES = 23 * 1024 * 1024
_L2_EFF_BYTES = 20 * 1024 * 1024
_L2_PIN_BYTES = 14 * 1024 * 1024
_L2_PIN_BUDGET = 18.5 * 1024 * 1024
_L2_STRIP_CAP = 12 * 1024 * 1024


def _choose_tile_m(M: int, N: int) -> int:
    return 256 if (cdiv(M, 256) * cdiv(N, 128) >= 96) else 128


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
        pol = 1 if total_b > max(40 * 1024 * 1024, 3.0 * total_a) else 3
        return grp_n, 1, pol, total_a + total_b
    if total_b <= _L2_PIN_BYTES and total_a >= total_b:
        grp_m = max(1, min(num_m, 8, int((_L2_PIN_BUDGET - total_b) // max(1.0, bytes_per_m))))
        pol = 2 if total_a > max(40 * 1024 * 1024, 3.0 * total_b) else 3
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
) -> tuple[int, int, int, int]:
    """General L2 swizzle + K-slice planner -> (swz_grp, sweep_m, pol_flags, split_k)."""
    num_m = max(1, cdiv(M, tile_m))
    num_n = max(1, cdiv(N, tile_n))
    total_a = M * K * a_bpe
    total_b = N * K * b_bpe
    bpm = tile_m * K * a_bpe
    bpn = tile_n * K * b_bpe
    best_grp, best_sw, best_pol, best_cost = _plan_l2_single_pass(num_m, num_n, total_a, total_b, bpm, bpn)
    best_s = 1

    if min(total_a, total_b) > _L2_CAP_BYTES and num_k_tiles >= 8:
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
                best_grp, best_sw, best_pol, best_s = g_s, sw_s, pol_s, s
    return best_grp, best_sw, best_pol, best_s
