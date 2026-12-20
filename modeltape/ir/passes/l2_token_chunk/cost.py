"""GB10 L2 footprint, 48-SM wave efficiency, and roofline chunk-size cost model."""

from __future__ import annotations

from modeltape.ir.graph import Node, Value, nbytes
from modeltape.ir.ops import OpKind
from modeltape.ir.passes.l2_token_chunk.analysis import (
    L2_REGION_WEIGHT_CAP_BYTES,
    L2_TOTAL_CHUNK_BUDGET_BYTES,
    _cdiv,
)


def _estimate_gemm_weight_bytes(nd: Node, w_val: Value) -> int:
    if len(w_val.shape) != 2:
        return 0
    R, C = w_val.shape
    prec = str(nd.attrs.get("precision", "auto")).lower()
    if nd.op in (OpKind.GEMM_HORIZ, OpKind.BWD_GEMM_HORIZ):
        m = int(nd.attrs.get("_horiz_mode", nd.attrs.get("_horiz_dx_mode", 0)))
        bpe = 1.03125 if m in (2, 3) else 0.5625
        return int(R * C * bpe)
    if prec == "bf16" or min(R, C) < 128:
        return R * C * 2
    if prec in ("mxfp8", "mxfp8_sparse"):
        return int(R * C * 1.03125)
    return int(R * C * 0.5625)


def _node_weights(nd: Node, param_ids: set[int]) -> list[tuple[int, int]]:
    """Return [(weight_val_id, est_bytes)] for 2D GEMM weights read by `nd`."""
    out: list[tuple[int, int]] = []
    if nd.op == OpKind.GEMM and len(nd.inputs) >= 2 and nd.inputs[1].id in param_ids:
        w = nd.inputs[1]
        out.append((w.id, _estimate_gemm_weight_bytes(nd, w)))
    elif nd.op == OpKind.GEMM_HORIZ:
        for w in nd.inputs[1:]:
            if w.id in param_ids:
                out.append((w.id, _estimate_gemm_weight_bytes(nd, w)))
    elif nd.op == OpKind.BWD_GEMM:
        diff_indices = [int(k) for k in nd.attrs.get("diff_indices", ())]
        if 0 in diff_indices and len(nd.inputs) >= 3 and nd.inputs[2].id in param_ids:
            w = nd.inputs[2]
            out.append((w.id, _estimate_gemm_weight_bytes(nd, w)))
    elif nd.op == OpKind.BWD_GEMM_HORIZ:
        G = int(nd.attrs.get("_horiz_g", 0))
        for w in nd.inputs[1 + G : 1 + 2 * G]:
            if w.id in param_ids:
                out.append((w.id, _estimate_gemm_weight_bytes(nd, w)))
    return out


def _peak_live_bytes(
    sub_nodes: list[Node],
    internal_vals: dict[int, Value],
    alias_root: dict[int, int],
    T: int,
    t_eval: int,
) -> int:
    """Compute exact peak live bytes among `internal_vals` inside `sub_nodes` at token size `t_eval`."""
    birth: dict[int, int] = {}
    death: dict[int, int] = {}
    for step, nd in enumerate(sub_nodes):
        for iv in nd.inputs:
            r = alias_root.get(iv.id, iv.id)
            if r in internal_vals:
                death[r] = max(death.get(r, step), step)
        for ov in nd.outputs:
            if ov.id in internal_vals:
                birth[ov.id] = step
                death[ov.id] = max(death.get(ov.id, step), step)
            else:
                r = alias_root.get(ov.id, ov.id)
                if r in internal_vals:
                    death[r] = max(death.get(r, step), step)
    if not birth:
        return 0
    sizes: dict[int, int] = {}
    for vid, v in internal_vals.items():
        sh = (t_eval, *v.shape[1:]) if (len(v.shape) >= 2 and int(v.shape[0]) == T) else v.shape
        sizes[vid] = ((nbytes(sh, v.dtype) + 255) // 256) * 256
    peak = 0
    for step in range(len(sub_nodes)):
        cur = sum(sizes[vid] for vid, b in birth.items() if b <= step <= death[vid])
        if cur > peak:
            peak = cur
    return peak


def _choose_chunk_size(
    sub_nodes: list[Node],
    internal_vals: dict[int, Value],
    reuse_vals: dict[int, Value],
    boundary_vals: dict[int, Value],
    alias_root: dict[int, int],
    T: int,
    w_bytes_total: int,
) -> tuple[int, int, int, int] | None:
    """Choose optimal L2-resident T_chunk via GB10 hardware roofline cost model, or None if unchunked wins.

    Returns (T_chunk, total_chunk_bytes, est_dram_saved, est_weight_extra) or None.
    """
    ws_vals = {**internal_vals, **reuse_vals}
    full_int_bytes = sum(nbytes(v.shape, v.dtype) for v in internal_vals.values())
    full_reuse_bytes = sum(nbytes(v.shape, v.dtype) for v in reuse_vals.values())
    # Compute total per-token working set (internals + reused + streaming boundary inputs/outputs)
    all_region_vals = {**ws_vals, **boundary_vals}
    full_total_bytes = sum(nbytes(v.shape, v.dtype) for v in all_region_vals.values())
    # Must actually exceed GB10 L2 cache so unchunked spills to 273 GB/s LPDDR5X!
    if full_total_bytes <= 20 * 1024 * 1024 or (full_int_bytes == 0 and full_reuse_bytes < 16 * 1024 * 1024):
        return None

    # Inspect GEMMs inside region: never degrade GEMM tile_m, SM wave efficiency, or dW RMW traffic!
    from modeltape.ops.gemm.l2_plan import SM121_NUM_SMS, _choose_tile_m

    gemm_nks: list[tuple[int, int]] = []
    has_blockscaled_gemm = False
    has_bwd_gemm = False
    for nd in sub_nodes:
        if nd.op == OpKind.GEMM and len(nd.inputs) >= 2:
            gemm_nks.append((int(nd.inputs[1].shape[0]), int(nd.inputs[1].shape[1])))
            if str(nd.attrs.get("precision", "auto")).lower() != "bf16":
                has_blockscaled_gemm = True
        elif nd.op == OpKind.GEMM_HORIZ:
            gemm_nks.append((sum(int(w.shape[0]) for w in nd.inputs[1:]), int(nd.inputs[1].shape[1])))
            has_blockscaled_gemm = True
        elif nd.op == OpKind.BWD_GEMM and len(nd.inputs) >= 3:
            has_bwd_gemm = True
            gemm_nks.append((int(nd.inputs[1].shape[-1]), int(nd.inputs[2].shape[0])))
            if str(nd.attrs.get("precision", "auto")).lower() != "bf16":
                has_blockscaled_gemm = True
        elif nd.op == OpKind.BWD_GEMM_HORIZ:
            has_bwd_gemm = True
            g_cnt = int(nd.attrs.get("_horiz_g", 0))
            n_sum = sum(int(w.shape[0]) for w in nd.inputs[1 + g_cnt : 1 + 2 * g_cnt])
            gemm_nks.append((int(nd.inputs[0].shape[-1]), n_sum))
            has_blockscaled_gemm = True

    if has_bwd_gemm:
        return None
    if gemm_nks and w_bytes_total > L2_REGION_WEIGHT_CAP_BYTES:
        return None

    # For pure elementwise/norm subgraphs, allow down to Tc=128 (hardware-verified 1.81x on GB10!).
    # For GEMM subgraphs, require Tc >= 512 and good SM wave efficiency (accounting for parallel Split-K).
    min_chunk = 512 if gemm_nks else 128
    candidates = [tc for tc in (2048, 1024, 512, 256, 128) if min_chunk <= tc < T]
    l2_budget = max(4 * 1024 * 1024, (18 * 1024 * 1024 - w_bytes_total) if gemm_nks else L2_TOTAL_CHUNK_BUDGET_BYTES)

    def _chunk_total_bytes(tc: int) -> int:
        # Peak internal transient bytes + all reused/boundary inputs/outputs touched per chunk
        pk_int = _peak_live_bytes(sub_nodes, internal_vals, alias_root, T, tc)
        io_b = 0
        for v in {**reuse_vals, **boundary_vals}.values():
            sh = (tc, *v.shape[1:]) if (len(v.shape) >= 2 and int(v.shape[0]) == T) else v.shape
            io_b += ((nbytes(sh, v.dtype) + 255) // 256) * 256
        return pk_int + io_b

    # Count backward 1D weight-grad reduction ops (each extra chunk re-zeros SMEM & flushes TMA reduce-add)
    n_bwd_1d = sum(
        1
        for nd in sub_nodes
        if nd.op in (OpKind.BWD_RMSNORM, OpKind.BWD_RES_RMSNORM, OpKind.BWD_LAYERNORM, OpKind.FUSED_ELEMWISE_BWD)
    )
    n_disc_approx = len(internal_vals)
    est_dram_saved = 2 * full_int_bytes + full_reuse_bytes
    if est_dram_saved < 16 * 1024 * 1024:
        return None
    # Net DRAM bandwidth savings vs GB10 LPDDR5X (273 GB/s) minus L2 (2,227 GB/s) = 3.21e-6 us/byte
    dram_gain_us = est_dram_saved * 3.21e-6

    best: tuple[float, int, int, int, int] | None = None
    for tc in candidates:
        rem = T % tc
        if has_blockscaled_gemm and rem != 0 and rem < 128:
            continue
        n_chunks = _cdiv(T, tc)
        if n_chunks < 2:
            continue
        tot_c = _chunk_total_bytes(tc)
        if tot_c > l2_budget:
            continue
        if gemm_nks:
            bad_wave = False
            for n, k in gemm_nks:
                tm_c = _choose_tile_m(tc, n)
                tiles = _cdiv(tc, tm_c) * _cdiv(n, 128)
                eff_tiles = tiles
                if tiles < SM121_NUM_SMS and k >= 1024:
                    for s in (2, 3, 4, 6, 8):
                        if (k // 128) >= s * 4 and (s * tc * n * 4) <= 24 * 1024 * 1024:
                            eff_tiles = max(eff_tiles, tiles * s)
                waves = _cdiv(eff_tiles, SM121_NUM_SMS)
                if eff_tiles / (waves * SM121_NUM_SMS) < 0.65:
                    bad_wave = True
                    break
            if bad_wave:
                continue
        # Penalize extra CG kernel launches (~1.5 us/launch) + per-chunk 1D bwd reduction flush (~4 us)
        # Prefer smaller tot_c inside L2 when net_us is close (fewer L2 conflict misses on 24 MB cache!)
        overhead_us = (n_chunks - 1) * (1.5 * (len(sub_nodes) + n_disc_approx) + 4.0 * n_bwd_1d)
        net_us = dram_gain_us - overhead_us
        score = net_us - (tot_c / (1024.0 * 1024.0)) * 15.0
        if net_us > 50.0 and (best is None or score > best[0]):
            best = (score, tc, tot_c, est_dram_saved, 0)

    if best is None:
        return None
    return best[1], best[2], best[3], best[4]
