"""CUPTI PM sampling counter decoding, time-weighted aggregation, and UI series downsampling."""

from __future__ import annotations

from typing import Any


def extract_telemetry_point(row: dict[str, float], peak_bw_gbps: float) -> dict[str, float | None]:
    """Decode raw CUPTI PM metric values for one sample into normalized L2/DRAM/Tensor/SM fields."""
    l2_util = row.get("lts__t_sector_throughput.avg.pct_of_peak_sustained_elapsed")
    l2_hit = row.get("lts__average_t_sector_hit_rate_realtime.pct")
    l2_bps = row.get("lts__t_bytes.sum.per_second")
    l2_bw = (l2_bps / 1e9) if l2_bps is not None else None
    miss_sec = row.get("lts__t_sectors_lookup_miss_realtime.sum.per_second")
    l2_miss_bw = (miss_sec * 32.0 / 1e9) if miss_sec is not None else None

    ctc_rx = row.get("ctc__rx_bytes_data_user.sum.per_second")
    ctc_tx = row.get("ctc__tx_bytes_data_user.sum.per_second")
    dram_bps = row.get("dram__bytes.sum.per_second")
    dram_rx_gbps = (ctc_rx / 1e9) if ctc_rx is not None else None
    dram_tx_gbps = (ctc_tx / 1e9) if ctc_tx is not None else None

    dram_bw: float | None = None
    if ctc_rx is not None or ctc_tx is not None:
        dram_bw = ((ctc_rx or 0.0) + (ctc_tx or 0.0)) / 1e9
    elif dram_bps is not None:
        dram_bw = dram_bps / 1e9
    elif l2_miss_bw is not None:
        dram_bw = l2_miss_bw

    dram_util = row.get("dram__throughput.avg.pct_of_peak_sustained_elapsed")
    if dram_util is None and dram_bw is not None and peak_bw_gbps > 0:
        dram_util = 100.0 * dram_bw / peak_bw_gbps

    tensor_pct = row.get("sm__pipe_tensor_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed")
    hmma_pct = row.get("sm__pipe_tensor_subpipe_hmma_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed")
    imma_pct = row.get("sm__pipe_tensor_subpipe_imma_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed")
    sm_hz = row.get("sm__cycles_elapsed.avg.per_second")
    sm_clk_mhz = (sm_hz / 1e6) if sm_hz is not None else None

    return {
        "l2_util_pct": l2_util,
        "l2_hit_rate_pct": l2_hit,
        "l2_bw_gbps": l2_bw,
        "l2_miss_bw_gbps": l2_miss_bw,
        "dram_bw_gbps": dram_bw,
        "dram_util_pct": dram_util,
        "dram_rx_gbps": dram_rx_gbps,
        "dram_tx_gbps": dram_tx_gbps,
        "tensor_pipe_util_pct": tensor_pct,
        "hmma_pipe_util_pct": hmma_pct,
        "imma_pipe_util_pct": imma_pct,
        "sm_clock_mhz": sm_clk_mhz,
    }


def summarize_telemetry_samples(
    raw_samples: list[tuple[int, int, dict[str, float]]],
    overflow: bool,
    *,
    chip_name: str,
    metrics: list[str],
    max_sm_clock_mhz: float,
    peak_bw_gbps: float,
    sampling_interval_ns: int,
) -> dict[str, Any]:
    """Compute time-weighted telemetry summary and <=120-point downsampled UI time-series."""
    t_base = raw_samples[0][0]
    w_sum: dict[str, float] = {}
    w_cnt: dict[str, float] = {}
    pts: list[tuple[float, dict[str, float | None]]] = []

    for t0, t1, row in raw_samples:
        dt = float(max(1, t1 - t0))
        p = extract_telemetry_point(row, peak_bw_gbps)
        pts.append((((t0 + t1) * 0.5 - t_base) / 1e6, p))
        for k, v in p.items():
            if v is not None:
                w_sum[k] = w_sum.get(k, 0.0) + v * dt
                w_cnt[k] = w_cnt.get(k, 0.0) + dt

    def _avg(k: str) -> float | None:
        den = w_cnt.get(k, 0.0)
        return round(w_sum[k] / den, 2) if den > 0 else None

    l2_util = _avg("l2_util_pct")
    l2_hit = _avg("l2_hit_rate_pct")
    l2_bw = _avg("l2_bw_gbps")
    l2_miss_bw = _avg("l2_miss_bw_gbps")
    dram_bw = _avg("dram_bw_gbps")
    dram_util = _avg("dram_util_pct")
    dram_rx = _avg("dram_rx_gbps")
    dram_tx = _avg("dram_tx_gbps")
    tensor_pct = _avg("tensor_pipe_util_pct")
    hmma_pct = _avg("hmma_pipe_util_pct")
    imma_pct = _avg("imma_pipe_util_pct")
    sm_clk = _avg("sm_clock_mhz")

    if "ctc__rx_bytes_data_user.sum.per_second" in metrics or "ctc__tx_bytes_data_user.sum.per_second" in metrics:
        dram_src = "ctc_lpddr5x"
    elif "dram__bytes.sum.per_second" in metrics:
        dram_src = "dram"
    elif l2_miss_bw is not None:
        dram_src = "l2_miss_est"
    else:
        dram_src = None

    clock_ratio = (
        round(100.0 * sm_clk / max_sm_clock_mhz, 2) if (sm_clk is not None and max_sm_clock_mhz > 0) else None
    )
    tfu_pct = (
        round(tensor_pct * (sm_clk / max_sm_clock_mhz), 2)
        if (tensor_pct is not None and sm_clk is not None and max_sm_clock_mhz > 0)
        else tensor_pct
    )
    l2_amp = round(l2_bw / dram_bw, 2) if (l2_bw is not None and dram_bw is not None and dram_bw > 0.1) else None

    # Downsample time-series to <= 120 buckets for crisp lightweight UI charts
    max_pts = 120
    n_pts = len(pts)
    stride = max(1, (n_pts + max_pts - 1) // max_pts)
    series: list[dict[str, Any]] = []
    for i in range(0, n_pts, stride):
        chunk = pts[i : i + stride]
        t_mid = sum(c[0] for c in chunk) / len(chunk)

        def _cavg(key: str) -> float | None:
            vals = [c[1][key] for c in chunk if c[1][key] is not None]
            return round(sum(vals) / len(vals), 2) if vals else None

        series.append({
            "t_ms": round(t_mid, 2),
            "l2_util_pct": _cavg("l2_util_pct"),
            "l2_hit_rate_pct": _cavg("l2_hit_rate_pct"),
            "l2_bw_gbps": _cavg("l2_bw_gbps"),
            "dram_bw_gbps": _cavg("dram_bw_gbps"),
            "dram_util_pct": _cavg("dram_util_pct"),
            "tensor_pipe_util_pct": _cavg("tensor_pipe_util_pct"),
            "sm_clock_mhz": _cavg("sm_clock_mhz"),
        })

    return {
        "available": True,
        "status": "ok",
        "reason": "",
        "chip_name": chip_name,
        "l2_util_pct": l2_util,
        "l2_hit_rate_pct": l2_hit,
        "l2_bw_gbps": l2_bw,
        "l2_miss_bw_gbps": l2_miss_bw,
        "l2_amplification": l2_amp,
        "dram_bw_gbps": dram_bw,
        "dram_util_pct": dram_util,
        "dram_rx_gbps": dram_rx,
        "dram_tx_gbps": dram_tx,
        "dram_bw_source": dram_src,
        "tensor_pipe_util_pct": tensor_pct,
        "hmma_pipe_util_pct": hmma_pct,
        "imma_pipe_util_pct": imma_pct,
        "sm_clock_mhz": sm_clk,
        "max_sm_clock_mhz": max_sm_clock_mhz,
        "clock_ratio_pct": clock_ratio,
        "tfu_pct": tfu_pct,
        "num_samples": n_pts,
        "overflow": overflow,
        "sampling_interval_ms": round(sampling_interval_ns / 1e6, 3),
        "metrics_collected": list(metrics),
        "samples": series,
    }
