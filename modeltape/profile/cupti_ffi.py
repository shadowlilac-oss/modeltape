"""CUDA 13 CUPTI PM Sampling ctypes ABI definitions, library loader, and fallback telemetry builder."""

from __future__ import annotations

import ctypes
import os
from ctypes import POINTER, Structure, c_char_p, c_double, c_int, c_size_t, c_uint8, c_uint32, c_uint64, c_void_p
from typing import Any

from modeltape.profile.analysis.hw_spec import GB10_MAX_SM_CLOCK_MHZ

_CUPTI_SUCCESS = 0
_CUPTI_ERROR_INSUFFICIENT_PRIVILEGES = 35
_CUPTI_PROFILER_TYPE_PM_SAMPLING = 1
_CUPTI_TRIGGER_GPU_TIME_INTERVAL = 1
_CUPTI_TRIGGER_GPU_SYSCLK_INTERVAL = 0
_CUPTI_APPEND_KEEP_OLDEST = 0
_CUPTI_APPEND_KEEP_LATEST = 1

# Candidate single-pass PM sampling metrics ordered by priority.
# On GB10 (GB20B), all L2 + C2C LPDDR5X + Tensor + SM clock metrics fit in 1 single hardware pass.
# On discrete GPUs (Hopper/Blackwell/Ada), `dram__*` slots in automatically when `ctc__*` is absent.
_CANDIDATE_METRICS: tuple[str, ...] = (
    "lts__t_sector_throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__average_t_sector_hit_rate_realtime.pct",
    "lts__t_bytes.sum.per_second",
    "lts__t_sectors_lookup_miss_realtime.sum.per_second",
    "lts__t_sectors_lookup_hit_realtime.sum.per_second",
    "ctc__rx_bytes_data_user.sum.per_second",
    "ctc__tx_bytes_data_user.sum.per_second",
    "dram__bytes.sum.per_second",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__pipe_tensor_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed",
    "sm__pipe_tensor_subpipe_hmma_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed",
    "sm__pipe_tensor_subpipe_imma_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed",
    "sm__cycles_elapsed.avg.per_second",
)

_LIBCUPTI_CANDIDATES: tuple[str, ...] = (
    "/usr/local/cuda/extras/CUPTI/lib64/libcupti.so",
    "/usr/local/cuda/lib64/libcupti.so",
    "/usr/lib/aarch64-linux-gnu/libcupti.so",
    "/usr/lib/x86_64-linux-gnu/libcupti.so",
    "libcupti.so",
    "libcupti.so.13",
    "libcupti.so.12",
)


class _ProfilerInitParams(Structure):
    _fields_ = [("structSize", c_size_t), ("pPriv", c_void_p)]


class _ProfilerDeinitParams(Structure):
    _fields_ = [("structSize", c_size_t), ("pPriv", c_void_p)]


class _DeviceGetChipNameParams(Structure):
    _fields_ = [
        ("structSize", c_size_t), ("pPriv", c_void_p),
        ("deviceIndex", c_size_t), ("pChipName", c_char_p),
    ]


class _PmGetCounterAvailParams(Structure):
    _fields_ = [
        ("structSize", c_size_t), ("pPriv", c_void_p),
        ("deviceIndex", c_size_t), ("counterAvailabilityImageSize", c_size_t),
        ("pCounterAvailabilityImage", c_void_p),
    ]


class _PmEnableParams(Structure):
    _fields_ = [
        ("structSize", c_size_t), ("pPriv", c_void_p),
        ("deviceIndex", c_size_t), ("pPmSamplingObject", c_void_p),
    ]


class _PmObjParams(Structure):
    _fields_ = [("structSize", c_size_t), ("pPriv", c_void_p), ("pPmSamplingObject", c_void_p)]


class _PmSetConfigParams(Structure):
    _fields_ = [
        ("structSize", c_size_t), ("pPriv", c_void_p),
        ("pPmSamplingObject", c_void_p), ("configSize", c_size_t),
        ("pConfig", c_void_p), ("hardwareBufferSize", c_size_t),
        ("samplingInterval", c_uint64), ("triggerMode", c_int),
        ("hwBufferAppendMode", c_int),
    ]


class _PmGetCounterDataSizeParams(Structure):
    _fields_ = [
        ("structSize", c_size_t), ("pPriv", c_void_p),
        ("pPmSamplingObject", c_void_p), ("pMetricNames", POINTER(c_char_p)),
        ("numMetrics", c_size_t), ("maxSamples", c_uint32),
        ("counterDataSize", c_size_t),
    ]


class _PmCounterDataInitParams(Structure):
    _fields_ = [
        ("structSize", c_size_t), ("pPriv", c_void_p),
        ("pPmSamplingObject", c_void_p), ("counterDataSize", c_size_t),
        ("pCounterData", c_void_p),
    ]


class _PmDecodeDataParams(Structure):
    _fields_ = [
        ("structSize", c_size_t), ("pPriv", c_void_p),
        ("pPmSamplingObject", c_void_p), ("pCounterDataImage", c_void_p),
        ("counterDataImageSize", c_size_t), ("decodeStopReason", c_int),
        ("overflow", c_uint8),
    ]


_DECODE_STRUCT_SIZE = _PmDecodeDataParams.overflow.offset + ctypes.sizeof(c_uint8)


class _PmGetCounterDataInfoParams(Structure):
    _fields_ = [
        ("structSize", c_size_t), ("pPriv", c_void_p),
        ("pCounterDataImage", c_void_p), ("counterDataImageSize", c_size_t),
        ("numTotalSamples", c_size_t), ("numPopulatedSamples", c_size_t),
        ("numCompletedSamples", c_size_t),
    ]


class _PmGetSampleInfoParams(Structure):
    _fields_ = [
        ("structSize", c_size_t), ("pPriv", c_void_p),
        ("pPmSamplingObject", c_void_p), ("pCounterDataImage", c_void_p),
        ("counterDataImageSize", c_size_t), ("sampleIndex", c_size_t),
        ("startTimestamp", c_uint64), ("endTimestamp", c_uint64),
    ]


class _HostInitParams(Structure):
    _fields_ = [
        ("structSize", c_size_t), ("pPriv", c_void_p),
        ("profilerType", c_int), ("pChipName", c_char_p),
        ("pCounterAvailabilityImage", c_void_p), ("pHostObject", c_void_p),
        ("pCounterDataImage", c_void_p),
    ]


class _HostDeinitParams(Structure):
    _fields_ = [("structSize", c_size_t), ("pPriv", c_void_p), ("pHostObject", c_void_p)]


class _HostConfigAddMetricsParams(Structure):
    _fields_ = [
        ("structSize", c_size_t), ("pPriv", c_void_p),
        ("pHostObject", c_void_p), ("ppMetricNames", POINTER(c_char_p)),
        ("numMetrics", c_size_t),
    ]


class _HostGetConfigSizeParams(Structure):
    _fields_ = [
        ("structSize", c_size_t), ("pPriv", c_void_p),
        ("pHostObject", c_void_p), ("configImageSize", c_size_t),
    ]


class _HostGetConfigImageParams(Structure):
    _fields_ = [
        ("structSize", c_size_t), ("pPriv", c_void_p),
        ("pHostObject", c_void_p), ("configImageSize", c_size_t),
        ("pConfigImage", c_void_p),
    ]


class _HostGetNumOfPassesParams(Structure):
    _fields_ = [
        ("structSize", c_size_t), ("pPriv", c_void_p),
        ("configImageSize", c_size_t), ("pConfigImage", c_void_p),
        ("numOfPasses", c_size_t),
    ]


class _HostEvaluateParams(Structure):
    _fields_ = [
        ("structSize", c_size_t), ("pPriv", c_void_p),
        ("pHostObject", c_void_p), ("pCounterDataImage", c_void_p),
        ("counterDataImageSize", c_size_t), ("rangeIndex", c_size_t),
        ("ppMetricNames", POINTER(c_char_p)), ("numMetrics", c_size_t),
        ("pMetricValues", POINTER(c_double)),
    ]


def _load_libcupti() -> ctypes.CDLL | None:
    if os.name == "nt":
        return None
    env_path = os.environ.get("MODELTAPE_CUPTI_LIB")
    cands = ((env_path,) if env_path else ()) + _LIBCUPTI_CANDIDATES
    for cand in cands:
        try:
            lib = ctypes.CDLL(cand)
            if hasattr(lib, "cuptiPmSamplingEnable") and hasattr(lib, "cuptiProfilerHostInitialize"):
                return lib
        except OSError:
            continue
    return None


def _unavailable_telemetry(status: str, reason: str, chip_name: str = "") -> dict[str, Any]:
    return {
        "available": False,
        "status": status,
        "reason": reason,
        "chip_name": chip_name,
        "l2_util_pct": None,
        "l2_hit_rate_pct": None,
        "l2_bw_gbps": None,
        "l2_miss_bw_gbps": None,
        "l2_amplification": None,
        "dram_bw_gbps": None,
        "dram_util_pct": None,
        "dram_rx_gbps": None,
        "dram_tx_gbps": None,
        "dram_bw_source": None,
        "tensor_pipe_util_pct": None,
        "hmma_pipe_util_pct": None,
        "imma_pipe_util_pct": None,
        "sm_clock_mhz": None,
        "max_sm_clock_mhz": GB10_MAX_SM_CLOCK_MHZ,
        "clock_ratio_pct": None,
        "tfu_pct": None,
        "num_samples": 0,
        "overflow": False,
        "sampling_interval_ms": 0.0,
        "metrics_collected": [],
        "samples": [],
    }
