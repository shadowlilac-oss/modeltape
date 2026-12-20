"""Zero-dependency ctypes binding to CUDA 13 CUPTI PM Sampling for live hardware telemetry.

Collects L2 cache utilization, L2 sector hit rate, L2 bandwidth, unified LPDDR5X (C2C) or
discrete DRAM bandwidth, Tensor Core pipe utilization, actual SM clock frequency, and
hardware TFU in a single asynchronous pass with zero kernel replay and zero PyTorch imports.
"""

from __future__ import annotations

import ctypes
import math
from ctypes import byref, c_char_p, c_double, c_int, c_uint8, c_void_p
from typing import Any

from modeltape.profile.analysis.hw_spec import GB10_MAX_SM_CLOCK_MHZ, GB10_PEAK_BW_GBPS
from modeltape.profile.cupti_ffi import (
    _CANDIDATE_METRICS,
    _CUPTI_APPEND_KEEP_LATEST,
    _CUPTI_APPEND_KEEP_OLDEST,
    _CUPTI_ERROR_INSUFFICIENT_PRIVILEGES,
    _CUPTI_PROFILER_TYPE_PM_SAMPLING,
    _CUPTI_SUCCESS,
    _CUPTI_TRIGGER_GPU_SYSCLK_INTERVAL,
    _CUPTI_TRIGGER_GPU_TIME_INTERVAL,
    _DECODE_STRUCT_SIZE,
    _LIBCUPTI_CANDIDATES,
    _DeviceGetChipNameParams,
    _HostConfigAddMetricsParams,
    _HostDeinitParams,
    _HostEvaluateParams,
    _HostGetConfigImageParams,
    _HostGetConfigSizeParams,
    _HostGetNumOfPassesParams,
    _HostInitParams,
    _PmCounterDataInitParams,
    _PmDecodeDataParams,
    _PmEnableParams,
    _PmGetCounterAvailParams,
    _PmGetCounterDataInfoParams,
    _PmGetCounterDataSizeParams,
    _PmGetSampleInfoParams,
    _PmObjParams,
    _PmSetConfigParams,
    _ProfilerDeinitParams,
    _ProfilerInitParams,
    _load_libcupti,
    _unavailable_telemetry,
)
from modeltape.profile.cupti_metrics import extract_telemetry_point, summarize_telemetry_samples


class CuptiPmSampler:
    """Single-pass asynchronous CUPTI PM Sampling collector for live profiled steps."""

    def __init__(
        self,
        device_index: int = 0,
        *,
        sampling_interval_ns: int = 2_000_000,  # 2 ms default -> 500 samples/s (covers 16 s steps cleanly)
        max_samples: int = 8192,
        hw_buffer_bytes: int = 32 * 1024 * 1024,
        max_sm_clock_mhz: float = GB10_MAX_SM_CLOCK_MHZ,
        peak_bw_gbps: float = GB10_PEAK_BW_GBPS,
    ) -> None:
        self.device_index = int(device_index)
        self.sampling_interval_ns = int(sampling_interval_ns)
        self.max_samples = int(max_samples)
        self.hw_buffer_bytes = int(hw_buffer_bytes)
        self.max_sm_clock_mhz = float(max_sm_clock_mhz)
        self.peak_bw_gbps = float(peak_bw_gbps)

        self._lib: ctypes.CDLL | None = None
        self._profiler_inited = False
        self._pm_obj: c_void_p | None = None
        self._host_obj: c_void_p | None = None
        self._chip_name: str = ""
        self._avail_buf: Any = None
        self._config_buf: Any = None
        self._cd_buf: Any = None
        self._cd_size: int = 0
        self._metrics: list[str] = []
        self._metric_c_arr: Any = None
        self._running = False

        self.available = False
        self.status = "uninitialized"
        self.reason = "Not attached"

    def _result_str(self, code: int) -> str:
        if self._lib is None or not hasattr(self._lib, "cuptiGetResultString"):
            return f"CUPTI_ERROR_{code}"
        ptr = c_char_p()
        self._lib.cuptiGetResultString(c_int(code), byref(ptr))
        return ptr.value.decode("utf-8", errors="replace") if ptr.value else f"CUPTI_ERROR_{code}"

    def _make_metric_array(self, names: list[str]) -> Any:
        arr_t = c_char_p * len(names)
        return arr_t(*[n.encode("utf-8") for n in names])

    def _try_build_config(self, names: list[str], *, apply_to_device: bool) -> tuple[c_void_p | None, Any | None]:
        assert self._lib is not None and self._pm_obj is not None
        hp = _HostInitParams()
        hp.structSize = ctypes.sizeof(_HostInitParams)
        hp.profilerType = _CUPTI_PROFILER_TYPE_PM_SAMPLING
        hp.pChipName = self._chip_name.encode("utf-8")
        hp.pCounterAvailabilityImage = ctypes.cast(self._avail_buf, c_void_p) if self._avail_buf is not None else None
        if self._lib.cuptiProfilerHostInitialize(byref(hp)) != _CUPTI_SUCCESS:
            return None, None
        host_obj = c_void_p(hp.pHostObject)

        def _cleanup() -> tuple[None, None]:
            dp = _HostDeinitParams(structSize=ctypes.sizeof(_HostDeinitParams), pHostObject=host_obj)
            self._lib.cuptiProfilerHostDeinitialize(byref(dp))
            return None, None

        c_arr = self._make_metric_array(names)
        addp = _HostConfigAddMetricsParams(
            structSize=ctypes.sizeof(_HostConfigAddMetricsParams),
            pHostObject=host_obj, ppMetricNames=c_arr, numMetrics=len(names),
        )
        if self._lib.cuptiProfilerHostConfigAddMetrics(byref(addp)) != _CUPTI_SUCCESS:
            return _cleanup()

        szp = _HostGetConfigSizeParams(structSize=ctypes.sizeof(_HostGetConfigSizeParams), pHostObject=host_obj)
        if self._lib.cuptiProfilerHostGetConfigImageSize(byref(szp)) != _CUPTI_SUCCESS or szp.configImageSize == 0:
            return _cleanup()

        cfg_buf = (c_uint8 * szp.configImageSize)()
        imgp = _HostGetConfigImageParams(
            structSize=ctypes.sizeof(_HostGetConfigImageParams),
            pHostObject=host_obj, configImageSize=szp.configImageSize, pConfigImage=ctypes.cast(cfg_buf, c_void_p),
        )
        if self._lib.cuptiProfilerHostGetConfigImage(byref(imgp)) != _CUPTI_SUCCESS:
            return _cleanup()

        np = _HostGetNumOfPassesParams(
            structSize=ctypes.sizeof(_HostGetNumOfPassesParams),
            configImageSize=szp.configImageSize, pConfigImage=ctypes.cast(cfg_buf, c_void_p),
        )
        if self._lib.cuptiProfilerHostGetNumOfPasses(byref(np)) != _CUPTI_SUCCESS or np.numOfPasses != 1:
            return _cleanup()

        if apply_to_device:
            scp = _PmSetConfigParams(
                structSize=ctypes.sizeof(_PmSetConfigParams),
                pPmSamplingObject=self._pm_obj,
                configSize=szp.configImageSize,
                pConfig=ctypes.cast(cfg_buf, c_void_p),
                hardwareBufferSize=self.hw_buffer_bytes,
                samplingInterval=self.sampling_interval_ns,
                triggerMode=_CUPTI_TRIGGER_GPU_TIME_INTERVAL,
                hwBufferAppendMode=_CUPTI_APPEND_KEEP_OLDEST,
            )
            r = self._lib.cuptiPmSamplingSetConfig(byref(scp))
            if r != _CUPTI_SUCCESS:
                scp.triggerMode = _CUPTI_TRIGGER_GPU_SYSCLK_INTERVAL
                scp.samplingInterval = max(100_000, self.sampling_interval_ns // 2)
                r = self._lib.cuptiPmSamplingSetConfig(byref(scp))
            if r != _CUPTI_SUCCESS:
                return _cleanup()
        return host_obj, cfg_buf

    def attach(self) -> bool:
        """Initialize CUPTI PM Sampling and select maximal 1-pass metric set. Never raises."""
        if self.available:
            return True
        lib = _load_libcupti()
        if lib is None:
            self.status = "library_not_found"
            self.reason = "libcupti.so with CUDA 13 PM Sampling API not found"
            return False
        self._lib = lib

        try:
            init_p = _ProfilerInitParams(structSize=ctypes.sizeof(_ProfilerInitParams))
            r = lib.cuptiProfilerInitialize(byref(init_p))
            if r != _CUPTI_SUCCESS:
                self.status = "init_failed"
                self.reason = f"cuptiProfilerInitialize failed: {self._result_str(r)}"
                return False
            self._profiler_inited = True

            chip_p = _DeviceGetChipNameParams(
                structSize=ctypes.sizeof(_DeviceGetChipNameParams), deviceIndex=self.device_index
            )
            r = lib.cuptiDeviceGetChipName(byref(chip_p))
            if r != _CUPTI_SUCCESS or not chip_p.pChipName:
                self.status = "chip_query_failed"
                self.reason = f"cuptiDeviceGetChipName failed: {self._result_str(r)}"
                self.close()
                return False
            self._chip_name = chip_p.pChipName.decode("utf-8", errors="replace")

            en_p = _PmEnableParams(structSize=ctypes.sizeof(_PmEnableParams), deviceIndex=self.device_index)
            r = lib.cuptiPmSamplingEnable(byref(en_p))
            if r == _CUPTI_ERROR_INSUFFICIENT_PRIVILEGES:
                self.status = "insufficient_privileges"
                self.reason = (
                    "NVIDIA performance counters require admin privileges "
                    "(run container with --cap-add=SYS_ADMIN or set NVreg_RestrictProfilingToAdminUsers=0)"
                )
                self.close()
                return False
            if r != _CUPTI_SUCCESS:
                self.status = "enable_failed"
                self.reason = f"cuptiPmSamplingEnable failed: {self._result_str(r)}"
                self.close()
                return False
            self._pm_obj = c_void_p(en_p.pPmSamplingObject)

            av_p = _PmGetCounterAvailParams(
                structSize=ctypes.sizeof(_PmGetCounterAvailParams), deviceIndex=self.device_index
            )
            r = lib.cuptiPmSamplingGetCounterAvailability(byref(av_p))
            if r == _CUPTI_SUCCESS and av_p.counterAvailabilityImageSize > 0:
                av_buf = (c_uint8 * av_p.counterAvailabilityImageSize)()
                av_p.pCounterAvailabilityImage = ctypes.cast(av_buf, c_void_p)
                if lib.cuptiPmSamplingGetCounterAvailability(byref(av_p)) == _CUPTI_SUCCESS:
                    self._avail_buf = av_buf

            selected: list[str] = []
            for metric in _CANDIDATE_METRICS:
                trial = selected + [metric]
                h_obj, _ = self._try_build_config(trial, apply_to_device=False)
                if h_obj is not None:
                    dp = _HostDeinitParams(structSize=ctypes.sizeof(_HostDeinitParams), pHostObject=h_obj)
                    lib.cuptiProfilerHostDeinitialize(byref(dp))
                    selected = trial

            if not selected:
                self.status = "no_supported_metrics"
                self.reason = f"No single-pass PM sampling metrics available on chip {self._chip_name}"
                self.close()
                return False

            host_obj, cfg_buf = self._try_build_config(selected, apply_to_device=True)
            if host_obj is None:
                self.status = "config_failed"
                self.reason = "Failed to finalize CUPTI PM sampling config"
                self.close()
                return False

            self._host_obj = host_obj
            self._config_buf = cfg_buf
            self._metrics = selected
            self._metric_c_arr = self._make_metric_array(selected)

            cds_p = _PmGetCounterDataSizeParams(
                structSize=ctypes.sizeof(_PmGetCounterDataSizeParams),
                pPmSamplingObject=self._pm_obj,
                pMetricNames=self._metric_c_arr,
                numMetrics=len(selected),
                maxSamples=self.max_samples,
            )
            r = lib.cuptiPmSamplingGetCounterDataSize(byref(cds_p))
            if r != _CUPTI_SUCCESS or cds_p.counterDataSize == 0:
                self.status = "counter_data_size_failed"
                self.reason = f"cuptiPmSamplingGetCounterDataSize failed: {self._result_str(r)}"
                self.close()
                return False

            self._cd_size = int(cds_p.counterDataSize)
            self._cd_buf = (c_uint8 * self._cd_size)()
            self.available = True
            self.status = "ok"
            self.reason = ""
            return True
        except Exception as exc:
            self.status = "error"
            self.reason = str(exc)
            self.close()
            return False

    def start(self) -> bool:
        """Reset counter data image and begin asynchronous hardware PM sampling."""
        if not self.available or self._lib is None or self._pm_obj is None:
            return False
        try:
            cdi_p = _PmCounterDataInitParams(
                structSize=ctypes.sizeof(_PmCounterDataInitParams),
                pPmSamplingObject=self._pm_obj,
                counterDataSize=self._cd_size,
                pCounterData=ctypes.cast(self._cd_buf, c_void_p),
            )
            if self._lib.cuptiPmSamplingCounterDataImageInitialize(byref(cdi_p)) != _CUPTI_SUCCESS:
                return False
            st_p = _PmObjParams(structSize=ctypes.sizeof(_PmObjParams), pPmSamplingObject=self._pm_obj)
            if self._lib.cuptiPmSamplingStart(byref(st_p)) != _CUPTI_SUCCESS:
                return False
            self._running = True
            return True
        except Exception:
            self._running = False
            return False

    def stop_and_collect(self) -> dict[str, Any]:
        """Stop hardware PM sampling, decode samples, and return structured telemetry dict."""
        if not self.available:
            return _unavailable_telemetry(self.status, self.reason, self._chip_name)
        if not self._running or self._lib is None or self._pm_obj is None or self._host_obj is None:
            return _unavailable_telemetry("not_running", "CUPTI PM sampler was not active during step", self._chip_name)
        self._running = False
        try:
            sp_p = _PmObjParams(structSize=ctypes.sizeof(_PmObjParams), pPmSamplingObject=self._pm_obj)
            self._lib.cuptiPmSamplingStop(byref(sp_p))

            dec_p = _PmDecodeDataParams(
                structSize=_DECODE_STRUCT_SIZE,
                pPmSamplingObject=self._pm_obj,
                pCounterDataImage=ctypes.cast(self._cd_buf, c_void_p),
                counterDataImageSize=self._cd_size,
            )
            r = self._lib.cuptiPmSamplingDecodeData(byref(dec_p))
            if r != _CUPTI_SUCCESS:
                return _unavailable_telemetry(
                    "decode_failed", f"cuptiPmSamplingDecodeData: {self._result_str(r)}", self._chip_name
                )

            info_p = _PmGetCounterDataInfoParams(
                structSize=ctypes.sizeof(_PmGetCounterDataInfoParams),
                pCounterDataImage=ctypes.cast(self._cd_buf, c_void_p),
                counterDataImageSize=self._cd_size,
            )
            r = self._lib.cuptiPmSamplingGetCounterDataInfo(byref(info_p))
            if r != _CUPTI_SUCCESS:
                return _unavailable_telemetry(
                    "info_failed", f"cuptiPmSamplingGetCounterDataInfo: {self._result_str(r)}", self._chip_name
                )

            n_pop = int(info_p.numPopulatedSamples)
            if n_pop <= 0:
                return _unavailable_telemetry(
                    "no_samples", "Zero PM samples captured (step shorter than sampling interval)", self._chip_name
                )

            n_m = len(self._metrics)
            vals_arr = (c_double * n_m)()
            idx_map = {name: i for i, name in enumerate(self._metrics)}

            raw_samples: list[tuple[int, int, dict[str, float]]] = []
            for s_idx in range(n_pop):
                si_p = _PmGetSampleInfoParams(
                    structSize=ctypes.sizeof(_PmGetSampleInfoParams),
                    pPmSamplingObject=self._pm_obj,
                    pCounterDataImage=ctypes.cast(self._cd_buf, c_void_p),
                    counterDataImageSize=self._cd_size,
                    sampleIndex=s_idx,
                )
                if self._lib.cuptiPmSamplingCounterDataGetSampleInfo(byref(si_p)) != _CUPTI_SUCCESS:
                    continue
                t0 = int(si_p.startTimestamp)
                t1 = int(si_p.endTimestamp)
                # CUPTI emits a warmup marker sample with startTimestamp == 0; skip it when other samples exist
                if t0 == 0 and n_pop > 1:
                    continue
                if t1 <= t0:
                    continue
                ev_p = _HostEvaluateParams(
                    structSize=ctypes.sizeof(_HostEvaluateParams),
                    pHostObject=self._host_obj,
                    pCounterDataImage=ctypes.cast(self._cd_buf, c_void_p),
                    counterDataImageSize=self._cd_size,
                    rangeIndex=s_idx,
                    ppMetricNames=self._metric_c_arr,
                    numMetrics=n_m,
                    pMetricValues=vals_arr,
                )
                if self._lib.cuptiProfilerHostEvaluateToGpuValues(byref(ev_p)) != _CUPTI_SUCCESS:
                    continue
                row = {
                    name: float(vals_arr[i])
                    for name, i in idx_map.items()
                    if math.isfinite(float(vals_arr[i]))
                }
                raw_samples.append((t0, t1, row))

            if not raw_samples:
                return _unavailable_telemetry(
                    "no_valid_samples", "No valid timestamped PM samples decoded", self._chip_name
                )

            return self._summarize_samples(raw_samples, bool(dec_p.overflow))
        except Exception as exc:
            return _unavailable_telemetry("collect_error", str(exc), self._chip_name)

    def _extract_point(self, row: dict[str, float]) -> dict[str, float | None]:
        return extract_telemetry_point(row, self.peak_bw_gbps)

    def _summarize_samples(
        self, raw_samples: list[tuple[int, int, dict[str, float]]], overflow: bool
    ) -> dict[str, Any]:
        return summarize_telemetry_samples(
            raw_samples,
            overflow,
            chip_name=self._chip_name,
            metrics=self._metrics,
            max_sm_clock_mhz=self.max_sm_clock_mhz,
            peak_bw_gbps=self.peak_bw_gbps,
            sampling_interval_ns=self.sampling_interval_ns,
        )

    def unavailable_snapshot(self) -> dict[str, Any]:
        return _unavailable_telemetry(self.status, self.reason, self._chip_name)

    def close(self) -> None:
        lib = self._lib
        if lib is not None:
            try:
                if self._running and self._pm_obj is not None:
                    sp_p = _PmObjParams(structSize=ctypes.sizeof(_PmObjParams), pPmSamplingObject=self._pm_obj)
                    lib.cuptiPmSamplingStop(byref(sp_p))
                if self._host_obj is not None:
                    dp = _HostDeinitParams(structSize=ctypes.sizeof(_HostDeinitParams), pHostObject=self._host_obj)
                    lib.cuptiProfilerHostDeinitialize(byref(dp))
                if self._pm_obj is not None:
                    dis_p = _PmObjParams(structSize=ctypes.sizeof(_PmObjParams), pPmSamplingObject=self._pm_obj)
                    lib.cuptiPmSamplingDisable(byref(dis_p))
                if self._profiler_inited:
                    deinit_p = _ProfilerDeinitParams(structSize=ctypes.sizeof(_ProfilerDeinitParams))
                    lib.cuptiProfilerDeInitialize(byref(deinit_p))
            except Exception:
                pass
        self._running = False
        self._host_obj = None
        self._pm_obj = None
        self._profiler_inited = False
        self._config_buf = None
        self._cd_buf = None
        self._avail_buf = None
        self.available = False


__all__ = [
    "CuptiPmSampler",
    "_CANDIDATE_METRICS",
    "_CUPTI_APPEND_KEEP_LATEST",
    "_CUPTI_APPEND_KEEP_OLDEST",
    "_CUPTI_ERROR_INSUFFICIENT_PRIVILEGES",
    "_CUPTI_PROFILER_TYPE_PM_SAMPLING",
    "_CUPTI_SUCCESS",
    "_CUPTI_TRIGGER_GPU_SYSCLK_INTERVAL",
    "_CUPTI_TRIGGER_GPU_TIME_INTERVAL",
    "_LIBCUPTI_CANDIDATES",
    "_load_libcupti",
    "_unavailable_telemetry",
]
