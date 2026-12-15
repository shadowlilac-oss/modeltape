"""Thin re-export shim for WeightLoader & WeightExporter (implementation lives in `modeltape.weights`)."""

from __future__ import annotations

from modeltape.weights.quant.calib import _CalibStage, _CalibStreamer, _normalize_calib_batches, _partition_forward_stages
from modeltape.weights.exporter import WeightExporter, _iter_file_chunks, _iter_gpu_chunks
from modeltape.weights.quant.expr import WeightExpr, _apply_gpu_ops, _estimate_ops_scratch_bytes
from modeltape.weights.quant.kernels import WEIGHT_KERNEL_MODULES, _WeightQuantKernels, dequant_param_to_bf16_gpu
from modeltape.weights.loader import WeightLoader
from modeltape.weights.quant.specs import (
    _Fp8Spec,
    _Mxfp4Spec,
    _Nvfp4Spec,
    _infer_fp8_spec,
    _infer_mxfp4_spec,
    _infer_nvfp4_spec,
)
from modeltape.weights.quant.staging import _GpuStagingBuffer, _compute_tensor_scale, _sweep_bounds

__all__ = [
    "WEIGHT_KERNEL_MODULES", "WeightExporter", "WeightExpr", "WeightLoader",
    "_CalibStage", "_CalibStreamer", "_Fp8Spec", "_GpuStagingBuffer", "_Mxfp4Spec", "_Nvfp4Spec",
    "_WeightQuantKernels", "_apply_gpu_ops", "_compute_tensor_scale", "_estimate_ops_scratch_bytes",
    "_infer_fp8_spec", "_infer_mxfp4_spec", "_infer_nvfp4_spec", "_iter_file_chunks", "_iter_gpu_chunks",
    "_normalize_calib_batches", "_partition_forward_stages", "_sweep_bounds", "dequant_param_to_bf16_gpu",
]
