"""Backwards-compatible public facade re-exporting ModelTape profiler modules."""

from __future__ import annotations

from modeltape.profile.analysis.cost_model import (
    NodeCostInfo,
    analyze_graph_costs,
    compute_node_flops_and_bytes,
    infer_active_precision,
)
from modeltape.profile.analysis.diagnostics import build_diagnostics
from modeltape.profile.export.graph_export import serialize_ir_graph
from modeltape.profile.analysis.hw_spec import (
    BREAKDOWN_META,
    GB10_GRACE_CORES,
    GB10_NUM_SMS,
    GB10_PEAK_BW_GBPS,
    GB10_PEAK_TFLOPS,
    GB10_ROOFLINE_CEILINGS,
    GB10_SM121A_SPEC,
    GB10_SMEM_PER_SM_KB,
    GB10_UNIFIED_RAM_BYTES,
    SCHEMA_VERSION,
)
from modeltape.profile.analysis.kpis import build_op_profile_and_roofline, compute_step_kpis
from modeltape.profile.export.memory_view import serialize_memory_plan
from modeltape.profile.export.payload import assemble_profile_payload, save_profile_json
from modeltape.profile.analysis.scopes import NodeScopeInfo, infer_node_scopes
from modeltape.profile.session import ProfileSession, export_graph_profile
from modeltape.profile.timer import _CudaEventTimer

__all__ = [
    "BREAKDOWN_META", "GB10_GRACE_CORES", "GB10_NUM_SMS", "GB10_PEAK_BW_GBPS",
    "GB10_PEAK_TFLOPS", "GB10_ROOFLINE_CEILINGS", "GB10_SM121A_SPEC",
    "GB10_SMEM_PER_SM_KB", "GB10_UNIFIED_RAM_BYTES", "SCHEMA_VERSION",
    "NodeCostInfo", "NodeScopeInfo", "ProfileSession", "_CudaEventTimer",
    "analyze_graph_costs", "assemble_profile_payload", "build_diagnostics",
    "build_op_profile_and_roofline", "compute_node_flops_and_bytes", "compute_step_kpis",
    "export_graph_profile", "infer_active_precision", "infer_node_scopes",
    "save_profile_json", "serialize_ir_graph", "serialize_memory_plan",
]
