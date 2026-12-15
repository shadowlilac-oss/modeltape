"""ModelTape XProf — Zero-Overhead GB10 SM121A Profiler, TensorBoard Plugin & Classic Model Graph Explorer."""

from __future__ import annotations

from modeltape.profile.hw_spec import (
    GB10_PEAK_BW_GBPS,
    GB10_PEAK_TFLOPS,
    GB10_SM121A_SPEC,
    GB10_UNIFIED_RAM_BYTES,
)
from modeltape.profile.server import create_standalone_server, serve
from modeltape.profile.session import ProfileSession, export_graph_profile
from modeltape.profile.store import ProfileStore
from modeltape.profile.tb_plugin import (
    PLUGIN_NAME,
    ModelTapeXProfPlugin,
    ModelTapeXProfPluginLoader,
)

__all__ = [
    "GB10_PEAK_BW_GBPS",
    "GB10_PEAK_TFLOPS",
    "GB10_SM121A_SPEC",
    "GB10_UNIFIED_RAM_BYTES",
    "PLUGIN_NAME",
    "ModelTapeXProfPlugin",
    "ModelTapeXProfPluginLoader",
    "ProfileSession",
    "ProfileStore",
    "create_standalone_server",
    "export_graph_profile",
    "serve",
]
