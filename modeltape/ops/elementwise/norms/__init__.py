"""SM121A launchers for standalone RMSNorm, LayerNorm, and fused Residual+RMSNorm (fwd + bwd)."""

from __future__ import annotations

from modeltape.ops.elementwise.norms.common import (
    SM121A_NUM_SMS,
    _cast_or_copy_f32_grad,
    _norm_bwd_grid,
    _resolve_ruiz_ptrs,
    _rmsnorm_tpb,
)
from modeltape.ops.elementwise.norms.layernorm import launch_layernorm_bwd, launch_layernorm_fwd
from modeltape.ops.elementwise.norms.rmsnorm import (
    launch_res_rmsnorm_bwd,
    launch_res_rmsnorm_fwd,
    launch_rmsnorm_bwd,
    launch_rmsnorm_fwd,
    prepare_norms,
)

__all__ = [
    "SM121A_NUM_SMS",
    "_cast_or_copy_f32_grad",
    "_norm_bwd_grid",
    "_resolve_ruiz_ptrs",
    "_rmsnorm_tpb",
    "launch_layernorm_bwd",
    "launch_layernorm_fwd",
    "launch_res_rmsnorm_bwd",
    "launch_res_rmsnorm_fwd",
    "launch_rmsnorm_bwd",
    "launch_rmsnorm_fwd",
    "prepare_norms",
]
