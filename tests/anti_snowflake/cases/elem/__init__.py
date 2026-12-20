"""Anti-Snowflake Elementwise, Norms, RoPE, Fused Attention Graph, SwiGLU & CE subpackage."""

from __future__ import annotations

from tests.anti_snowflake.cases.elem.norms_ce import cliff_norms_ce, stress_norms_ce
from tests.anti_snowflake.cases.elem.rope_cliff import cliff_rope_and_fused_attn
from tests.anti_snowflake.cases.elem.rope_stress import stress_rope_and_fused_attn


def stress_elem() -> None:
    stress_norms_ce()
    stress_rope_and_fused_attn()


def cliff_elem() -> None:
    cliff_norms_ce()
    cliff_rope_and_fused_attn()


__all__ = ["cliff_elem", "stress_elem"]
