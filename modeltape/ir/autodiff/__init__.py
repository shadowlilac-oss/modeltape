"""Reverse-mode SSA autodiff pass."""
from modeltape.ir.autodiff.backward import BackwardContext, build_backward
__all__ = ["BackwardContext", "build_backward"]
