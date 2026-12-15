"""Compile-time reverse-mode autodiff over the SSA IRGraph (supports @recompute, shared looped weights, collectives)."""

from __future__ import annotations

from typing import Callable

from modeltape.ir.graph import IRGraph, Node, Value, numel
from modeltape.ir.ops import OpKind
from modeltape.ir.autodiff.vjp_rules import emit_node_vjp


def _is_float_dtype(dt: str) -> bool:
    return dt in ("bf16", "f16", "f32", "fp8", "fp6", "fp4")


def _emit_grad_accum(graph: IRGraph, acc: Value | None, delta: Value, stage: int) -> Value:
    if acc is None:
        return delta
    return graph.emit(
        OpKind.GRAD_ACCUM,
        (acc, delta),
        [(f"acc_{delta.name}", delta.shape, delta.dtype)],
        stage=stage,
        is_backward=True,
    ).outputs[0]


class BackwardContext:
    """Mutable state for reverse-mode autodiff: cotangents, @recompute replay, and unbroadcasting."""

    def __init__(self, graph: IRGraph, fwd_nodes: list[Node], grads: dict[int, Value]) -> None:
        self.graph = graph
        self.grads = grads
        self.const_val_ids: set[int] = {
            o.id for nd in fwd_nodes if nd.op == OpKind.CONSTANT for o in nd.outputs
        }
        # Group contiguous @recompute scopes so we can re-emit their forward slice right before backward!
        self.recomp_slices: dict[str, list[Node]] = {}
        for nd in fwd_nodes:
            if nd.recompute_group is not None:
                self.recomp_slices.setdefault(nd.recompute_group, []).append(nd)
        self.recomputed_val_map: dict[int, Value] = {}
        self.recomputed_groups_done: set[str] = set()

    def needs_grad(self, v: Value) -> bool:
        if not _is_float_dtype(v.dtype):
            return False
        if v.id in self.const_val_ids:
            return False
        if v.is_param and v.param_name is not None:
            p = self.graph.params.get(v.param_name)
            if p is not None and not p.requires_grad:
                return False
        return True

    def unbroadcast(self, dv: Value, target_shape: tuple[int, ...], target_dtype: str, stage: int) -> Value:
        cur = dv
        if cur.shape != target_shape:
            if numel(cur.shape) == numel(target_shape):
                cur = self.graph.emit(
                    OpKind.VIEW, (cur,), [(f"ubv_{cur.name}", target_shape, cur.dtype)],
                    attrs={"shape": target_shape}, stage=stage, is_backward=True,
                ).outputs[0]
            elif target_shape == ():
                cur = self.graph.emit(
                    OpKind.REDUCE_SUM, (cur,), [(f"ubs_{cur.name}", (), cur.dtype)],
                    attrs={"dim": None, "keepdim": False}, stage=stage, is_backward=True,
                ).outputs[0]
            else:
                while len(cur.shape) > len(target_shape):
                    next_sh = cur.shape[1:]
                    cur = self.graph.emit(
                        OpKind.REDUCE_SUM, (cur,), [(f"ub0_{cur.name}", next_sh, cur.dtype)],
                        attrs={"dim": 0, "keepdim": False}, stage=stage, is_backward=True,
                    ).outputs[0]
                for ax, (cs, ts) in enumerate(zip(cur.shape, target_shape)):
                    if ts == 1 and cs > 1:
                        sh_list = list(cur.shape)
                        sh_list[ax] = 1
                        cur = self.graph.emit(
                            OpKind.REDUCE_SUM, (cur,), [(f"ub{ax}_{cur.name}", tuple(sh_list), cur.dtype)],
                            attrs={"dim": ax, "keepdim": True}, stage=stage, is_backward=True,
                        ).outputs[0]
        if cur.dtype != target_dtype:
            cur = self.graph.emit(
                OpKind.CAST, (cur,), [(f"ubc_{cur.name}", cur.shape, target_dtype)],
                attrs={"dtype": target_dtype}, stage=stage, is_backward=True,
            ).outputs[0]
        return cur

    def resolve_val(self, v: Value) -> Value:
        return self.recomputed_val_map.get(v.id, v)

    def maybe_recompute(self, group: str | None) -> None:
        if group is None or group in self.recomputed_groups_done:
            return
        self.recomputed_groups_done.add(group)
        # Re-emit forward nodes in this @recompute group using boundary inputs
        for orig in self.recomp_slices[group]:
            remapped_in = tuple(self.resolve_val(v) for v in orig.inputs)
            out_specs = [(f"rc_{o.name}", o.shape, o.dtype) for o in orig.outputs]
            cloned = self.graph.emit(
                orig.op,
                remapped_in,
                out_specs,
                attrs={**orig.attrs, "_recomputed": True},
                stream=orig.stream,
                recompute_group=None,
                stage=orig.stage,
                is_backward=True,
            )
            for old_o, new_o in zip(orig.outputs, cloned.outputs):
                self.recomputed_val_map[old_o.id] = new_o

    def add_grad(self, v: Value, dv: Value, stage: int) -> None:
        if not self.needs_grad(v):
            return
        if dv.dtype != v.dtype:
            dv = self.graph.emit(
                OpKind.CAST, (dv,), [(f"gc_{dv.name}", dv.shape, v.dtype)],
                attrs={"dtype": v.dtype}, stage=stage, is_backward=True,
            ).outputs[0]
        self.grads[v.id] = _emit_grad_accum(self.graph, self.grads.get(v.id), dv, stage)

    def make_req_grad(self, nd: Node, out_grads: list[Value | None]) -> Callable[[int], Value]:
        """Return helper that fills missing multi-output grads with zero constant if a sibling is live."""
        st = nd.stage

        def req_g(idx: int) -> Value:
            g = out_grads[idx]
            if g is not None:
                return g
            o = nd.outputs[idx]
            return self.graph.emit(
                OpKind.CONSTANT, (), [(f"zero_{o.name}", o.shape, o.dtype)],
                attrs={"value": 0.0}, stage=st, is_backward=True,
            ).outputs[0]

        return req_g


def build_backward(graph: IRGraph) -> IRGraph:
    """Append exact reverse-mode backward nodes to `graph` (with @recompute replay & shared-param accumulation)."""
    fwd_nodes = list(graph.nodes)
    if not graph.outputs:
        return graph

    # Seed upstream cotangent = 1.0 on scalar loss output
    loss_val = graph.outputs[0]
    seed = graph.emit(
        OpKind.CONSTANT,
        (),
        [("d_loss", loss_val.shape, loss_val.dtype)],
        attrs={"value": 1.0},
        stage=fwd_nodes[-1].stage if fwd_nodes else 0,
        is_backward=True,
    ).outputs[0]

    ctx = BackwardContext(graph, fwd_nodes, {loss_val.id: seed})

    # Walk forward nodes in reverse topological order
    for nd in reversed(fwd_nodes):
        out_grads = [ctx.grads.get(o.id) for o in nd.outputs]
        if not any(g is not None for g in out_grads):
            continue

        # stop_grad / detach: drop upstream cotangent immediately (do not propagate or trigger recompute)
        if nd.op == OpKind.STOP_GRAD:
            continue

        if nd.recompute_group is not None:
            ctx.maybe_recompute(nd.recompute_group)

        ins = tuple(ctx.resolve_val(v) for v in nd.inputs)
        outs = tuple(ctx.resolve_val(o) for o in nd.outputs)
        req_g = ctx.make_req_grad(nd, out_grads)
        emit_node_vjp(ctx, nd, ins, outs, out_grads, req_g)

    # Record final parameter & input gradients (skip requires_grad=False buffers!)
    for pname, pval in graph.param_values.items():
        if not graph.params[pname].requires_grad:
            continue
        if pval.id in ctx.grads:
            g = ctx.grads[pval.id]
            g.is_grad = True
            g.grad_of_param = pname
            graph.param_grads[pname] = g

    for iv in graph.inputs:
        if iv.id in ctx.grads:
            graph.input_grads[iv.name] = ctx.grads[iv.id]

    return graph


__all__ = ["BackwardContext", "build_backward"]
