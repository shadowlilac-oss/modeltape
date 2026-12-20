"""Flat SSA IR graph, Values, Params, and Nodes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from modeltape.dist.spec import ShardSpec, StreamId
from modeltape.ir.ops import OpKind

DTYPE_BYTES: dict[str, int] = {
    "f32": 4,
    "bf16": 2,
    "f16": 2,
    "i32": 4,
    "i64": 8,
    "fp8": 1,
    "u8": 1,
    "bool": 1,
}


def numel(shape: tuple[int, ...]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def nbytes(shape: tuple[int, ...], dtype: str) -> int:
    if dtype == "fp4":
        return (numel(shape) + 1) // 2
    return numel(shape) * DTYPE_BYTES.get(dtype, 2)


@dataclass
class Param:
    name: str
    shape: tuple[int, ...]
    dtype: str = "bf16"
    alias: str | None = None
    init: str | None = None
    shard: ShardSpec = field(default_factory=ShardSpec)
    requires_grad: bool = True

    @property
    def local_shape(self) -> tuple[int, ...]:
        return self.shard.local_shape(self.shape)


@dataclass
class Value:
    id: int
    name: str
    shape: tuple[int, ...] = ()
    dtype: str = "bf16"
    is_input: bool = False
    is_param: bool = False
    param_name: str | None = None
    is_grad: bool = False
    grad_of_param: str | None = None
    producer: int | None = None
    shard: ShardSpec = field(default_factory=ShardSpec)

    def __repr__(self) -> str:
        s = ",".join(str(d) for d in self.shape)
        return f"%{self.id}:{self.name}({self.dtype}[{s}])"


@dataclass
class Node:
    id: int
    op: OpKind
    inputs: tuple[Value, ...]
    outputs: tuple[Value, ...]
    attrs: dict[str, Any] = field(default_factory=dict)
    stream: StreamId = StreamId.COMPUTE
    wait_nodes: tuple[int, ...] = ()
    recompute_group: str | None = None
    stage: int = 0
    is_backward: bool = False

    def __repr__(self) -> str:
        outs = ", ".join(repr(v) for v in self.outputs)
        ins = ", ".join(f"%{v.id}" for v in self.inputs)
        att = f" {self.attrs}" if self.attrs else ""
        st = f" @{self.stream.name}" if self.stream != StreamId.COMPUTE else ""
        return f"n{self.id}: ({outs}) = {self.op.name}({ins}){att}{st}"


@dataclass
class IRGraph:
    name: str
    inputs: list[Value] = field(default_factory=list)
    params: dict[str, Param] = field(default_factory=dict)
    param_values: dict[str, Value] = field(default_factory=dict)
    nodes: list[Node] = field(default_factory=list)
    outputs: list[Value] = field(default_factory=list)
    param_grads: dict[str, Value] = field(default_factory=dict)
    input_grads: dict[str, Value] = field(default_factory=dict)
    l2_regions: list[Any] = field(default_factory=list)
    l2_discards: dict[int, tuple[int, ...]] = field(default_factory=dict)
    _next_val_id: int = 0
    _next_node_id: int = 0

    def new_value(
        self,
        name: str,
        shape: tuple[int, ...] = (),
        dtype: str = "bf16",
        *,
        is_input: bool = False,
        is_param: bool = False,
        param_name: str | None = None,
        is_grad: bool = False,
        grad_of_param: str | None = None,
        shard: ShardSpec | None = None,
    ) -> Value:
        v = Value(
            id=self._next_val_id,
            name=name,
            shape=shape,
            dtype=dtype,
            is_input=is_input,
            is_param=is_param,
            param_name=param_name,
            is_grad=is_grad,
            grad_of_param=grad_of_param,
            shard=shard or ShardSpec(),
        )
        self._next_val_id += 1
        return v

    def add_input(self, name: str, shape: tuple[int, ...], dtype: str) -> Value:
        v = self.new_value(name, shape, dtype, is_input=True)
        self.inputs.append(v)
        return v

    def add_param(
        self,
        name: str,
        shape: tuple[int, ...],
        dtype: str = "bf16",
        alias: str | None = None,
        init: str | None = None,
        requires_grad: bool = True,
    ) -> Value:
        if name in self.param_values:
            return self.param_values[name]
        p = Param(name=name, shape=shape, dtype=dtype, alias=alias, init=init, requires_grad=requires_grad)
        self.params[name] = p
        v = self.new_value(name, shape, dtype, is_param=True, param_name=name)
        self.param_values[name] = v
        return v

    def emit(
        self,
        op: OpKind,
        inputs: tuple[Value, ...] | list[Value],
        out_specs: list[tuple[str, tuple[int, ...], str]],
        attrs: dict[str, Any] | None = None,
        *,
        stream: StreamId = StreamId.COMPUTE,
        wait_nodes: tuple[int, ...] = (),
        recompute_group: str | None = None,
        stage: int = 0,
        is_backward: bool = False,
    ) -> Node:
        nid = self._next_node_id
        self._next_node_id += 1
        outs = tuple(self.new_value(nm, sh, dt) for nm, sh, dt in out_specs)
        for o in outs:
            o.producer = nid
        node = Node(
            id=nid,
            op=op,
            inputs=tuple(inputs),
            outputs=outs,
            attrs=dict(attrs) if attrs else {},
            stream=stream,
            wait_nodes=wait_nodes,
            recompute_group=recompute_group,
            stage=stage,
            is_backward=is_backward,
        )
        self.nodes.append(node)
        return node

    def value_consumers(self) -> dict[int, list[Node]]:
        cons: dict[int, list[Node]] = {}
        for nd in self.nodes:
            for iv in nd.inputs:
                cons.setdefault(iv.id, []).append(nd)
        return cons

    def summary(self) -> str:
        n_fwd = sum(1 for nd in self.nodes if not nd.is_backward)
        n_bwd = len(self.nodes) - n_fwd
        n_params = sum(numel(p.local_shape) for p in self.params.values())
        return (
            f"IRGraph({self.name}): {len(self.params)} params ({n_params/1e6:.1f}M) | "
            f"{n_fwd} fwd + {n_bwd} bwd = {len(self.nodes)} SSA nodes"
        )

    def dump(self, max_nodes: int = 80) -> str:
        lines = [
            f"IRGraph({self.name}): inputs={len(self.inputs)} params={len(self.params)} "
            f"nodes={len(self.nodes)} outputs={len(self.outputs)}"
        ]
        for nd in self.nodes[:max_nodes]:
            lines.append(f"  {nd}")
        if len(self.nodes) > max_nodes:
            lines.append(f"  ... ({len(self.nodes) - max_nodes} more nodes)")
        return "\n".join(lines)
