"""Day-1 distributed transformation pass (DDP / FSDP / EP / PP / DiLoCo) + IO stream tagging."""

from __future__ import annotations

from modeltape.dist.spec import DistConfig, ShardKind, ShardSpec, StreamId
from modeltape.ir.graph import IRGraph, Node
from modeltape.ir.ops import OpKind


def apply_distributed_pass(graph: IRGraph, dist: DistConfig) -> IRGraph:
    """Transform a single-GPU IRGraph for multi-GPU/multi-stream execution without touching .tape files."""
    # Tag NVMe-offloaded Engram nodes onto IO stream even on 1 GPU so CUDA Graphs split cleanly!
    for nd in graph.nodes:
        if nd.op in (OpKind.ENGRAM, OpKind.BWD_ENGRAM) and nd.attrs.get("offload") == "nvme":
            nd.stream = StreamId.IO

    if dist.strategy == "single" or dist.world_size <= 1:
        return graph

    strat = dist.strategy.lower()

    # 1. DiLoCo: inner steps are 100% local (zero per-step comm!); outer optimizer syncs FP4 weight deltas
    if strat == "diloco":
        for p in graph.params.values():
            p.shard = ShardSpec(ShardKind.REPLICATED, rank=dist.rank, world_size=dist.world_size)
        return graph

    # 2. DDP: replicated params + overlapped ALL_REDUCE on COMM stream as each param grad finishes
    if strat == "ddp":
        for p in graph.params.values():
            p.shard = ShardSpec(ShardKind.REPLICATED, rank=dist.rank, world_size=dist.world_size)
        grad_ids = {v.id: pname for pname, v in graph.param_grads.items()}
        new_nodes: list[Node] = []
        for nd in graph.nodes:
            new_nodes.append(nd)
            for ov in nd.outputs:
                if ov.id in grad_ids:
                    pname = grad_ids[ov.id]
                    ar = graph.emit(
                        OpKind.ALL_REDUCE,
                        (ov,),
                        [(f"sync_{ov.name}", ov.shape, ov.dtype)],
                        attrs={"op": "avg", "world_size": dist.world_size, "param": pname},
                        stream=StreamId.COMM,
                        wait_nodes=(nd.id,),
                        stage=nd.stage,
                        is_backward=True,
                    )
                    # Move newly emitted node right after producer (pop from graph.nodes tail)
                    graph.nodes.pop()
                    ar.outputs[0].is_grad = True
                    ar.outputs[0].grad_of_param = pname
                    graph.param_grads[pname] = ar.outputs[0]
                    new_nodes.append(ar)
        graph.nodes = new_nodes
        return graph

    # 3. FSDP: shard 2D+ params along dim 0, insert ALL_GATHER before use + REDUCE_SCATTER on grad
    if strat == "fsdp":
        sharded_params: set[str] = set()
        for pname, p in graph.params.items():
            if len(p.shape) >= 2 and p.shape[0] % dist.world_size == 0:
                p.shard = ShardSpec(ShardKind.SHARDED, dim=0, rank=dist.rank, world_size=dist.world_size)
                graph.param_values[pname].shard = p.shard
                sharded_params.add(pname)
            else:
                p.shard = ShardSpec(ShardKind.REPLICATED, rank=dist.rank, world_size=dist.world_size)

        new_nodes = []
        grad_ids = {v.id: pname for pname, v in graph.param_grads.items()}
        for nd in graph.nodes:
            remapped = list(nd.inputs)
            wait_ids = list(nd.wait_nodes)
            for idx, iv in enumerate(nd.inputs):
                if iv.is_param and iv.param_name in sharded_params:
                    ag = graph.emit(
                        OpKind.ALL_GATHER,
                        (iv,),
                        [(f"ag_{iv.name}", iv.shape, iv.dtype)],
                        attrs={"dim": 0, "world_size": dist.world_size, "param": iv.param_name},
                        stream=StreamId.COMM,
                        stage=nd.stage,
                        is_backward=nd.is_backward,
                    )
                    graph.nodes.pop()
                    new_nodes.append(ag)
                    remapped[idx] = ag.outputs[0]
                    wait_ids.append(ag.id)
            nd.inputs = tuple(remapped)
            nd.wait_nodes = tuple(wait_ids)
            new_nodes.append(nd)

            for ov in nd.outputs:
                if ov.id in grad_ids:
                    pname = grad_ids[ov.id]
                    if pname in sharded_params:
                        lshape = graph.params[pname].local_shape
                        rs = graph.emit(
                            OpKind.REDUCE_SCATTER,
                            (ov,),
                            [(f"rs_{ov.name}", lshape, ov.dtype)],
                            attrs={"dim": 0, "world_size": dist.world_size, "param": pname},
                            stream=StreamId.COMM,
                            wait_nodes=(nd.id,),
                            stage=nd.stage,
                            is_backward=True,
                        )
                        graph.nodes.pop()
                        rs.outputs[0].is_grad = True
                        rs.outputs[0].grad_of_param = pname
                        graph.param_grads[pname] = rs.outputs[0]
                        new_nodes.append(rs)
        graph.nodes = new_nodes
        return graph

    # 4. EP (Expert Parallelism): shard 3D MoE expert weights & bracket MOE with ALL_TO_ALL
    if strat == "ep":
        ep = max(1, dist.ep_size if dist.ep_size > 1 else dist.world_size)
        for pname, p in graph.params.items():
            if len(p.shape) == 3 and p.shape[0] % ep == 0:
                p.shard = ShardSpec(ShardKind.EXPERT_SHARDED, dim=0, rank=dist.rank % ep, world_size=ep)
                graph.param_values[pname].shard = p.shard
        new_nodes = []
        for nd in graph.nodes:
            if nd.op == OpKind.MOE:
                x = nd.inputs[0]
                disp = graph.emit(
                    OpKind.ALL_TO_ALL, (x,), [(f"ep_disp_{x.name}", x.shape, x.dtype)],
                    attrs={"ep_size": ep, "phase": "dispatch"}, stream=StreamId.COMM, stage=nd.stage,
                )
                graph.nodes.pop()
                new_nodes.append(disp)
                nd.inputs = (disp.outputs[0],) + nd.inputs[1:]
                nd.wait_nodes = nd.wait_nodes + (disp.id,)
                new_nodes.append(nd)
                orig_out = nd.outputs[0]
                comb = graph.emit(
                    OpKind.ALL_TO_ALL, (orig_out,), [(f"ep_comb_{orig_out.name}", orig_out.shape, orig_out.dtype)],
                    attrs={"ep_size": ep, "phase": "combine"}, stream=StreamId.COMM, wait_nodes=(nd.id,), stage=nd.stage,
                )
                graph.nodes.pop()
                new_nodes.append(comb)
                for later in graph.nodes:
                    if later.id != comb.id and any(v.id == orig_out.id for v in later.inputs):
                        later.inputs = tuple(comb.outputs[0] if v.id == orig_out.id else v for v in later.inputs)
            else:
                new_nodes.append(nd)
        graph.nodes = new_nodes
        return graph

    # 5. PP (Pipeline Parallelism): insert SEND/RECV across @stage boundaries
    if strat == "pp":
        for p in graph.params.values():
            p.shard = ShardSpec(ShardKind.STAGE_LOCAL, stage=dist.rank, rank=dist.rank, world_size=dist.world_size)
        val_stage: dict[int, int] = {iv.id: 0 for iv in graph.inputs}
        new_nodes = []
        for nd in graph.nodes:
            remapped = list(nd.inputs)
            for idx, iv in enumerate(nd.inputs):
                if iv.is_param:
                    continue
                src_st = val_stage.get(iv.id, nd.stage)
                if src_st != nd.stage:
                    snd = graph.emit(
                        OpKind.SEND, (iv,), [(f"send_{iv.name}", iv.shape, iv.dtype)],
                        attrs={"src_stage": src_st, "dst_stage": nd.stage}, stream=StreamId.COMM, stage=src_st,
                        is_backward=nd.is_backward,
                    )
                    graph.nodes.pop()
                    rcv = graph.emit(
                        OpKind.RECV, (snd.outputs[0],), [(f"recv_{iv.name}", iv.shape, iv.dtype)],
                        attrs={"src_stage": src_st, "dst_stage": nd.stage}, stream=StreamId.COMM,
                        wait_nodes=(snd.id,), stage=nd.stage, is_backward=nd.is_backward,
                    )
                    graph.nodes.pop()
                    new_nodes.extend([snd, rcv])
                    remapped[idx] = rcv.outputs[0]
            nd.inputs = tuple(remapped)
            new_nodes.append(nd)
            for ov in nd.outputs:
                val_stage[ov.id] = nd.stage
        graph.nodes = new_nodes
        return graph

    raise ValueError(f"Unsupported DistConfig.strategy={dist.strategy!r}")
