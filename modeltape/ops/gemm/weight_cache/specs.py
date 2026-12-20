"""IRGraph analyzers collecting persistent WeightQuantCache and Ruiz equilibration group specs."""

from __future__ import annotations

from modeltape.ir.graph import IRGraph, numel
from modeltape.ir.ops import OpKind
from modeltape.ops.gemm.weight_cache.types import HIRE_SP4_MODE


def collect_weight_cache_specs(graph: IRGraph) -> dict[tuple[str, int], list[bool]]:
    """Scan IRGraph for persistent 2D BF16 param weights consumed by dense NVFP4/MXFP8 GEMM / BWD_GEMM."""
    from modeltape.ops.gemm.advanced import EPI_MODE_MAP
    from modeltape.ops.gemm.launch import _BASE_MODE_MAP, _resolve_bwd_dual_modes, _resolve_precision

    val_to_param = {v.id: pname for pname, v in graph.param_values.items()}
    specs: dict[tuple[str, int], list[bool]] = {}  # (pname, mode) -> [need_row, need_col]

    for nd in graph.nodes:
        if nd.op == OpKind.GEMM and not nd.is_backward:
            epi = str(nd.attrs.get("epilogue", "") or "").lower().strip()
            if epi in EPI_MODE_MAP:
                continue
            w_val = nd.inputs[1]
            pname = val_to_param.get(w_val.id)
            if pname is None or len(w_val.shape) != 2 or w_val.dtype != "bf16":
                continue
            M = numel(nd.inputs[0].shape[:-1])
            N, K = w_val.shape[0], w_val.shape[1]
            if min(M, N, K) < 128:
                continue
            prec = _resolve_precision(nd, M, N, K)
            mode = _BASE_MODE_MAP.get(prec, -1)
            if mode not in (0, 1, 2, 3, 5, 6):
                continue
            entry = specs.setdefault((pname, mode), [False, False])
            entry[0] = True
        elif nd.op == OpKind.GEMM_HORIZ and (not nd.is_backward or bool(nd.attrs.get("_recomputed", False))):
            mode = int(nd.attrs.get("_horiz_mode", 0))
            if mode not in (0, 2, 5):
                continue
            M = numel(nd.inputs[0].shape[:-1])
            for w_val in nd.inputs[1:]:
                pname = val_to_param.get(w_val.id)
                if pname is None or len(w_val.shape) != 2 or w_val.dtype != "bf16":
                    continue
                if min(M, w_val.shape[0], w_val.shape[1]) < 128:
                    continue
                entry = specs.setdefault((pname, mode), [False, False])
                entry[0] = True
        elif nd.op == OpKind.BWD_GEMM_HORIZ:
            dx_mode = int(nd.attrs.get("_horiz_dx_mode", 0))
            G = int(nd.attrs.get("_horiz_g", 0))
            if dx_mode not in (0, 2, 5) or G < 2:
                continue
            M = numel(nd.inputs[0].shape[:-1])
            for w_val in nd.inputs[1 + G : 1 + 2 * G]:
                pname = val_to_param.get(w_val.id)
                if pname is None or len(w_val.shape) != 2 or w_val.dtype != "bf16":
                    continue
                if min(M, w_val.shape[0], w_val.shape[1]) < 128:
                    continue
                entry = specs.setdefault((pname, dx_mode), [False, False])
                entry[1] = True
        elif nd.op == OpKind.BWD_GEMM:
            diff_indices = [int(k) for k in nd.attrs.get("diff_indices", ())]
            if 0 not in diff_indices:
                continue
            n_dy = int(nd.attrs.get("n_out_grads", 1))
            if len(nd.inputs) <= n_dy + 1:
                continue
            x_val, w_val = nd.inputs[n_dy], nd.inputs[n_dy + 1]
            pname = val_to_param.get(w_val.id)
            if pname is None or len(w_val.shape) != 2 or w_val.dtype != "bf16":
                continue
            M, K, N = numel(x_val.shape[:-1]), x_val.shape[-1], w_val.shape[0]
            if min(M, N, K) < 128:
                continue
            dual = _resolve_bwd_dual_modes(nd, M, K, N) if (1 in diff_indices) else None
            if dual is not None:
                dx_mode = dual[0]
            else:
                prec = _resolve_precision(nd, M, K, N)
                dx_mode = _BASE_MODE_MAP.get(prec, -1)
            if dx_mode not in (0, 1, 2, 3, 5, 6):
                continue
            entry = specs.setdefault((pname, dx_mode), [False, False])
            entry[1] = True
        elif nd.op in (OpKind.HIRE_CE, OpKind.CE) and not nd.is_backward and len(nd.inputs) >= 2:
            x_val, w_val = nd.inputs[0], nd.inputs[1]
            pname = val_to_param.get(w_val.id)
            if pname is None or len(w_val.shape) != 2 or w_val.dtype != "bf16":
                continue
            from modeltape.ops.loss_ce.hire import hire_plan

            T_ce = numel(x_val.shape[:-1])
            D_ce = x_val.shape[-1]
            V_ce = w_val.shape[0]
            if hire_plan(T_ce, D_ce, V_ce, nd.op, nd.attrs) is not None:
                entry = specs.setdefault((pname, HIRE_SP4_MODE), [False, False])
                entry[0] = True

    return specs


def collect_ruiz_group_specs(graph: IRGraph) -> dict[int, tuple[int, list[str]]]:
    """Identify safe forward dense-NVFP4 (x_val_id -> (K, [w_pnames...])) groups for Ruiz equilibration."""
    from modeltape.ops.gemm.advanced import EPI_MODE_MAP
    from modeltape.ops.gemm.launch import _BASE_MODE_MAP, _resolve_precision

    val_to_param = {v.id: pname for pname, v in graph.param_values.items()}
    x_valid: dict[int, bool] = {}
    x_k: dict[int, int] = {}
    x_weights: dict[int, list[str]] = {}
    w_x_ids: dict[str, set[int]] = {}

    def _record_gemm_consumer(x_id: int, K: int, pname: str | None, ok: bool) -> None:
        if not ok or pname is None or K < 128 or (K % 16) != 0:
            x_valid[x_id] = False
            if pname is not None:
                w_x_ids.setdefault(pname, set()).add(-1)
            return
        if x_id not in x_valid:
            x_valid[x_id] = True
            x_k[x_id] = K
        elif x_k[x_id] != K:
            x_valid[x_id] = False
            return
        wlist = x_weights.setdefault(x_id, [])
        if pname not in wlist:
            wlist.append(pname)
        w_x_ids.setdefault(pname, set()).add(x_id)

    for nd in graph.nodes:
        if nd.is_backward and not bool(nd.attrs.get("_recomputed", False)):
            continue
        if nd.op == OpKind.GEMM:
            x_val, w_val = nd.inputs[0], nd.inputs[1]
            pname = val_to_param.get(w_val.id)
            epi = str(nd.attrs.get("epilogue", "") or "").lower().strip()
            M, K = numel(x_val.shape[:-1]), x_val.shape[-1]
            ok = (
                (epi not in EPI_MODE_MAP)
                and (pname is not None)
                and (len(w_val.shape) == 2)
                and (w_val.dtype == "bf16")
                and (min(M, w_val.shape[0], w_val.shape[1]) >= 128)
                and (_BASE_MODE_MAP.get(_resolve_precision(nd, M, w_val.shape[0], K), -1) == 0)
            )
            _record_gemm_consumer(x_val.id, K, pname, ok)
        elif nd.op == OpKind.GEMM_HORIZ:
            x_val = nd.inputs[0]
            mode = int(nd.attrs.get("_horiz_mode", 0))
            M, K = numel(x_val.shape[:-1]), x_val.shape[-1]
            for w_val in nd.inputs[1:]:
                pname = val_to_param.get(w_val.id)
                ok = (
                    (mode == 0)
                    and (pname is not None)
                    and (len(w_val.shape) == 2)
                    and (w_val.dtype == "bf16")
                    and (min(M, w_val.shape[0], w_val.shape[1]) >= 128)
                )
                _record_gemm_consumer(x_val.id, K, pname, ok)

    out: dict[int, tuple[int, list[str]]] = {}
    for x_id, is_ok in x_valid.items():
        if not is_ok:
            continue
        pnames = x_weights.get(x_id, [])
        if not pnames:
            continue
        if any(len(w_x_ids.get(pn, ())) != 1 or x_id not in w_x_ids.get(pn, ()) for pn in pnames):
            continue
        out[x_id] = (x_k[x_id], pnames)
    return out
