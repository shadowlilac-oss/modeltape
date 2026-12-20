"""Gather-Sparse Attention functional & adversarial stress suite (>= 27 cases, G=1..128, T=1..128K)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tests.anti_snowflake.cases.attn.reference import (
    make_gather_indices,
    make_qkv_tensors,
    precision_gates,
    ref_gather_full_fp32,
    ref_gather_sampled_fp32,
    sample_row_indices,
    verify_cudagraph_replays,
)
from tests.anti_snowflake.harness import check_finite, run_case
from tests.bench.runner import SingleOpRunner, cosine_sim, min_cos_dict


@dataclass(frozen=True)
class SparseStressSpec:
    name: str
    T: int
    Hq: int
    Hk: int
    Dk: int
    Dv: int
    K_sp: int
    prec: str
    causal: bool = True
    win: int = 0
    cap: float = 0.0
    use_sink: bool = False
    do_eq_o: bool = False
    cg_replays: int = 1
    idx_3d: bool = False
    all_neg1_mode: str = "none"
    outlier: bool = False
    cu_list: tuple[int, ...] | None = None
    via_indexer: bool = False


def _build_sparse_specs() -> list[SparseStressSpec]:
    return [
        SparseStressSpec("GS Idx->Attn T<top_k (17<64)", 17, 4, 2, 128, 128, 64, "bf16", via_indexer=True),
        SparseStressSpec("GS Idx->Attn tiny top_k=4 fp4", 131, 8, 2, 128, 128, 4, "nvfp4", via_indexer=True),
        SparseStressSpec("GS T=1 G=1 MHA Dh=48 bf16", 1, 2, 2, 48, 48, 8, "bf16"),
        SparseStressSpec("GS T=17 G=2 Dh=64 3D nc bf16", 17, 4, 2, 64, 64, 12, "bf16", causal=False, idx_3d=True),
        SparseStressSpec("GS T=17 all-neg1 rows fp4", 17, 8, 2, 128, 128, 16, "nvfp4", all_neg1_mode="all"),
        SparseStressSpec("GS T=131 G=3 warp-edge D80 fp4", 131, 6, 2, 80, 80, 32, "nvfp4"),
        SparseStressSpec("GS T=131 G=4 D96 3D-idx fp8", 131, 8, 2, 96, 96, 32, "mxfp8", idx_3d=True),
        SparseStressSpec("GS T=131 G=5 warp-edge D112 fp8", 131, 10, 2, 112, 112, 48, "mxfp8"),
        SparseStressSpec("GS T=131 G=7 warp-edge D128 bf16", 131, 14, 2, 128, 128, 48, "bf16"),
        SparseStressSpec(
            "GS T=131 G=8 neg1+sink+dO=O fp4", 131, 16, 2, 128, 128, 32, "nvfp4",
            use_sink=True, do_eq_o=True, cg_replays=3, all_neg1_mode="partial",
        ),
        SparseStressSpec("GS T=131 G=8 neg1 nosink fp8", 131, 16, 2, 128, 128, 32, "mxfp8", all_neg1_mode="partial"),
        SparseStressSpec(
            "GS T=131 G=16 SWA32+cap30+s fp8", 131, 16, 1, 128, 128, 64, "mxfp8",
            win=32, cap=30.0, use_sink=True, do_eq_o=True, cg_replays=3,
        ),
        SparseStressSpec(
            "GS T=193 G=16 rag xdoc+pad<T fp4", 193, 16, 1, 128, 128, 48, "nvfp4",
            cu_list=(0, 1, 1, 25, 67, 131, 131, 165),
        ),
        SparseStressSpec("GS T=131 G=8 D160 nc+cap50 bf16", 131, 16, 2, 160, 160, 48, "bf16", causal=False, cap=50.0),
        SparseStressSpec("GS T=131 G=32 MLA 192/128 fp4", 131, 32, 1, 192, 128, 64, "nvfp4"),
        SparseStressSpec(
            "GS T=131 G=64 MLA 192+sink fp8", 131, 64, 1, 192, 128, 64, "mxfp8", use_sink=True, do_eq_o=True,
        ),
        SparseStressSpec("GS T=131 G=128 DS-MLA192 fp4", 131, 128, 1, 192, 128, 64, "nvfp4"),
        SparseStressSpec("GS T=131 G=128 DS-MLA192 fp8", 131, 128, 1, 192, 128, 64, "mxfp8"),
        SparseStressSpec("GS T=131 G=128 DS-MLA192 bf16", 131, 128, 1, 192, 128, 64, "bf16"),
        SparseStressSpec("GS T=257 G=16 D256 3D+cap50 fp4", 257, 32, 2, 256, 256, 64, "nvfp4", cap=50.0, idx_3d=True),
        SparseStressSpec("GS T=257 G=8 D256 nc mxfp8", 257, 16, 2, 256, 256, 64, "mxfp8", causal=False),
        SparseStressSpec("GS T=131 G=16 MLA 320/256 fp4", 131, 32, 2, 320, 256, 64, "nvfp4", cap=30.0, use_sink=True),
        SparseStressSpec("GS T=131 G=16 MLA 512/256 fp4", 131, 16, 1, 512, 256, 64, "nvfp4"),
        SparseStressSpec("GS T=131 G=16 d512 fp4", 131, 16, 1, 512, 512, 64, "nvfp4", cap=50.0),
        SparseStressSpec("GS T=131 G=16 d512 fp8", 131, 16, 1, 512, 512, 64, "mxfp8"),
        SparseStressSpec("GS T=131 G=16 d512 bf16", 131, 16, 1, 512, 512, 64, "bf16"),
        SparseStressSpec(
            "GS T=131 G=64 MLA 576/512 fp4", 131, 64, 1, 576, 512, 64, "nvfp4", use_sink=True, do_eq_o=True,
        ),
        SparseStressSpec("GS T=131 G=128 MLA 576/512 fp4", 131, 128, 1, 576, 512, 64, "nvfp4"),
        SparseStressSpec("GS T=131 G=32 MLA 576/512 fp8", 131, 32, 1, 576, 512, 64, "mxfp8"),
        SparseStressSpec("GS T=131 G=16 MLA 576/512 bf16", 131, 16, 1, 576, 512, 64, "bf16"),
        SparseStressSpec("GS T=513 outliers>25 dO=1e-4 fp4", 513, 16, 2, 128, 128, 64, "nvfp4", cap=30.0, outlier=True),
        SparseStressSpec("GS Idx->Attn T=4096 K=2048 fp4", 4096, 8, 2, 128, 128, 2048, "nvfp4", via_indexer=True),
        SparseStressSpec("GS T=16384 K=2048 G128 MLA fp4", 16384, 128, 1, 192, 128, 2048, "nvfp4"),
        SparseStressSpec("GS T=32768 K=512 D256 3D >130MB", 32768, 32, 4, 256, 256, 512, "mxfp8", idx_3d=True),
        SparseStressSpec("GS T=65536 K=2048 G8 >260MB bf16", 65536, 64, 8, 128, 128, 2048, "bf16"),
        SparseStressSpec("GS T=131072 K=2048 G8 >530MB fp4", 131072, 64, 8, 128, 128, 2048, "nvfp4"),
        SparseStressSpec("GS T=131072 K=4096 G4 >530MB fp8", 131072, 32, 8, 128, 128, 4096, "mxfp8"),
    ]


def _build_sparse_source(spec: SparseStressSpec, cu_len: int) -> str:
    attrs = [f"causal={'true' if spec.causal else 'false'}", "indices=idx", f'precision="{spec.prec}"']
    if spec.win > 0:
        attrs.append(f"window={spec.win}")
    if spec.cap > 0.0:
        attrs.append(f"softcap={spec.cap}")
    if spec.use_sink:
        attrs.append("sink=w_sink")
    if cu_len > 0:
        attrs.append("cu_seqlens=cu")
    sink_decl = '    param w_sink: [Hq] init="zeros"\n' if spec.use_sink else ""
    cu_arg = f", cu: i32[{cu_len}]" if cu_len > 0 else ""

    if spec.via_indexer:
        return (
            f"model SfGsIdx<T={spec.T}, Hq={spec.Hq}, Hk={spec.Hk}, Dk={spec.Dk}, Dv={spec.Dv}, Hi=8, Di=64, K={spec.K_sp}>:\n"
            f"{sink_decl}"
            f"    def forward(q: [T, Hq, Dk], k: [T, Hk, Dk], v: [T, Hk, Dv], "
            f"qi: [T, Hi, Di], ki: [T, Di], wi: [T, Hi]{cu_arg}) -> ([T, Hq, Dv], i32[T, K]):\n"
            f"        idx = sparse_index(qi, ki, wi, top_k=K)\n"
            f"        o = attn(q, k, v, {', '.join(attrs)})\n"
            f"        return o, idx\n"
        )
    idx_sig = "i32[T, Hk, K]" if spec.idx_3d else "i32[T, K]"
    return (
        f"model SfGs<T={spec.T}, Hq={spec.Hq}, Hk={spec.Hk}, Dk={spec.Dk}, Dv={spec.Dv}, K={spec.K_sp}>:\n"
        f"{sink_decl}"
        f"    def forward(q: [T, Hq, Dk], k: [T, Hk, Dk], v: [T, Hk, Dv], idx: {idx_sig}{cu_arg}) -> [T, Hq, Dv]:\n"
        f"        return attn(q, k, v, {', '.join(attrs)})\n"
    )


def _check_sparse_small_parity(
    spec: SparseStressSpec,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    idx_t: torch.Tensor,
    sink: torch.Tensor | None,
    cu_list: list[int] | None,
    o_mt: torch.Tensor,
    dq_mt: torch.Tensor,
    dk_mt: torch.Tensor,
    dv_mt: torch.Tensor,
    ds_mt: torch.Tensor | None,
) -> tuple[float, bool, str]:
    if spec.all_neg1_mode == "all":
        max_v = max(
            o_mt.abs().max().item(), dq_mt.abs().max().item(),
            dk_mt.abs().max().item(), dv_mt.abs().max().item(),
        )
        ok = max_v == 0.0
        return (1.0 if ok else 0.0), ok, f"all-neg1 max={max_v:.2e}"

    o_gate, g_gate, ds_rel_gate = precision_gates(spec.prec)
    qr = q.float().requires_grad_(True)
    kr = k.float().requires_grad_(True)
    vr = v.float().requires_grad_(True)
    sr = sink.float().requires_grad_(True) if (spec.use_sink and sink is not None) else None
    or_ = ref_gather_full_fp32(
        qr, kr, vr, idx_t, causal=spec.causal, window=spec.win, softcap=spec.cap, sink=sr, cu_list=cu_list,
    )
    or_.backward(do.float())
    pairs = {"o": (o_mt, or_), "dv": (dv_mt, vr.grad)}
    zero_qk = (qr.grad.norm().item() == 0.0) and (kr.grad.norm().item() == 0.0)
    if zero_qk:
        dv_n = max(vr.grad.norm().item(), 1e-6)
        qk_rel = max(dq_mt.float().norm().item(), dk_mt.float().norm().item()) / dv_n
        qk_ok = qk_rel <= 0.05
    else:
        pairs["dq"] = (dq_mt, qr.grad)
        pairs["dk"] = (dk_mt, kr.grad)
        qk_rel = 0.0
        qk_ok = True

    ds_note = ""
    ds_ok = True
    if spec.use_sink and ds_mt is not None and sr is not None:
        pairs["dsink"] = (ds_mt, sr.grad)
        ds_rel = (ds_mt.float() - sr.grad).norm().item() / max(sr.grad.norm().item(), 1e-6)
        ds_ok = ds_rel <= ds_rel_gate
        ds_note = f" ds_rel={ds_rel:.3f}"

    neg1_ok = True
    if spec.all_neg1_mode == "partial" and spec.T >= 4:
        s0 = spec.T // 3
        s1 = min(spec.T, s0 + max(2, spec.T // 8))
        neg1_max = max(o_mt[0].abs().max().item(), o_mt[s0:s1].abs().max().item(), dq_mt[s0:s1].abs().max().item())
        neg1_ok = neg1_max <= 1e-4
        ds_note += f" neg1_max={neg1_max:.1e}"

    c_min, worst = min_cos_dict(pairs)
    o_cos = cosine_sim(o_mt, or_)
    if zero_qk:
        worst = f"{worst} (zqk={qk_rel:.3f})"
    ok = (o_cos >= o_gate) and (c_min >= g_gate) and qk_ok and ds_ok and neg1_ok
    return c_min, ok, f"{worst}{ds_note}"


def _run_sparse_case(spec: SparseStressSpec) -> tuple:
    cu_list = list(spec.cu_list) if spec.cu_list is not None else None
    q, k, v, do = make_qkv_tensors(spec.T, spec.Hq, spec.Hk, spec.Dk, spec.Dv, outlier=spec.outlier)
    sink = torch.randn(spec.Hq, device="cuda", dtype=torch.bfloat16) * 0.25 if spec.use_sink else None
    cu = torch.tensor(cu_list, device="cuda", dtype=torch.int32) if cu_list is not None else None
    src = _build_sparse_source(spec, len(cu_list) if cu_list is not None else 0)

    r = SingleOpRunner(src)
    idx_in: torch.Tensor | None = None
    try:
        r.set_input("q", q)
        r.set_input("k", k)
        r.set_input("v", v)
        if spec.via_indexer:
            qi = torch.randn(spec.T, 8, 64, device="cuda", dtype=torch.bfloat16) * 0.4
            ki = torch.randn(spec.T, 64, device="cuda", dtype=torch.bfloat16) * 0.4
            wi = torch.rand(spec.T, 8, device="cuda", dtype=torch.bfloat16) * 0.8 + 0.2
            r.set_input("qi", qi)
            r.set_input("ki", ki)
            r.set_input("wi", wi)
        else:
            idx_in = make_gather_indices(
                spec.T, spec.Hk, spec.K_sp, causal=spec.causal, idx_3d=spec.idx_3d, all_neg1_mode=spec.all_neg1_mode,
            )
            r.set_input("idx", idx_in)
        if spec.use_sink and sink is not None:
            r.set_param("w_sink", sink)
        if cu is not None:
            r.set_input("cu", cu)
        if spec.do_eq_o:
            r.run_fwd()
            do = r.get_out(0).clone()
        r.set_grad_out(do, 0)
        r.run_fwdbwd()
        o_mt = r.get_out(0)
        idx_used = r.get_out(1) if spec.via_indexer else idx_in
        assert idx_used is not None
        dq_mt, dk_mt, dv_mt = r.get_input_grad("q"), r.get_input_grad("k"), r.get_input_grad("v")
        ds_mt = r.get_param_grad("w_sink") if spec.use_sink else None

        cg_note = ""
        if spec.cg_replays > 1:
            cg_ok, cg_note = verify_cudagraph_replays(
                r, replays=spec.cg_replays, sink_param=("w_sink" if spec.use_sink else None),
            )
        elif spec.T <= 513:
            cg_ok = r.test_cudagraph()
        else:
            cg_ok = True
        sp = r.max_spills()
    finally:
        r.close()

    fin = check_finite(o_mt, dq_mt, dk_mt, dv_mt, ds_mt)
    causal_ok = True
    if spec.via_indexer:
        qpos = torch.arange(spec.T, device="cuda", dtype=torch.int32)[:, None]
        causal_ok = bool(((idx_used <= qpos) & (idx_used >= -1)).all().item())

    if spec.T <= 513:
        c_min, num_ok, detail = _check_sparse_small_parity(
            spec, q, k, v, do, idx_used, sink, cu_list, o_mt, dq_mt, dk_mt, dv_mt, ds_mt,
        )
    else:
        o_gate, _, _ = precision_gates(spec.prec)
        row_ids = sample_row_indices(spec.T, 16)
        o_ref_s = ref_gather_sampled_fp32(
            q, k, v, idx_used, row_ids,
            causal=spec.causal, window=spec.win, softcap=spec.cap, sink=sink, cu_list=cu_list,
        )
        rows_t = torch.tensor(row_ids, device="cuda", dtype=torch.long)
        o_cos = cosine_sim(o_mt[rows_t], o_ref_s)
        nz_ok = (
            o_mt.float().norm().item() > 0.0
            and dq_mt.float().norm().item() > 0.0
            and dk_mt.float().norm().item() > 0.0
            and dv_mt.float().norm().item() > 0.0
        )
        c_min = o_cos
        num_ok = fin and nz_ok and (o_cos >= o_gate)
        detail = f"samp16_o={o_cos:.5f} nz={nz_ok}"

    if cg_note:
        detail = f"{detail} {cg_note}"
    ok = fin and causal_ok and (sp == 0) and bool(cg_ok) and num_ok
    return c_min, sp, cg_ok, ok, f"[{spec.prec}] causal={causal_ok} {detail}"


def stress_sparse_attn() -> None:
    specs = _build_sparse_specs()
    print(f"\n=== [ANTI-SNOWFLAKE 4B] Gather-Sparse Attention Stress ({len(specs)} cases: G=1..128, T=1..128K, D<=576) ===")
    torch.manual_seed(402)
    for spec in specs:
        shape = f"T={spec.T},{spec.Hq}/{spec.Hk},{spec.Dk}/{spec.Dv},K={spec.K_sp}"
        run_case("attn", spec.name, shape, lambda s=spec: _run_sparse_case(s))
