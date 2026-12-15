"""ENGINE 6: Sparse Attention Indexer benchmark vs sm121_sparse_indexer.py."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from tests.bench.runner import (
    SPEED_TOLERANCE_RATIO,
    BenchRow,
    SingleOpRunner,
    bench_torch_ms,
    cleanup_gpu,
    load_godfile,
    record_row,
)


def bench_indexer(godfiles_dir: Path, quick: bool = False) -> None:
    print("\n=== [ENGINE 6] Sparse Attention Indexer (vs sm121_sparse_indexer.py) ===")
    god = load_godfile("sm121_sparse_indexer", godfiles_dir)
    torch.manual_seed(61)

    H_I, D_I, top_k = 64, 128, 2048
    t_list = (4096,) if quick else (4096, 16384)

    for T in t_list:
        q_I = torch.randn(T, H_I, D_I, device="cuda", dtype=torch.bfloat16) * 0.5
        k_I = torch.randn(T, D_I, device="cuda", dtype=torch.bfloat16) * 0.5
        w_I = torch.rand(T, H_I, device="cuda", dtype=torch.bfloat16) * 0.8 + 0.2

        src = f"""
model BenchIdx<T={T}, H={H_I}, D={D_I}, K={top_k}>:
    def forward(q: [T, H, D], k: [T, D], w: [T, H]) -> i32[T, K]:
        return sparse_index(q, k, w, top_k=K)
"""
        try:
            r = SingleOpRunner(src, enable_autodiff=False)
            r.set_input("q", q_I)
            r.set_input("k", k_I)
            r.set_input("w", w_I)
            r.run_fwd()
            idx_mt = r.get_out(0)
            cg_ok = r.test_cudagraph()
            it = 4 if T >= 16384 else 8
            mt_f = r.time_fwd_ms(2, it)
            sp = r.max_spills()
            r.close()

            sample_rows = torch.linspace(max(top_k, T // 2), T - 1, 64, device="cuda").long()
            valid_causal = True
            recalls: list[float] = []
            for ri in sample_rows.tolist():
                row_idx = idx_mt[ri]
                if ((row_idx > ri) | (row_idx < -1)).any().item():
                    valid_causal = False
                dots = torch.matmul(q_I[ri].float(), k_I[: ri + 1].float().t())
                sc = (F.relu(dots) * w_I[ri].float()[:, None]).sum(dim=0)
                k_eff = min(top_k, ri + 1)
                ref_top = torch.topk(sc, k_eff).values.sum().item()
                valid_mt = row_idx[(row_idx >= 0) & (row_idx <= ri)].long()
                mt_sum = sc[valid_mt].sum().item() if valid_mt.numel() > 0 else 0.0
                recalls.append(mt_sum / max(ref_top, 1e-6))
            score_ratio = float(sum(recalls) / len(recalls)) if valid_causal else 0.0

            god_nvfp4 = bench_torch_ms(lambda: god.sm121_lightning_indexer_topk(q_I, k_I, w_I, top_k, precision="nvfp4"), 2, it)
            god_sp4 = bench_torch_ms(lambda: god.sm121_lightning_indexer_topk(q_I, k_I, w_I, top_k, precision="sp4_nvfp4"), 2, it)
            causal_fl = 0.5 * T * T * H_I * 2 * D_I
            tf_mt = causal_fl / (mt_f * 1e9)
            ok = (sp == 0) and valid_causal and (score_ratio >= 0.95) and bool(cg_ok) and (mt_f / god_nvfp4 <= SPEED_TOLERANCE_RATIO)
            record_row(BenchRow(
                "indexer", f"Sparse Indexer T={T}", f"H={H_I},D={D_I},K={top_k}", "fwd",
                mt_f, god_nvfp4, mt_f / god_nvfp4, f"{tf_mt:5.1f}TF (godSP4={god_sp4:.2f}ms)",
                score_ratio, sp, cg_ok, "PASS" if ok else "FAIL", f"causal={valid_causal} score_ratio={score_ratio:.4f}",
            ))
            del q_I, k_I, w_I, idx_mt
            cleanup_gpu()
        except Exception as exc:
            record_row(BenchRow("indexer", f"Sparse Indexer T={T}", f"H={H_I},D={D_I},K={top_k}", "fwd", status="FAIL", note=str(exc)[:140]))
