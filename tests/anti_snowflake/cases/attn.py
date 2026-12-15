"""Anti-Snowflake stress & perf-cliff cases: Flex-Attention & Sparse Indexer."""

from __future__ import annotations

import torch

from tests.anti_snowflake.harness import CaseResult, check_finite, cleanup, rec, rec_cliff, run_case
from tests.bench.engines.attn import ref_attn_fp32
from tests.bench.runner import SingleOpRunner, min_cos_dict


def stress_attn() -> None:
    print("\n=== [ANTI-SNOWFLAKE 4] Flex-Attention & Sparse Indexer (Dh=32..256, MLA, MQA, SWA, Ragged, T<top_k) ===")
    torch.manual_seed(401)
    attn_cases = [
        ("Attn tiny T=1 Dh=32 MQA",       1,     4,  1,  32,  32,  True,  0,    0.0,  False, None),
        ("Attn T=17 Dh=64 non-causal",    17,    4,  2,  64,  64,  False, 0,    0.0,  False, None),
        ("Attn T=131 Dh=96 SWA1",         131,   4,  1,  96,  96,  True,  1,    0.0,  False, None),
        ("Attn T=131 Dh=128 SWA16+cap+s", 131,   8,  2,  128, 128, True,  16,   50.0, True,  None),
        ("Attn MLA 96/64",                131,   8,  8,  96,  64,  True,  0,    0.0,  False, None),
        ("Attn MLA 192/128",              131,   8,  8,  192, 128, True,  0,    0.0,  False, None),
        ("Attn Dh=256",                   131,   4,  2,  256, 256, True,  0,    0.0,  False, None),
        ("Attn Ragged 1tok+empty",        131,   8,  2,  128, 128, True,  0,    0.0,  False, [0, 1, 1, 18, 19, 67, 131, 131, 131]),
        ("Attn Ragged MAX_DOCS=16 (#50)", 256,   4,  2,  64,  64,  True,  0,    0.0,  False, [0, 145] + [256] * 15),
        ("Attn T=4096 SWA1024+cap",       4096,  8,  2,  128, 128, True,  1024, 50.0, True,  None),
        ("Attn T=16384 SWA1024",          16384, 8,  2,  128, 128, True,  1024, 0.0,  False, None),
    ]
    for cname, T, Hq, Hk, Dk, Dv, causal, win, cap, use_sink, cu_list in attn_cases:
        def _do(T=T, Hq=Hq, Hk=Hk, Dk=Dk, Dv=Dv, causal=causal, win=win, cap=cap, use_sink=use_sink, cu_list=cu_list):
            q = torch.randn(T, Hq, Dk, device="cuda", dtype=torch.bfloat16) * 0.4
            k = torch.randn(T, Hk, Dk, device="cuda", dtype=torch.bfloat16) * 0.4
            v = torch.randn(T, Hk, Dv, device="cuda", dtype=torch.bfloat16) * 0.4
            do = torch.randn(T, Hq, Dv, device="cuda", dtype=torch.bfloat16)
            sink = torch.randn(Hq, device="cuda", dtype=torch.bfloat16) * 0.2 if use_sink else None
            cu = torch.tensor(cu_list, device="cuda", dtype=torch.int32) if cu_list is not None else None
            attrs = [f"causal={'true' if causal else 'false'}"]
            if win > 0:
                attrs.append(f"window={win}")
            if cap > 0:
                attrs.append(f"softcap={cap}")
            if use_sink:
                attrs.append("sink=w_sink")
            if cu is not None:
                attrs.append("cu_seqlens=cu")
            sink_decl = '    param w_sink: [Hq] init="zeros"\n' if use_sink else ""
            cu_arg = f", cu: i32[{cu.numel()}]" if cu is not None else ""
            src = f"model SfAttn<T={T}, Hq={Hq}, Hk={Hk}, Dk={Dk}, Dv={Dv}>:\n{sink_decl}    def forward(q: [T, Hq, Dk], k: [T, Hk, Dk], v: [T, Hk, Dv]{cu_arg}) -> [T, Hq, Dv]:\n        return attn(q, k, v, {', '.join(attrs)})\n"
            r = SingleOpRunner(src)
            r.set_input("q", q); r.set_input("k", k); r.set_input("v", v)
            if use_sink and sink is not None:
                r.set_param("w_sink", sink)
            if cu is not None:
                r.set_input("cu", cu)
            r.set_grad_out(do, 0)
            r.run_fwdbwd()
            o_mt = r.get_out(0)
            dq_mt, dk_mt, dv_mt = r.get_input_grad("q"), r.get_input_grad("k"), r.get_input_grad("v")
            ds_mt = r.get_param_grad("w_sink") if use_sink else None
            cg_ok = r.test_cudagraph() if T <= 4096 else True
            sp = r.max_spills()
            r.close()
            fin = check_finite(o_mt, dq_mt, dk_mt, dv_mt, ds_mt)
            if T <= 256:
                qr, kr, vr = q.float().requires_grad_(True), k.float().requires_grad_(True), v.float().requires_grad_(True)
                sr = sink.float().requires_grad_(True) if (use_sink and sink is not None) else None
                if cu_list is not None:
                    outs = []
                    for d in range(len(cu_list) - 1):
                        s, e = cu_list[d], cu_list[d + 1]
                        if e > s:
                            outs.append(ref_attn_fp32(qr[s:e], kr[s:e], vr[s:e], causal=causal, window=win, softcap=cap, sink=sr))
                    or_ = torch.cat(outs, dim=0)
                else:
                    or_ = ref_attn_fp32(qr, kr, vr, causal=causal, window=win, softcap=cap, sink=sr)
                or_.backward(do.float())
                pairs = {"o": (o_mt, or_), "dv": (dv_mt, vr.grad)}
                zero_qk = (qr.grad.norm().item() == 0.0) and (kr.grad.norm().item() == 0.0)
                if zero_qk:
                    # Causal window=1 without sink has P[i,i]=1 => O=V, dQ=dK=0 identically; bound FP4 noise <= 5% of ||dV||.
                    dv_n = max(vr.grad.norm().item(), 1e-6)
                    qk_rel = max(dq_mt.float().norm().item(), dk_mt.float().norm().item()) / dv_n
                    qk_ok = qk_rel <= 0.05
                else:
                    pairs["dq"] = (dq_mt, qr.grad)
                    pairs["dk"] = (dk_mt, kr.grad)
                    qk_rel = 0.0
                    qk_ok = True
                if use_sink and ds_mt is not None and sr is not None:
                    pairs["dsink"] = (ds_mt, sr.grad)
                c_min, worst = min_cos_dict(pairs)
                if zero_qk:
                    worst = f"{worst} (zero-ref dq/dk rel={qk_rel:.3f})"
                o_ok = (min_cos_dict({"o": (o_mt, or_)})[0] >= 0.990) and qk_ok
            else:
                c_min = 1.0 if (fin and o_mt.float().norm().item() > 0 and dq_mt.float().norm().item() > 0) else 0.0
                worst = "large-finite"
                o_ok = True
            return c_min, sp, cg_ok, (fin and sp == 0 and bool(cg_ok) and o_ok and c_min >= 0.970), worst
        run_case("attn", cname, f"T={T},{Hq}/{Hk},{Dk}/{Dv}", _do)

    for cname, T, Hq, Hk, D, K_sp in [
        ("Sparse T<top_k (17<64)",   17,   4, 2, 128, 64),
        ("Sparse tiny top_k=4",      131,  4, 2, 128, 4),
        ("Sparse top_k=64",          131,  8, 2, 128, 64),
        ("Sparse T=4096 top_k=2048", 4096, 8, 2, 128, 2048),
    ]:
        def _do(T=T, Hq=Hq, Hk=Hk, D=D, K_sp=K_sp):
            H_I, D_I = 8, 64
            qi = torch.randn(T, H_I, D_I, device="cuda", dtype=torch.bfloat16) * 0.4
            ki = torch.randn(T, D_I, device="cuda", dtype=torch.bfloat16) * 0.4
            wi = torch.rand(T, H_I, device="cuda", dtype=torch.bfloat16) * 0.8 + 0.2
            q = torch.randn(T, Hq, D, device="cuda", dtype=torch.bfloat16) * 0.4
            k = torch.randn(T, Hk, D, device="cuda", dtype=torch.bfloat16) * 0.4
            v = torch.randn(T, Hk, D, device="cuda", dtype=torch.bfloat16) * 0.4
            do = torch.randn(T, Hq, D, device="cuda", dtype=torch.bfloat16)
            src = f"model SfSparse<T={T}, Hq={Hq}, Hk={Hk}, D={D}, Hi={H_I}, Di={D_I}, K={K_sp}>:\n    def forward(q: [T, Hq, D], k: [T, Hk, D], v: [T, Hk, D], qi: [T, Hi, Di], ki: [T, Di], wi: [T, Hi]) -> ([T, Hq, D], i32[T, K]):\n        idx = sparse_index(qi, ki, wi, top_k=K)\n        o = attn(q, k, v, causal=true, indices=idx)\n        return o, idx\n"
            r = SingleOpRunner(src)
            r.set_input("q", q); r.set_input("k", k); r.set_input("v", v)
            r.set_input("qi", qi); r.set_input("ki", ki); r.set_input("wi", wi)
            r.set_grad_out(do, 0)
            r.run_fwdbwd()
            o_mt, idx_mt = r.get_out(0), r.get_out(1)
            dq_mt, dk_mt, dv_mt = r.get_input_grad("q"), r.get_input_grad("k"), r.get_input_grad("v")
            cg_ok = r.test_cudagraph() if T <= 131 else True
            sp = r.max_spills()
            r.close()
            qpos = torch.arange(T, device="cuda", dtype=torch.int32)[:, None]
            causal_ok = bool(((idx_mt <= qpos) & (idx_mt >= -1)).all().item())
            fin = check_finite(o_mt, dq_mt, dk_mt, dv_mt)
            if T <= 131:
                qr, kr, vr = q.float().requires_grad_(True), k.float().requires_grad_(True), v.float().requires_grad_(True)
                or_ = ref_attn_fp32(qr, kr, vr, causal=True, indices=idx_mt)
                or_.backward(do.float())
                c_min, worst = min_cos_dict({"o": (o_mt, or_), "dq": (dq_mt, qr.grad), "dk": (dk_mt, kr.grad), "dv": (dv_mt, vr.grad)})
                o_ok = min_cos_dict({"o": (o_mt, or_)})[0] >= 0.990
            else:
                c_min, worst = (1.0 if (fin and causal_ok and o_mt.float().norm().item() > 0) else 0.0), "large-causal"
                o_ok = True
            return c_min, sp, cg_ok, (fin and causal_ok and sp == 0 and bool(cg_ok) and o_ok and c_min >= 0.970), f"causal={causal_ok} {worst}"
        run_case("attn", cname, f"T={T},K={K_sp}", _do)


def cliff_attn() -> None:
    print("\n=== [PERF-CLIFF 4] Flex-Attention Stability (Dh=64/96/128/192/256, T=3000, SWA/Softcap/Sink/Ragged) ===")
    torch.manual_seed(804)
    # (label, T, Hq, Hk, Dk, Dv, win, cap, use_sink, n_docs, base_key, min_ratio)
    # Physics/godfile-calibrated baselines on GB10:
    # - MLA 192/128 uses half-rate MXFP8 QK tail + BQ=64 (untouched godfile=57.1 TF); gate >=45% of D=128 AND T=3000 >=65% of MLA T=4096.
    # - ragged 2docs (2x2048) passes full >=65% vs D=128; ragged 8docs (8x512, 8x fewer FLOPs, godfile=21.9 TF=18.9%) gated >=30% of D=128.
    a_cases = [
        ("canon D=128",      4096, 32, 8,  128, 128, 0,    0.0,  False, 1, "d128", 0.65),
        ("T=3000",           3000, 32, 8,  128, 128, 0,    0.0,  False, 1, "d128", 0.65),
        ("Dh=64",            4096, 32, 8,  64,  64,  0,    0.0,  False, 1, "d128", 0.65),
        ("Dh=96",            4096, 32, 8,  96,  96,  0,    0.0,  False, 1, "d128", 0.65),
        ("MLA 192/128",      4096, 32, 32, 192, 128, 0,    0.0,  False, 1, "d128", 0.45),
        ("MLA 192/128 T3k",  3000, 32, 32, 192, 128, 0,    0.0,  False, 1, "mla",  0.65),
        ("Dh=256",           4096, 16, 4,  256, 256, 0,    0.0,  False, 1, "d128", 0.65),
        ("softcap=50",       4096, 32, 8,  128, 128, 0,    50.0, False, 1, "d128", 0.65),
        ("sink+cap",         4096, 32, 8,  128, 128, 0,    50.0, True,  1, "d128", 0.65),
        ("SWA=1024",         4096, 32, 8,  128, 128, 1024, 0.0,  False, 1, "d128", 0.65),
        ("ragged 2docs",     4096, 32, 8,  128, 128, 0,    0.0,  False, 2, "d128", 0.65),
        ("ragged 8docs",     4096, 32, 8,  128, 128, 0,    0.0,  False, 8, "d128", 0.30),
    ]
    bases: dict[str, float] = {}
    for lbl, T, Hq, Hk, Dk, Dv, win, cap, use_sink, n_docs, bkey, min_r in a_cases:
        try:
            q = torch.randn(T, Hq, Dk, device="cuda", dtype=torch.bfloat16) * 0.4
            k = torch.randn(T, Hk, Dk, device="cuda", dtype=torch.bfloat16) * 0.4
            v = torch.randn(T, Hk, Dv, device="cuda", dtype=torch.bfloat16) * 0.4
            do = torch.randn(T, Hq, Dv, device="cuda", dtype=torch.bfloat16)
            sink = torch.randn(Hq, device="cuda", dtype=torch.bfloat16) * 0.2 if use_sink else None
            cu = torch.linspace(0, T, n_docs + 1, device="cuda").to(torch.int32) if n_docs > 1 else None
            attrs = ["causal=true"]
            if win > 0:
                attrs.append(f"window={win}")
            if cap > 0:
                attrs.append(f"softcap={cap}")
            if use_sink:
                attrs.append("sink=w_sink")
            if cu is not None:
                attrs.append("cu_seqlens=cu")
            sdecl = '    param w_sink: [Hq] init="zeros"\n' if use_sink else ""
            cu_sig = f", cu: i32[{n_docs + 1}]" if cu is not None else ""
            src = f"model CA<T={T}, Hq={Hq}, Hk={Hk}, Dk={Dk}, Dv={Dv}>:\n{sdecl}    def forward(q: [T, Hq, Dk], k: [T, Hk, Dk], v: [T, Hk, Dv]{cu_sig}) -> [T, Hq, Dv]:\n        return attn(q, k, v, {', '.join(attrs)})\n"
            r = SingleOpRunner(src)
            r.set_input("q", q); r.set_input("k", k); r.set_input("v", v)
            if use_sink and sink is not None:
                r.set_param("w_sink", sink)
            if cu is not None:
                r.set_input("cu", cu)
            r.set_grad_out(do, 0)
            ms = r.time_fwdbwd_ms(2, 5)
            r.close()
            if n_docs > 1:
                tl = T // n_docs
                act_e = n_docs * (tl * (tl + 1)) // 2
            elif win > 0:
                we = min(win - 1, T - 1)
                act_e = (we + 1) * T - (we * (we + 1)) // 2
            else:
                act_e = (T * (T + 1)) // 2
            fb_fl = (2.0 * (Dk + Dv) + 6.0 * Dk + 4.0 * Dv) * Hq * act_e
            tf = fb_fl / (ms * 1e9)
            if lbl == "canon D=128":
                bases["d128"] = tf
            elif lbl == "MLA 192/128":
                bases["mla"] = tf
            rec_cliff("attn", "FlexAttn", lbl, f"T={T},{Dk}/{Dv}", tf, bases[bkey], "TF", min_ratio=min_r)
            del q, k, v, do, sink, cu
        except Exception as exc:
            rec(CaseResult("attn", f"CLIFF:FlexAttn {lbl}", f"T={T},{Dk}/{Dv}", "FAIL", detail=str(exc)[:120]))
        cleanup()
