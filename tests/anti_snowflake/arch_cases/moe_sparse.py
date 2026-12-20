"""Real frontier MoE & sparse-attention architectures (04 Qwen3-Next, 05 Kimi-K3.1, 06 DeepSeek-V3.2, 08 gpt-oss)."""

from __future__ import annotations

import textwrap

from tests.anti_snowflake.arch_cases.spec import ArchSpec


def _qwen3_next_spec() -> ArchSpec:
    # 04. Qwen/Qwen3-Next-80B-A3B (GDN GVA + 512E MoE + Sigmoid-Gated Shared Expert + Gated Attn Dh=256, B=8 x 4096)
    return ArchSpec(
        name="04_qwen3_next_80b_gdn_512e",
        category="real",
        tier="frontier",
        regime="batch-32k",
        source=textwrap.dedent("""\
            block Qwen3NextGDN<D=2048, H_k=16, H_v=32, Dh=128, K_conv=4, E=512, K_top=10, H_e=512, H_sh=512>:
                param w_n1:    [D] init="zeros"
                param w_qkv:   [H_k * Dh + H_k * Dh + H_v * Dh, D]
                param w_conv:  [H_k * Dh + H_k * Dh + H_v * Dh, K_conv]
                param w_z:     [H_v * Dh, D]
                param w_g:     [H_v, D]
                param w_beta:  [H_v, D]
                param w_onorm: [Dh] init="ones"
                param w_o:     [D, H_v * Dh]
                param w_n2:    [D] init="zeros"
                param w_rtr:   [E, D]
                param w_eg:    [E, H_e, D]
                param w_eu:    [E, H_e, D]
                param w_ed:    [E, D, H_e]
                param w_sg:    [H_sh, D]
                param w_su:    [H_sh, D]
                param w_sd:    [D, H_sh]
                param w_sgate: [1, D]
                def forward(x: [T, D], cu_seqlens: i32[9]) -> [T, D]:
                    h = rmsnorm(x, w_n1, w_offset=1.0)
                    qkv = silu(conv1d(linear(h, w_qkv, precision="nvfp4_e8"), w_conv, cu_seqlens=cu_seqlens))
                    q, k, v = split(qkv, [H_k * Dh, H_k * Dh, H_v * Dh])
                    g = -exp(linear(h, w_g, precision="nvfp4_e8"))
                    beta = sigmoid(linear(h, w_beta, precision="nvfp4_e8"))
                    o = gdn(q.view(T, H_k, Dh), k.view(T, H_k, Dh), v.view(T, H_v, Dh), g, beta, cu_seqlens=cu_seqlens, l2norm=true)
                    z = linear(h, w_z, precision="nvfp4_e8").view(T, H_v, Dh)
                    o = (rmsnorm(o, w_onorm) * silu(z)).view(T, H_v * Dh)
                    x = x + linear(o, w_o, precision="nvfp4_e8")
                    h2 = rmsnorm(x, w_n2, w_offset=1.0)
                    logits = linear(h2, w_rtr, precision="bf16")
                    y_moe = moe(h2, logits, w_eg, w_eu, w_ed, top_k=K_top, norm_topk=true, routing="softmax")
                    y_sh = linear(silu(linear(h2, w_sg, precision="nvfp4_e8")) * linear(h2, w_su, precision="nvfp4_e8"), w_sd, precision="nvfp4_e8") * sigmoid(linear(h2, w_sgate, precision="nvfp4_e8"))
                    return x + y_moe + y_sh

            block Qwen3NextGatedAttn<D=2048, H=16, H_kv=2, Dh=256, E=512, K_top=10, H_e=512>:
                param w_n1:     [D] init="zeros"
                param w_q_gate: [2 * H * Dh, D]
                param w_k:      [H_kv * Dh, D]
                param w_v:      [H_kv * Dh, D]
                param w_qn:     [Dh] init="zeros"
                param w_kn:     [Dh] init="zeros"
                param w_o:      [D, H * Dh]
                param w_n2:     [D] init="zeros"
                param w_rtr:    [E, D]
                param w_eg:     [E, H_e, D]
                param w_eu:     [E, H_e, D]
                param w_ed:     [E, D, H_e]
                def forward(x: [T, D], pos: i32[T], cu_seqlens: i32[9]) -> [T, D]:
                    h = rmsnorm(x, w_n1, w_offset=1.0)
                    q_raw, o_gate = split(linear(h, w_q_gate, precision="nvfp4_e8"), [H * Dh, H * Dh])
                    q = rmsnorm(q_raw.view(T, H, Dh), w_qn, w_offset=1.0)
                    k = rmsnorm(linear(h, w_k, precision="nvfp4_e8").view(T, H_kv, Dh), w_kn, w_offset=1.0)
                    v = linear(h, w_v, precision="nvfp4_e8").view(T, H_kv, Dh)
                    q, k = rope(q, k, pos, rotary_dim=64, theta=10000000.0)
                    o = attn(q, k, v, causal=true, cu_seqlens=cu_seqlens, precision="nvfp4").view(T, H * Dh) * sigmoid(o_gate)
                    x = x + linear(o, w_o, precision="nvfp4_e8")
                    h2 = rmsnorm(x, w_n2, w_offset=1.0)
                    logits = linear(h2, w_rtr, precision="bf16")
                    return x + moe(h2, logits, w_eg, w_eu, w_ed, top_k=K_top, norm_topk=true, routing="softmax")

            model Arch04Qwen3Next<T=32768, D=2048>:
                b0 = Qwen3NextGDN<D=D>()
                b1 = Qwen3NextGatedAttn<D=D>()
                def forward(x: bf16[T, D], pos: i32[T], cu_seqlens: i32[9], dy: bf16[T, D]):
                    x = b0(x, cu_seqlens)
                    y = b1(x, pos, cu_seqlens)
                    return sum(cast(y * dy, "f32")), y
        """),
        input_specs={
            "x": ((32768, 2048), "bf16"), "pos": ((32768,), "i32"),
            "cu_seqlens": ((9,), "i32"), "dy": ((32768, 2048), "bf16"),
        },
        min_y_cos=0.98, min_g_cos=0.85, min_speedup=1.25, bench_iters=3, has_stochastic_ops=True,
    )


def _kimi_k31_spec() -> ArchSpec:
    # 05. moonshotai/Kimi-K3.1-Pro (Vector-Decay KDA + NoPE MLA + Cross-Layer AttnRes + 128E MoE, B=8 x 4096)
    return ArchSpec(
        name="05_kimi_k31_kda_nopemla_attnres",
        category="real",
        tier="frontier",
        regime="batch-32k",
        source=textwrap.dedent("""\
            block KimiKDA<D=7168, H_k=16, H_v=32, Dh=128, K_conv=4, E=128, K_top=8, H_e=1024>:
                param w_n1:    [D] init="ones"
                param w_qkv:   [H_k * Dh + H_k * Dh + H_v * Dh, D]
                param w_conv:  [H_k * Dh + H_k * Dh + H_v * Dh, K_conv]
                param w_g_kda: [H_v * Dh, D]
                param w_beta:  [H_v, D]
                param w_z:     [H_v * Dh, D]
                param w_onorm: [Dh] init="ones"
                param w_o:     [D, H_v * Dh]
                param w_ar_q:  [D]
                param w_n2:    [D] init="ones"
                param w_rtr:   [E, D]
                param w_eg:    [E, H_e, D]
                param w_eu:    [E, H_e, D]
                param w_ed:    [E, D, H_e]
                def forward(x: [T, D], bank: [T, D], cu_seqlens: i32[9]) -> [T, D]:
                    h = rmsnorm(x, w_n1)
                    qkv = silu(conv1d(linear(h, w_qkv, precision="nvfp4_e8"), w_conv, cu_seqlens=cu_seqlens))
                    q, k, v = split(qkv, [H_k * Dh, H_k * Dh, H_v * Dh])
                    g = -exp(linear(h, w_g_kda, precision="nvfp4_e8").view(T, H_v, Dh))
                    beta = sigmoid(linear(h, w_beta, precision="nvfp4_e8"))
                    o = kda(q.view(T, H_k, Dh), k.view(T, H_k, Dh), v.view(T, H_v, Dh), g, beta, cu_seqlens=cu_seqlens, l2norm=true)
                    z = linear(h, w_z, precision="nvfp4_e8").view(T, H_v, Dh)
                    o = (rmsnorm(o, w_onorm) * silu(z)).view(T, H_v * Dh)
                    x = x + linear(o, w_o, precision="nvfp4_e8")
                    x = attn_res(x, bank, w_ar_q)
                    h2 = rmsnorm(x, w_n2)
                    logits = linear(h2, w_rtr, precision="bf16")
                    return x + moe(h2, logits, w_eg, w_eu, w_ed, top_k=K_top, norm_topk=true, routing="sigmoid")

            block KimiNoPEMLA<D=7168, H=56, D_C=512, Dh=128>:
                param w_n1:   [D] init="ones"
                param w_q:    [H * Dh, D]
                param w_kv_c: [D_C, D]
                param w_k_up: [H * Dh, D_C]
                param w_v_up: [H * Dh, D_C]
                param w_o:    [D, H * Dh]
                param w_ar_q: [D]
                def forward(x: [T, D], bank: [T, D], cu_seqlens: i32[9]) -> [T, D]:
                    h = rmsnorm(x, w_n1)
                    q = linear(h, w_q, precision="nvfp4_e8").view(T, H, Dh)
                    c_kv = linear(h, w_kv_c, precision="nvfp4_e8")
                    k = linear(c_kv, w_k_up, precision="nvfp4_e8").view(T, H, Dh)
                    v = linear(c_kv, w_v_up, precision="nvfp4_e8").view(T, H, Dh)
                    o = attn(q, k, v, causal=true, cu_seqlens=cu_seqlens, precision="nvfp4").view(T, H * Dh)
                    x = x + linear(o, w_o, precision="nvfp4_e8")
                    return attn_res(x, bank, w_ar_q)

            model Arch05KimiK31<T=32768, D=7168>:
                b0 = KimiKDA<D=D>()
                b1 = KimiNoPEMLA<D=D>()
                def forward(x: bf16[T, D], cu_seqlens: i32[9], dy: bf16[T, D]):
                    bank = x
                    x = b0(x, bank, cu_seqlens)
                    y = b1(x, bank, cu_seqlens)
                    return sum(cast(y * dy, "f32")), y
        """),
        input_specs={
            "x": ((32768, 7168), "bf16"), "cu_seqlens": ((9,), "i32"), "dy": ((32768, 7168), "bf16"),
        },
        min_y_cos=0.98, min_g_cos=0.85, min_speedup=1.30, min_l2_regions=1, bench_iters=3, has_stochastic_ops=True,
    )


def _deepseek_v32_spec() -> ArchSpec:
    # 06. deepseek-ai/DeepSeek-V3.2-671B (4-stream mHC + MLA Dk=192/Dv=128 + DSA + KL + 256E MoE + Engram, B=8 x 4096)
    return ArchSpec(
        name="06_deepseek_v32_671b_mhc_dsa",
        category="real",
        tier="frontier",
        regime="batch-32k",
        source=textwrap.dedent("""\
            block DeepSeekV32mHC<D=7168, N_STR=4, H=56, D_NOPE=128, D_ROPE=64, D_V=128, D_C=512, H_IDX=4, D_IDX=64, TOP_K=512, E=256, K_TOP=8, H_E=2048>:
                param w_n1:     [D] init="ones"
                param w_q_nope: [H * D_NOPE, D]
                param w_q_rope: [H * D_ROPE, D]
                param w_kv_c:   [D_C, D]
                param w_k_nope: [H * D_NOPE, D_C]
                param w_k_rope: [H * D_ROPE, D_C]
                param w_v_up:   [H * D_V, D_C]
                param w_iq:     [H_IDX * D_IDX, D]
                param w_ik:     [D_IDX, D]
                param w_iw:     [H_IDX, D]
                param w_o:      [D, H * D_V]
                param mhc_a_m:  [N_STR, N_STR] init="eye"
                param mhc_a_o:  [N_STR] init="zeros"
                param w_n2:     [D] init="ones"
                param w_rtr:    [E, D]
                param w_eg:     [E, H_E, D]
                param w_eu:     [E, H_E, D]
                param w_ed:     [E, D, H_E]
                param w_sg:     [H_E, D]
                param w_su:     [H_E, D]
                param w_sd:     [D, H_E]
                param mhc_f_m:  [N_STR, N_STR] init="eye"
                param mhc_f_o:  [N_STR] init="zeros"
                def forward(streams: [T, N_STR, D], pos: i32[T], cu_seqlens: i32[9]) -> ([T, N_STR, D], f32[]):
                    x0 = streams[:, 0, :].view(T, D)
                    h = rmsnorm(x0, w_n1)
                    h_idx = stop_grad(h)
                    q_i = linear(h_idx, w_iq, precision="nvfp4_e8").view(T, H_IDX, D_IDX)
                    k_i = linear(h_idx, w_ik, precision="nvfp4_e8")
                    w_i = linear(h_idx, w_iw, precision="nvfp4_e8")
                    idx = sparse_index(q_i, k_i, w_i, top_k=TOP_K, cu_seqlens=cu_seqlens)
                    q_nope = linear(h, w_q_nope, precision="nvfp4_e8").view(T, H, D_NOPE)
                    q_rope = rope(linear(h, w_q_rope, precision="nvfp4_e8").view(T, H, D_ROPE), pos, theta=10000.0)
                    q = concat(q_nope, q_rope, dim=-1)
                    c_kv = linear(h, w_kv_c, precision="nvfp4_e8")
                    k_nope = linear(c_kv, w_k_nope, precision="nvfp4_e8").view(T, H, D_NOPE)
                    k_rope = rope(linear(c_kv, w_k_rope, precision="nvfp4_e8").view(T, H, D_ROPE), pos, theta=10000.0)
                    k = concat(k_nope, k_rope, dim=-1)
                    v = linear(c_kv, w_v_up, precision="nvfp4_e8").view(T, H, D_V)
                    o, p_t = attn(q, k, v, causal=true, indices=idx, cu_seqlens=cu_seqlens, return_p_teacher=true, precision="nvfp4")
                    l_idx = sparse_index_kl(q_i, k_i, w_i, idx, p_t)
                    streams = mhc(streams, linear(o.view(T, H * D_V), w_o, precision="nvfp4_e8"), mhc_a_m, mhc_a_o, iters=4)
                    x1 = streams[:, 0, :].view(T, D)
                    h2 = rmsnorm(x1, w_n2)
                    logits = linear(h2, w_rtr, precision="bf16")
                    y_moe = moe(h2, logits, w_eg, w_eu, w_ed, top_k=K_TOP, norm_topk=true, routing="sigmoid")
                    y_sh = linear(silu(linear(h2, w_sg, precision="nvfp4_e8")) * linear(h2, w_su, precision="nvfp4_e8"), w_sd, precision="nvfp4_e8")
                    return mhc(streams, y_moe + y_sh, mhc_f_m, mhc_f_o, iters=4), l_idx

            model Arch06DeepSeek671B<T=32768, D=7168, N_STR=4, N_ENG=32768, D_ENG=256>:
                param w_eng_tbl: [N_ENG, D_ENG]
                param w_eng_k:   [D, D_ENG]
                param w_eng_v:   [D, D_ENG]
                param w_expand:  [N_STR * D, D]
                blk = DeepSeekV32mHC<D=D, N_STR=N_STR>()
                def forward(x: bf16[T, D], tokens: i32[T], pos: i32[T], cu_seqlens: i32[9], dy: bf16[T, D]):
                    x = engram(x, tokens, w_eng_tbl, w_eng_k, w_eng_v, n_hashes=4, pos=pos)
                    streams = linear(x, w_expand, precision="nvfp4_e8").view(T, N_STR, D)
                    streams, l_idx = blk(streams, pos, cu_seqlens)
                    y = streams[:, 0, :].view(T, D)
                    return sum(cast(y * dy, "f32")) + l_idx, y
        """),
        input_specs={
            "x": ((32768, 7168), "bf16"), "tokens": ((32768,), "i32"),
            "pos": ((32768,), "i32"), "cu_seqlens": ((9,), "i32"), "dy": ((32768, 7168), "bf16"),
        },
        min_y_cos=0.98, min_g_cos=0.85, min_speedup=1.25, bench_iters=2, has_stochastic_ops=True,
    )


def _gpt_oss_spec() -> ArchSpec:
    # 08. openai/gpt-oss-120b (Learned Per-Head Sinks + SWA-128 + Dh=64 + Biased QKV/O + 128E MoE, B=8 x 4096)
    return ArchSpec(
        name="08_gpt_oss_120b_sinks_128e",
        category="real",
        tier="frontier",
        regime="batch-32k",
        source=textwrap.dedent("""\
            model Arch08GptOss<T=32768, D=2880, H=64, H_kv=8, Dh=64, E=128, K_top=4, H_e=2560, WIN=128>:
                param w_n1:   [D] init="ones"
                param w_q:    [H * Dh, D]
                param b_q:    [H * Dh] init="zeros"
                param w_k:    [H_kv * Dh, D]
                param b_k:    [H_kv * Dh] init="zeros"
                param w_v:    [H_kv * Dh, D]
                param b_v:    [H_kv * Dh] init="zeros"
                param w_sink: [H] init="zeros"
                param w_o:    [D, H * Dh]
                param b_o:    [D] init="zeros"
                param w_n2:   [D] init="ones"
                param w_rtr:  [E, D]
                param w_eg:   [E, H_e, D]
                param w_eu:   [E, H_e, D]
                param w_ed:   [E, D, H_e]
                def forward(x: bf16[T, D], pos: i32[T], cu_seqlens: i32[9], dy: bf16[T, D]):
                    h = rmsnorm(x, w_n1)
                    q = (linear(h, w_q, precision="nvfp4_e8") + b_q).view(T, H, Dh)
                    k = (linear(h, w_k, precision="nvfp4_e8") + b_k).view(T, H_kv, Dh)
                    v = (linear(h, w_v, precision="nvfp4_e8") + b_v).view(T, H_kv, Dh)
                    q, k = rope(q, k, pos, theta=150000.0)
                    o = attn(q, k, v, causal=true, window=WIN, sink=w_sink, cu_seqlens=cu_seqlens, precision="nvfp4").view(T, H * Dh)
                    x = x + linear(o, w_o, precision="nvfp4_e8") + b_o
                    h2 = rmsnorm(x, w_n2)
                    logits = linear(h2, w_rtr, precision="bf16")
                    y = x + moe(h2, logits, w_eg, w_eu, w_ed, top_k=K_top, norm_topk=true, routing="softmax")
                    return sum(cast(y * dy, "f32")), y
        """),
        input_specs={
            "x": ((32768, 2880), "bf16"), "pos": ((32768,), "i32"),
            "cu_seqlens": ((9,), "i32"), "dy": ((32768, 2880), "bf16"),
        },
        min_y_cos=0.98, min_g_cos=0.85, min_speedup=1.25, bench_iters=3, has_stochastic_ops=True,
    )


def build_moe_sparse_cases() -> list[ArchSpec]:
    """Return real frontier MoE & DSA/MLA architecture cases (04, 05, 06, 08)."""
    return [
        _qwen3_next_spec(),
        _kimi_k31_spec(),
        _deepseek_v32_spec(),
        _gpt_oss_spec(),
    ]
