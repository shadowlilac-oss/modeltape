"""Internal-only dummy .tape DSL fixtures for unit & integration tests.

ModelTape ships ZERO user-facing model definitions; real `.tape` architectures live outside this repo.
"""

from __future__ import annotations

DUMMY_DENSE_GQA = """
block DummyDenseLayer<D=4096, H=32, H_kv=8, Dh=128, F=14336, THETA=500000.0>:
    param w_n1:   [D]        init="ones"
    param w_q:    [H * Dh, D]
    param w_k:    [H_kv * Dh, D]
    param w_v:    [H_kv * Dh, D]
    param w_o:    [D, H * Dh]

    param w_n2:   [D]        init="ones"
    param w_gate: [F, D]
    param w_up:   [F, D]
    param w_down: [D, F]

    def forward(x: [T, D], pos: i32[T], cu_seqlens = none) -> [T, D]:
        h = rmsnorm(x, w_n1)
        q = linear(h, w_q).view(T, H, Dh)
        k = linear(h, w_k).view(T, H_kv, Dh)
        v = linear(h, w_v).view(T, H_kv, Dh)
        q, k = rope(q, k, pos, theta=THETA)
        o = attn(q, k, v, causal=true, cu_seqlens=cu_seqlens).view(T, H * Dh)
        x = x + linear(o, w_o)

        h = rmsnorm(x, w_n2)
        ffn = linear(silu(linear(h, w_gate)) * linear(h, w_up), w_down)
        return x + ffn


model DummyDenseGQA<L=32, V=128256, D=4096, H=32, H_kv=8, Dh=128, F=14336, T=4096, MAX_DOCS=0>:
    param w_tok: [V, D]
    param w_out: [D] init="ones"
    param w_lm:  [V, D]
    layers = [DummyDenseLayer<D=D, H=H, H_kv=H_kv, Dh=Dh, F=F>() for _ in 0..L]

    def forward(tokens: i32[T], targets: i32[T], pos: i32[T], cu_seqlens: i32[MAX_DOCS + 1 if MAX_DOCS > 0 else 0] = none) -> f32[]:
        x = embed(tokens, w_tok)
        @recompute
        for layer in layers:
            x = layer(x, pos, cu_seqlens)
        x = rmsnorm(x, w_out)
        return ce(x, w_lm, targets, cu_seqlens=cu_seqlens)
"""

DUMMY_HYBRID_GDN_MOE = """
block GDNMoELayer<D=4096, H_k=16, H_v=32, Dh=128, K_conv=4, E=128, K_top=8, H_e=1536, BIAS_GAMMA=0.0>:
    param w_n1:    [D] init="ones"
    param w_qkv:   [H_k * Dh + H_k * Dh + H_v * Dh, D]
    param w_conv:  [H_k * Dh + H_k * Dh + H_v * Dh, K_conv]
    param w_z:     [H_v * Dh, D]
    param w_g:     [H_v, D]
    param w_beta:  [H_v, D]
    param w_onorm: [Dh] init="ones"
    param w_o:     [D, H_v * Dh]

    param w_n2:    [D] init="ones"
    param w_rtr:   [E, D]
    buffer b_rtr:  f32[E] init="zeros"
    param w_eg:    [E, H_e, D]
    param w_eu:    [E, H_e, D]
    param w_ed:    [E, D, H_e]

    def forward(x: [T, D], pos: i32[T], cu_seqlens = none) -> ([T, D], f32[]):
        h = rmsnorm(x, w_n1)
        qkv = silu(conv1d(linear(h, w_qkv), w_conv, cu_seqlens=cu_seqlens))
        q, k, v = split(qkv, [H_k * Dh, H_k * Dh, H_v * Dh])
        g = -exp(linear(h, w_g))
        beta = sigmoid(linear(h, w_beta))
        o = gdn(q.view(T, H_k, Dh), k.view(T, H_k, Dh), v.view(T, H_v, Dh), g, beta, l2norm=true, cu_seqlens=cu_seqlens)
        z = linear(h, w_z).view(T, H_v, Dh)
        o = (rmsnorm(o, w_onorm) * silu(z)).view(T, H_v * Dh)
        x = x + linear(o, w_o)

        h = rmsnorm(x, w_n2)
        logits = linear(h, w_rtr, precision="bf16")
        ffn, m_idx = moe(h, logits, w_eg, w_eu, w_ed, top_k=K_top, norm_topk=true, routing="softmax", bias=b_rtr, bias_gamma=BIAS_GAMMA, return_idx=true)
        l_lb, l_rz = moe_aux_loss(logits, m_idx, routing="softmax", aux_mode="global", cu_seqlens=cu_seqlens)
        return x + ffn, 0.001 * l_lb + 0.001 * l_rz


block QSAMoELayer<D=4096, H=32, H_kv=8, Dh=128, H_idx=4, D_idx=64, TOP_K=2048, E=128, K_top=8, H_e=1536, BIAS_GAMMA=0.0>:
    param w_n1:   [D] init="ones"
    param w_q:    [H * Dh, D]
    param w_k:    [H_kv * Dh, D]
    param w_v:    [H_kv * Dh, D]
    param w_qn:   [Dh] init="ones"
    param w_kn:   [Dh] init="ones"
    param w_sink: [H] init="zeros"
    param w_iq:   [H_idx * D_idx, D]
    param w_ik:   [D_idx, D]
    param w_iw:   [H_idx, D]
    param w_o:    [D, H * Dh]

    param w_n2:   [D] init="ones"
    param w_rtr:  [E, D]
    buffer b_rtr: f32[E] init="zeros"
    param w_eg:   [E, H_e, D]
    param w_eu:   [E, H_e, D]
    param w_ed:   [E, D, H_e]

    def forward(x: [T, D], pos: i32[T], cu_seqlens = none) -> ([T, D], f32[]):
        h = rmsnorm(x, w_n1)
        h_idx = stop_grad(h)
        q_i = linear(h_idx, w_iq).view(T, H_idx, D_idx)
        k_i = linear(h_idx, w_ik)
        w_i = linear(h_idx, w_iw)
        idx = sparse_index(q_i, k_i, w_i, top_k=TOP_K, cu_seqlens=cu_seqlens)
        q = rmsnorm(linear(h, w_q).view(T, H, Dh), w_qn)
        k = rmsnorm(linear(h, w_k).view(T, H_kv, Dh), w_kn)
        v = linear(h, w_v).view(T, H_kv, Dh)
        q, k = rope(q, k, pos, theta=1000000.0)
        o, p_t = attn(q, k, v, causal=true, sink=w_sink, indices=idx, cu_seqlens=cu_seqlens, return_p_teacher=true)
        l_idx = sparse_index_kl(q_i, k_i, w_i, idx, p_t)
        x = x + linear(o.view(T, H * Dh), w_o)

        h = rmsnorm(x, w_n2)
        logits = linear(h, w_rtr, precision="bf16")
        ffn, m_idx = moe(h, logits, w_eg, w_eu, w_ed, top_k=K_top, norm_topk=true, routing="softmax", bias=b_rtr, bias_gamma=BIAS_GAMMA, return_idx=true)
        l_lb, l_rz = moe_aux_loss(logits, m_idx, routing="softmax", aux_mode="global", cu_seqlens=cu_seqlens)
        return x + ffn, l_idx + 0.001 * l_lb + 0.001 * l_rz


model DummyHybridGDNMoE<L=32, V=151936, D=4096, H=32, H_kv=8, H_v=32, Dh=128, H_idx=4, D_idx=64, TOP_K=2048, E=128, K_top=8, H_e=1536, N_ENG=65536, D_ENG=256, ENG_OFFLOAD="gpu", T=4096, MAX_DOCS=0, BIAS_GAMMA=0.0>:
    param w_tok:      [V, D]
    param w_eng_tbl:  [N_ENG, D_ENG]
    param w_eng_k:    [D, D_ENG]
    param w_eng_v:    [D, D_ENG]
    param w_out:      [D] init="ones"
    param w_lm:       [V, D]
    param w_mtp_en:   [D] init="ones"
    param w_mtp_proj: [D, 2 * D]
    param w_mtp_out:  [D] init="ones"

    layers = [
        QSAMoELayer<D=D, H=H, H_kv=H_kv, Dh=Dh, H_idx=H_idx, D_idx=D_idx, TOP_K=TOP_K, E=E, K_top=K_top, H_e=H_e, BIAS_GAMMA=BIAS_GAMMA>()
        if (i % 4 == 3)
        else GDNMoELayer<D=D, H_k=H_kv, H_v=H_v, Dh=Dh, E=E, K_top=K_top, H_e=H_e, BIAS_GAMMA=BIAS_GAMMA>()
        for i in 0..L
    ]

    def forward(tokens: i32[T], targets: i32[T], pos: i32[T], cu_seqlens: i32[MAX_DOCS + 1 if MAX_DOCS > 0 else 0] = none) -> f32[]:
        x = embed(tokens, w_tok)
        x = engram(x, tokens, w_eng_tbl, w_eng_k, w_eng_v, n_hashes=4, offload=ENG_OFFLOAD, pos=pos)
        aux_loss = 0.0
        @recompute
        for layer in layers:
            x, l_aux = layer(x, pos, cu_seqlens)
            aux_loss += l_aux
        h_main = rmsnorm(x, w_out)
        loss_main = ce(h_main, w_lm, targets, cu_seqlens=cu_seqlens)
        e_next = rmsnorm(embed(targets, w_tok), w_mtp_en)
        h_mtp = rmsnorm(linear(concat(h_main, e_next, dim=-1), w_mtp_proj), w_mtp_out)
        loss_mtp = ce(h_mtp, w_lm, targets, shift=1, cu_seqlens=cu_seqlens, pos=pos)
        return loss_main + 0.3 * loss_mtp + aux_loss / L
"""

DUMMY_MLA_MHC_MOE = """
block DummyMLAmHCLayer<D=4096, N_STR=4, H=32, D_NOPE=128, D_ROPE=64, D_V=128, D_C=512, H_IDX=4, D_IDX=64, TOP_K=2048, E=64, K_TOP=6, H_E=1536, BIAS_GAMMA=0.0>:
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
    buffer b_rtr:   f32[E] init="zeros"
    param w_eg:     [E, H_E, D]
    param w_eu:     [E, H_E, D]
    param w_ed:     [E, D, H_E]
    param mhc_f_m:  [N_STR, N_STR] init="eye"
    param mhc_f_o:  [N_STR] init="zeros"

    def forward(streams: [T, N_STR, D], pos: i32[T], cu_seqlens = none) -> ([T, N_STR, D], f32[]):
        // Read primary residual stream 0 -> MLA + DSA sparse attention + Indexer KL -> mHC Sinkhorn update
        x0 = streams[:, 0, :].view(T, D)
        h = rmsnorm(x0, w_n1)

        h_idx = stop_grad(h)
        q_i = linear(h_idx, w_iq).view(T, H_IDX, D_IDX)
        k_i = linear(h_idx, w_ik)
        w_i = linear(h_idx, w_iw)
        idx = sparse_index(q_i, k_i, w_i, top_k=TOP_K, cu_seqlens=cu_seqlens)

        q_nope = linear(h, w_q_nope).view(T, H, D_NOPE)
        q_rope = rope(linear(h, w_q_rope).view(T, H, D_ROPE), pos, theta=10000.0)
        q = concat(q_nope, q_rope, dim=-1)

        c_kv = linear(h, w_kv_c)
        k_nope = linear(c_kv, w_k_nope).view(T, H, D_NOPE)
        k_rope = rope(linear(c_kv, w_k_rope).view(T, H, D_ROPE), pos, theta=10000.0)
        k = concat(k_nope, k_rope, dim=-1)
        v = linear(c_kv, w_v_up).view(T, H, D_V)

        o, p_t = attn(q, k, v, causal=true, indices=idx, cu_seqlens=cu_seqlens, return_p_teacher=true)
        l_idx = sparse_index_kl(q_i, k_i, w_i, idx, p_t)
        streams = mhc(streams, linear(o.view(T, H * D_V), w_o), mhc_a_m, mhc_a_o, iters=4)

        // FFN MoE branch (Aux-Loss-Free sigmoid + complementary sequence-wise balance loss) -> mHC Sinkhorn update
        x1 = streams[:, 0, :].view(T, D)
        h2 = rmsnorm(x1, w_n2)
        logits = linear(h2, w_rtr, precision="bf16")
        ffn, m_idx = moe(h2, logits, w_eg, w_eu, w_ed, top_k=K_TOP, norm_topk=true, routing="sigmoid", bias=b_rtr, bias_gamma=BIAS_GAMMA, return_idx=true)
        l_lb, l_rz = moe_aux_loss(logits, m_idx, routing="sigmoid", aux_mode="seq", cu_seqlens=cu_seqlens)
        return mhc(streams, ffn, mhc_f_m, mhc_f_o, iters=4), l_idx + 0.0001 * l_lb


model DummyMLAmHCMoE<L=24, V=129280, D=4096, N_STR=4, H=32, D_NOPE=128, D_ROPE=64, D_V=128, D_C=512, H_IDX=4, D_IDX=64, TOP_K=2048, E=64, K_TOP=6, H_E=1536, N_ENG=65536, D_ENG=256, T=4096, MAX_DOCS=0, BIAS_GAMMA=0.0>:
    param w_tok:     [V, D]
    param w_expand:  [N_STR * D, D]
    param w_eng_tbl: [N_ENG, D_ENG]
    param w_eng_k:   [D, D_ENG]
    param w_eng_v:   [D, D_ENG]
    param w_out:     [D] init="ones"
    param w_lm:      [V, D]

    layers = [
        DummyMLAmHCLayer<D=D, N_STR=N_STR, H=H, D_NOPE=D_NOPE, D_ROPE=D_ROPE, D_V=D_V, D_C=D_C, H_IDX=H_IDX, D_IDX=D_IDX, TOP_K=TOP_K, E=E, K_TOP=K_TOP, H_E=H_E, BIAS_GAMMA=BIAS_GAMMA>()
        for _ in 0..L
    ]

    def forward(tokens: i32[T], targets: i32[T], pos: i32[T], cu_seqlens: i32[MAX_DOCS + 1 if MAX_DOCS > 0 else 0] = none) -> f32[]:
        x = embed(tokens, w_tok)
        x = engram(x, tokens, w_eng_tbl, w_eng_k, w_eng_v, n_hashes=4, pos=pos)
        streams = linear(x, w_expand).view(T, N_STR, D)
        aux_loss = 0.0
        @recompute
        for layer in layers:
            streams, l_aux = layer(streams, pos, cu_seqlens)
            aux_loss += l_aux
        x_final = rmsnorm(streams[:, 0, :].view(T, D), w_out)
        return ce(x_final, w_lm, targets, cu_seqlens=cu_seqlens) + aux_loss / L
"""

DUMMY_SANDWICH_SWA_PLE = """
block DummySandwichLayer<D=3840, V=262144, D_PLE=256, H=16, H_kv=8, Dh=256, F=15360, WIN=1024, SOFTCAP=50.0>:
    param w_pre_a:   [D] init="ones"
    param w_post_a:  [D] init="ones"
    param w_q:       [H * Dh, D]
    param w_k:       [H_kv * Dh, D]
    param w_v:       [H_kv * Dh, D]
    param w_qn:      [Dh] init="ones"
    param w_kn:      [Dh] init="ones"
    param w_o:       [D, H * Dh]

    param w_pre_f:   [D] init="ones"
    param w_post_f:  [D] init="ones"
    param w_gate:    [F, D]
    param w_up:      [F, D]
    param w_down:    [D, F]

    param w_ple:     [V, D_PLE]
    param w_ple_g:   [D_PLE, D]
    param w_ple_p:   [D, D_PLE]

    def forward(x: [T, D], tokens: i32[T], pos: i32[T], cu_seqlens = none) -> [T, D]:
        h = rmsnorm(x, w_pre_a)
        q = rmsnorm(linear(h, w_q).view(T, H, Dh), w_qn)
        k = rmsnorm(linear(h, w_k).view(T, H_kv, Dh), w_kn)
        v = linear(h, w_v).view(T, H_kv, Dh)
        q, k = rope(q, k, pos, theta=1000000.0)
        o = attn(q, k, v, causal=true, window=WIN, softcap=SOFTCAP, cu_seqlens=cu_seqlens).view(T, H * Dh)
        // Post-Attention Sandwich RMSNorm!
        x = x + rmsnorm(linear(o, w_o), w_post_a)

        h = rmsnorm(x, w_pre_f)
        ffn = linear(gelu(linear(h, w_gate)) * linear(h, w_up), w_down)
        // Post-FFN Sandwich RMSNorm!
        x = x + rmsnorm(ffn, w_post_f)

        // Per-Layer Embedding residual modulation
        return ple(x, tokens, w_ple, w_ple_g, w_ple_p)


model DummySandwichSWAPLE<L=32, V=262144, D=3840, D_PLE=256, H=16, H_kv=8, Dh=256, F=15360, SWA_WIN=1024, T=4096, MAX_DOCS=0>:
    param w_tok: [V, D]
    param w_out: [D] init="ones"

    // 5:1 alternating Sliding-Window (WIN=SWA_WIN) and Global Full Attention (WIN=0)
    layers = [
        DummySandwichLayer<D=D, V=V, D_PLE=D_PLE, H=H, H_kv=H_kv, Dh=Dh, F=F, WIN=0>()
        if (i % 6 == 5)
        else DummySandwichLayer<D=D, V=V, D_PLE=D_PLE, H=H, H_kv=H_kv, Dh=Dh, F=F, WIN=SWA_WIN>()
        for i in 0..L
    ]

    def forward(tokens: i32[T], targets: i32[T], pos: i32[T], cu_seqlens: i32[MAX_DOCS + 1 if MAX_DOCS > 0 else 0] = none) -> f32[]:
        x = embed(tokens, w_tok)
        @recompute
        for layer in layers:
            x = layer(x, tokens, pos, cu_seqlens)
        x = rmsnorm(x, w_out)
        // Tied w_tok head + final logit softcap=30.0
        return ce(x, w_tok, targets, softcap=30.0, cu_seqlens=cu_seqlens)
"""

DUMMY_KDA_ATTNRES_MOE = """
block KDAMoELayer<D=4096, H_k=16, H_v=32, Dh=128, K_conv=4, E=64, K_top=6, H_e=1536, BIAS_GAMMA=0.0>:
    param w_n1:    [D] init="ones"
    param w_qkv:   [H_k * Dh + H_k * Dh + H_v * Dh, D]
    param w_conv:  [H_k * Dh + H_k * Dh + H_v * Dh, K_conv]
    param w_g_kda: [H_v * Dh, D]
    param w_beta:  [H_v, D]
    param w_z:     [H_v * Dh, D]
    param w_onorm: [Dh] init="ones"
    param w_o:     [D, H_v * Dh]

    param w_n2:    [D] init="ones"
    param w_rtr:   [E, D]
    buffer b_rtr:  f32[E] init="zeros"
    param w_eg:    [E, H_e, D]
    param w_eu:    [E, H_e, D]
    param w_ed:    [E, D, H_e]
    param w_ar_q:  [D]

    def forward(x: [T, D], bank: [T, D], pos: i32[T], cu_seqlens = none) -> ([T, D], f32[]):
        h = rmsnorm(x, w_n1)
        qkv = silu(conv1d(linear(h, w_qkv), w_conv, cu_seqlens=cu_seqlens))
        q, k, v = split(qkv, [H_k * Dh, H_k * Dh, H_v * Dh])
        g = -exp(linear(h, w_g_kda).view(T, H_v, Dh))
        beta = sigmoid(linear(h, w_beta))
        o = kda(q.view(T, H_k, Dh), k.view(T, H_k, Dh), v.view(T, H_v, Dh), g, beta, l2norm=true, cu_seqlens=cu_seqlens)
        z = linear(h, w_z).view(T, H_v, Dh)
        o = (rmsnorm(o, w_onorm) * silu(z)).view(T, H_v * Dh)
        x = x + linear(o, w_o)
        x = attn_res(x, bank, w_ar_q)

        h = rmsnorm(x, w_n2)
        logits = linear(h, w_rtr, precision="bf16")
        ffn, m_idx = moe(h, logits, w_eg, w_eu, w_ed, top_k=K_top, norm_topk=true, routing="sigmoid", bias=b_rtr, bias_gamma=BIAS_GAMMA, return_idx=true)
        l_lb, l_rz = moe_aux_loss(logits, m_idx, routing="sigmoid", aux_mode="seq", cu_seqlens=cu_seqlens)
        return x + ffn, 0.0001 * l_lb


block MLAMoELayer<D=4096, H=32, D_NOPE=128, D_ROPE=64, D_V=128, D_C=512, E=64, K_top=6, H_e=1536, BIAS_GAMMA=0.0>:
    param w_n1:     [D] init="ones"
    param w_q_nope: [H * D_NOPE, D]
    param w_q_rope: [H * D_ROPE, D]
    param w_kv_c:   [D_C, D]
    param w_k_nope: [H * D_NOPE, D_C]
    param w_k_rope: [H * D_ROPE, D_C]
    param w_v_up:   [H * D_V, D_C]
    param w_o:      [D, H * D_V]

    param w_n2:     [D] init="ones"
    param w_rtr:    [E, D]
    buffer b_rtr:   f32[E] init="zeros"
    param w_eg:     [E, H_e, D]
    param w_eu:     [E, H_e, D]
    param w_ed:     [E, D, H_e]
    param w_ar_q:   [D]

    def forward(x: [T, D], bank: [T, D], pos: i32[T], cu_seqlens = none) -> ([T, D], f32[]):
        h = rmsnorm(x, w_n1)
        q_nope = linear(h, w_q_nope).view(T, H, D_NOPE)
        q_rope = rope(linear(h, w_q_rope).view(T, H, D_ROPE), pos, theta=10000.0)
        q = concat(q_nope, q_rope, dim=-1)

        c_kv = linear(h, w_kv_c)
        k_nope = linear(c_kv, w_k_nope).view(T, H, D_NOPE)
        k_rope = rope(linear(c_kv, w_k_rope).view(T, H, D_ROPE), pos, theta=10000.0)
        k = concat(k_nope, k_rope, dim=-1)
        v = linear(c_kv, w_v_up).view(T, H, D_V)

        o = attn(q, k, v, causal=true, cu_seqlens=cu_seqlens).view(T, H * D_V)
        x = x + linear(o, w_o)
        x = attn_res(x, bank, w_ar_q)

        h = rmsnorm(x, w_n2)
        logits = linear(h, w_rtr, precision="bf16")
        ffn, m_idx = moe(h, logits, w_eg, w_eu, w_ed, top_k=K_top, norm_topk=true, routing="sigmoid", bias=b_rtr, bias_gamma=BIAS_GAMMA, return_idx=true)
        l_lb, l_rz = moe_aux_loss(logits, m_idx, routing="sigmoid", aux_mode="seq", cu_seqlens=cu_seqlens)
        return x + ffn, 0.0001 * l_lb


model DummyKDAAttnResMoE<L=32, V=163840, D=4096, H=32, H_kv=16, H_v=32, Dh=128, D_NOPE=128, D_ROPE=64, D_V=128, D_C=512, E=64, K_top=6, H_e=1536, T=4096, MAX_DOCS=0, BIAS_GAMMA=0.0>:
    param w_tok: [V, D]
    param w_out: [D] init="ones"
    param w_lm:  [V, D]

    layers = [
        MLAMoELayer<D=D, H=H, D_NOPE=D_NOPE, D_ROPE=D_ROPE, D_V=D_V, D_C=D_C, E=E, K_top=K_top, H_e=H_e, BIAS_GAMMA=BIAS_GAMMA>()
        if (i % 4 == 3)
        else KDAMoELayer<D=D, H_k=H_kv, H_v=H_v, Dh=Dh, E=E, K_top=K_top, H_e=H_e, BIAS_GAMMA=BIAS_GAMMA>()
        for i in 0..L
    ]

    def forward(tokens: i32[T], targets: i32[T], pos: i32[T], cu_seqlens: i32[MAX_DOCS + 1 if MAX_DOCS > 0 else 0] = none) -> f32[]:
        x = embed(tokens, w_tok)
        bank = x
        aux_loss = 0.0
        @recompute
        for idx, layer in enumerate(layers):
            x, l_aux = layer(x, bank, pos, cu_seqlens)
            aux_loss += l_aux
            if idx % 4 == 3:
                bank = x
        x = rmsnorm(x, w_out)
        return ce(x, w_lm, targets, cu_seqlens=cu_seqlens) + aux_loss / L
"""

DUMMY_LOOPED_SHARED = """
block RecurrentLayer<D=2048, H=16, H_kv=8, Dh=128, F=5632>:
    param w_n1:   [D] init="ones"
    param w_q:    [H * Dh, D]
    param w_k:    [H_kv * Dh, D]
    param w_v:    [H_kv * Dh, D]
    param w_qn:   [Dh] init="ones"
    param w_kn:   [Dh] init="ones"
    param w_o:    [D, H * Dh]

    param w_n2:   [D] init="ones"
    param w_gate: [F, D]
    param w_up:   [F, D]
    param w_down: [D, F]

    def forward(x: [T, D], pos: i32[T]) -> [T, D]:
        h = rmsnorm(x, w_n1)
        q = rmsnorm(linear(h, w_q).view(T, H, Dh), w_qn)
        k = rmsnorm(linear(h, w_k).view(T, H_kv, Dh), w_kn)
        v = linear(h, w_v).view(T, H_kv, Dh)
        q, k = rope(q, k, pos, theta=500000.0)
        o = attn(q, k, v, causal=true).view(T, H * Dh)
        x = x + linear(o, w_o)

        h = rmsnorm(x, w_n2)
        return x + linear(silu(linear(h, w_gate)) * linear(h, w_up), w_down)


model DummyLoopedShared<P=2, C=4, K_CODA=2, R=4, V=65536, D=2048, H=16, H_kv=8, Dh=128, F=5632, T=4096>:
    param w_tok:   [V, D]
    param w_inj:   [D, D]
    param w_out:   [D] init="ones"

    prelude = [RecurrentLayer<D=D, H=H, H_kv=H_kv, Dh=Dh, F=F>() for _ in 0..P]
    core    = [RecurrentLayer<D=D, H=H, H_kv=H_kv, Dh=Dh, F=F>() for _ in 0..C]
    coda    = [RecurrentLayer<D=D, H=H, H_kv=H_kv, Dh=Dh, F=F>() for _ in 0..K_CODA]

    def forward(tokens: i32[T], targets: i32[T], pos: i32[T]) -> f32[]:
        x = embed(tokens, w_tok)
        for layer in prelude:
            x = layer(x, pos)

        // Recurrent depth loop: re-inject prelude state e into shared `core` for R iterations!
        e = x
        @recompute
        for step in 0..R:
            x = x + linear(e, w_inj)
            for layer in core:
                x = layer(x, pos)

        for layer in coda:
            x = layer(x, pos)

        x = rmsnorm(x, w_out)
        // Tied weights: w_tok used in both embed AND ce -> automatic GRAD_ACCUM!
        return ce(x, w_tok, targets)
"""

DUMMY_TOPOLOGIES: dict[str, str] = {
    "dummy_dense_gqa": DUMMY_DENSE_GQA,
    "dummy_hybrid_gdn_moe": DUMMY_HYBRID_GDN_MOE,
    "dummy_mla_mhc_moe": DUMMY_MLA_MHC_MOE,
    "dummy_sandwich_swa_ple": DUMMY_SANDWICH_SWA_PLE,
    "dummy_kda_attnres_moe": DUMMY_KDA_ATTNRES_MOE,
    "dummy_looped_shared": DUMMY_LOOPED_SHARED,
}
