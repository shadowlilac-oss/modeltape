// Qwen 4 Hybrid in modeltape (.tape):
// 3:1 GDN (CausalConv1d+SiLU + GVA + RMSNormGated) + QSA Sparse Attention (Indexer + QK-Norm+RoPE + Sink)
// + Top-K MoE + Engram conditional hash N-gram memory + MTP auxiliary head.

block GDNMoELayer<D=4096, H_k=16, H_v=32, Dh=128, K_conv=4, E=128, K_top=8, H_e=1536>:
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
    param w_eg:    [E, H_e, D]
    param w_eu:    [E, H_e, D]
    param w_ed:    [E, D, H_e]

    def forward(x: [T, D], pos: i32[T]) -> [T, D]:
        h = rmsnorm(x, w_n1)
        qkv = silu(conv1d(linear(h, w_qkv), w_conv))
        q, k, v = split(qkv, [H_k * Dh, H_k * Dh, H_v * Dh])
        g = -exp(linear(h, w_g))
        beta = sigmoid(linear(h, w_beta))
        o = gdn(q.view(T, H_k, Dh), k.view(T, H_k, Dh), v.view(T, H_v, Dh), g, beta, l2norm=true)
        z = linear(h, w_z).view(T, H_v, Dh)
        o = (rmsnorm(o, w_onorm) * silu(z)).view(T, H_v * Dh)
        x = x + linear(o, w_o)

        h = rmsnorm(x, w_n2)
        return x + moe(h, w_rtr, w_eg, w_eu, w_ed, top_k=K_top, norm_topk=true)


block QSAMoELayer<D=4096, H=32, H_kv=8, Dh=128, H_idx=4, D_idx=64, TOP_K=2048, E=128, K_top=8, H_e=1536>:
    param w_n1:   [D] init="ones"
    param w_q:    [H * Dh, D]
    param w_k:    [H_kv * Dh, D]
    param w_v:    [H_kv * Dh, D]
    param w_qn:   [Dh] init="ones"
    param w_kn:   [Dh] init="ones"
    param w_sink: [H] init="zeros"
    param w_iq:   [H_idx * D_idx, D]
    param w_ik:   [D_idx, D]
    param w_o:    [D, H * Dh]

    param w_n2:   [D] init="ones"
    param w_rtr:  [E, D]
    param w_eg:   [E, H_e, D]
    param w_eu:   [E, H_e, D]
    param w_ed:   [E, D, H_e]

    def forward(x: [T, D], pos: i32[T]) -> [T, D]:
        h = rmsnorm(x, w_n1)
        idx = sparse_index(linear(h, w_iq).view(T, H_idx, D_idx), linear(h, w_ik), top_k=TOP_K)
        q = rmsnorm(linear(h, w_q).view(T, H, Dh), w_qn)
        k = rmsnorm(linear(h, w_k).view(T, H_kv, Dh), w_kn)
        v = linear(h, w_v).view(T, H_kv, Dh)
        q, k = rope(q, k, pos, theta=1000000.0)
        o = attn(q, k, v, causal=true, sink=w_sink, indices=idx).view(T, H * Dh)
        x = x + linear(o, w_o)

        h = rmsnorm(x, w_n2)
        return x + moe(h, w_rtr, w_eg, w_eu, w_ed, top_k=K_top, norm_topk=true)


model Qwen4<L=32, V=151936, D=4096, H=32, H_kv=8, H_v=32, Dh=128, H_idx=4, D_idx=64, TOP_K=2048, E=128, K_top=8, H_e=1536, N_ENG=65536, D_ENG=256, ENG_OFFLOAD="gpu", T=4096>:
    param w_tok:      [V, D]
    param w_eng_tbl:  [N_ENG, D_ENG]
    param w_eng_k:    [D, D_ENG]
    param w_eng_v:    [D, D_ENG]
    param w_out:      [D] init="ones"
    param w_lm:       [V, D]
    param w_mtp_proj: [D, D]

    layers = [
        QSAMoELayer<D=D, H=H, H_kv=H_kv, Dh=Dh, H_idx=H_idx, D_idx=D_idx, TOP_K=TOP_K, E=E, K_top=K_top, H_e=H_e>()
        if (i % 4 == 3)
        else GDNMoELayer<D=D, H_k=H_kv, H_v=H_v, Dh=Dh, E=E, K_top=K_top, H_e=H_e>()
        for i in 0..L
    ]

    def forward(tokens: i32[T], targets: i32[T], pos: i32[T]) -> f32[]:
        x = embed(tokens, w_tok)
        x = engram(x, tokens, w_eng_tbl, w_eng_k, w_eng_v, n_hashes=4, offload=ENG_OFFLOAD)
        @recompute
        for layer in layers:
            x = layer(x, pos)
        h_main = rmsnorm(x, w_out)
        loss_main = ce(h_main, w_lm, targets)
        h_mtp = rmsnorm(linear(h_main, w_mtp_proj), w_out)
        loss_mtp = ce(h_mtp, w_lm, targets)
        return loss_main + 0.3 * loss_mtp
