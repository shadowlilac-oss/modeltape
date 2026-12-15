// Qwen 4 Hybrid in modeltape (.tape):
// 3:1 GDN (CausalConv1d+SiLU + GVA + RMSNormGated) + QSA Sparse Attention (DSA Indexer KL + QK-Norm+RoPE + Sink)
// + Top-K MoE (global LBL + Router Z-Loss + optional Aux-Loss-Free bias) + Engram + Causal MTP (shift=1 + next-emb).
// Set BIAS_GAMMA=0.001 during pretraining if using dynamic bias, and MAX_DOCS>0 for packed cu_seqlens batches.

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
        ffn, l_lb, l_rz = moe(h, w_rtr, w_eg, w_eu, w_ed, top_k=K_top, norm_topk=true, routing="softmax", bias=b_rtr, bias_gamma=BIAS_GAMMA, aux_mode="global", cu_seqlens=cu_seqlens, return_aux=true)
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
        ffn, l_lb, l_rz = moe(h, w_rtr, w_eg, w_eu, w_ed, top_k=K_top, norm_topk=true, routing="softmax", bias=b_rtr, bias_gamma=BIAS_GAMMA, aux_mode="global", cu_seqlens=cu_seqlens, return_aux=true)
        return x + ffn, l_idx + 0.001 * l_lb + 0.001 * l_rz


model Qwen4<L=32, V=151936, D=4096, H=32, H_kv=8, H_v=32, Dh=128, H_idx=4, D_idx=64, TOP_K=2048, E=128, K_top=8, H_e=1536, N_ENG=65536, D_ENG=256, ENG_OFFLOAD="gpu", T=4096, MAX_DOCS=0, BIAS_GAMMA=0.0>:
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
