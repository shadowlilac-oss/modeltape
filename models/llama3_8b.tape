// Llama-3 8B in modeltape (.tape) — clean GQA + RoPE + SwiGLU.
// No config schemas, no PyTorch: move any rmsnorm or swap any activation by editing 1 line.

block LlamaLayer<D=4096, H=32, H_kv=8, Dh=128, F=14336, THETA=500000.0>:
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


model Llama3<L=32, V=128256, D=4096, H=32, H_kv=8, Dh=128, F=14336, T=4096, MAX_DOCS=0>:
    param w_tok: [V, D]
    param w_out: [D] init="ones"
    param w_lm:  [V, D]
    layers = [LlamaLayer<D=D, H=H, H_kv=H_kv, Dh=Dh, F=F>() for _ in 0..L]

    def forward(tokens: i32[T], targets: i32[T], pos: i32[T], cu_seqlens: i32[MAX_DOCS + 1 if MAX_DOCS > 0 else 0] = none) -> f32[]:
        x = embed(tokens, w_tok)
        @recompute
        for layer in layers:
            x = layer(x, pos, cu_seqlens)
        x = rmsnorm(x, w_out)
        return ce(x, w_lm, targets, cu_seqlens=cu_seqlens)
