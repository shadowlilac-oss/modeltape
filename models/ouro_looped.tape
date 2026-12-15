// Ouro / Huginn Looped Recurrent-Depth Transformer in modeltape (.tape):
// Prelude (2 layers) -> R recurrent loops over ONE shared-weight core block list (+ @recompute + input injection)
// -> Coda (2 layers) -> Tied embedding/LM head!
// Because `core` is instantiated once, all R loop iterations share identical Param Values and
// autodiff automatically emits exact GRAD_ACCUM across all R passes!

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


model OuroLooped<P=2, C=4, K_CODA=2, R=4, V=65536, D=2048, H=16, H_kv=8, Dh=128, F=5632, T=4096>:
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
