# modeltape

A minimal, zero-PyTorch `.tape` model DSL, auto-fusing compiler, and SM121A (`NVIDIA GB10`) CUDA-Graph runtime.

```python
from modeltape import Model
from modeltape.optim import QSOAP

model = Model("./models/qwen4.tape", T=32768)
model.load("./checkpoints/qwen4")        # direct shard-aware safetensors
opt = QSOAP(model.params(), lr=3e-4, master_dtype="fp4")

loss = model.fwd_bwd(tokens, targets, pos, cu)   # CUDA-graphed
opt.step()                                       # external optimizer
```

## Design Principles
- **Flat `.tape` code DSL (Python indentation + C++ templates/types):** No `Block` configs, no `nn.Module`, no PyTorch runtime in the loop. Moving an `rmsnorm`, adding sandwich norms, tying weights, or looping a shared core (`Ouro`/`Huginn`) is editing 1–3 lines in `.tape`.
- **Two-tier SM121A lowering:** Known fused patterns lower to hand-tuned SM121A `.cu` kernels (`csrc/`); any novel elementwise/row-reduce chain compiles on the fly to a single-pass 256-bit SM121A `.cubin` (fwd + bwd) with an automatic **0-spill `ptxas` gate**.
- **External optimizers:** `.tape` defines only the model; `modeltape.optim` (`QSOAP`, `QAdafactor`) stays completely decoupled.
- **Distributed-ready IR from day 1:** Multi-stream events (`COMPUTE`, `COMM`, `IO`), shard-aware `Param` metadata, and first-class collective ops (`all_reduce`, `reduce_scatter`, `all_gather`, `all_to_all`, `send`, `recv`) with exact autodiff duals for DDP/FSDP/EP/PP/DiLoCo.
