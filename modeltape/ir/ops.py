"""Flat primitive and fused op catalog for modeltape's SSA IR."""

from __future__ import annotations

from enum import Enum, auto


class OpKind(Enum):
    # --- Macro SM121A Forward Ops ---
    EMBED = auto()
    GEMM = auto()
    GEMM_HORIZ = auto()
    ATTN = auto()
    SPARSE_INDEX = auto()
    SPARSE_INDEX_KL = auto()
    GDN = auto()
    KDA = auto()
    SSD = auto()
    MOE = auto()
    MOE_AUX_LOSS = auto()
    CONV1D = auto()
    ENGRAM = auto()
    MHC = auto()
    ATTN_RES = auto()
    DCA_MIX = auto()
    PLE = auto()
    CE = auto()

    # --- Pre-Built Hand-Tuned SM121A Fused Ops (matched by fuse_macro.py) ---
    RES_RMSNORM = auto()        # add(x, res) + rmsnorm -> (normed, sum)
    QK_NORM_ROPE = auto()       # rmsnorm(q/k) + .2pi rope -> (q_out, k_out)
    CAUSAL_CONV1D_SILU = auto() # silu(conv1d(x, w, b))
    RMSNORM_GATED = auto()      # rmsnorm(o, w) * silu(z)
    FUSED_GATED_ACT = auto()    # silu(g)*u or gelu(g)*u (+ optional MXFP6 ckpt / direct quant out)
    PAIR_GLU = auto()           # pair-routed 4:8 gated FFN (0% pruning error for sparse NVFP4 w_down)
    HIRE_CE = auto()            # HiRE 4:8-SP chunked cross-entropy + optional MTP

    # --- Elementwise & Row-Reduce Primitives ---
    ADD = auto()
    SUB = auto()
    MUL = auto()
    DIV = auto()
    NEG = auto()
    SCALE = auto()
    POW = auto()
    EXP = auto()
    LOG = auto()
    SQRT = auto()
    RSQRT = auto()
    SILU = auto()
    GELU = auto()
    RELU = auto()
    SIGMOID = auto()
    TANH = auto()
    ABS = auto()
    SIN = auto()
    COS = auto()
    SOFTPLUS = auto()
    MINIMUM = auto()
    MAXIMUM = auto()
    LT = auto()
    LE = auto()
    GT = auto()
    GE = auto()
    EQ = auto()
    NE = auto()
    WHERE = auto()
    DROPOUT = auto()
    CLAMP = auto()
    CAST = auto()
    RMSNORM = auto()
    LAYERNORM = auto()
    ROPE = auto()
    SOFTMAX = auto()
    LOGSUMEXP = auto()
    REDUCE_SUM = auto()
    REDUCE_MEAN = auto()
    REDUCE_MAX = auto()
    REDUCE_MIN = auto()

    # --- Auto-Generated Fused Elementwise / Row-Reduce SM121A Subgraphs ---
    FUSED_ELEMWISE = auto()
    FUSED_ELEMWISE_BWD = auto()

    # --- Zero-Copy Views & Tensor Wiring ---
    VIEW = auto()
    STOP_GRAD = auto()
    SPLIT = auto()
    SLICE = auto()
    CONCAT = auto()
    TRANSPOSE = auto()
    CONSTANT = auto()

    # --- First-Class Distributed Collectives (day-1 seam) ---
    ALL_REDUCE = auto()
    REDUCE_SCATTER = auto()
    ALL_GATHER = auto()
    ALL_TO_ALL = auto()
    SEND = auto()
    RECV = auto()

    # --- Backward Ops ---
    GRAD_ACCUM = auto()
    BWD_EMBED = auto()
    BWD_GEMM = auto()
    BWD_GEMM_HORIZ = auto()
    BWD_ATTN = auto()
    BWD_SPARSE_INDEX = auto()
    BWD_SPARSE_INDEX_KL = auto()
    BWD_GDN = auto()
    BWD_KDA = auto()
    BWD_SSD = auto()
    BWD_MOE = auto()
    BWD_MOE_AUX_LOSS = auto()
    BWD_CONV1D = auto()
    BWD_ENGRAM = auto()
    BWD_MHC = auto()
    BWD_ATTN_RES = auto()
    BWD_DCA_MIX = auto()
    BWD_PLE = auto()
    BWD_CE = auto()
    BWD_RES_RMSNORM = auto()
    BWD_QK_NORM_ROPE = auto()
    BWD_CAUSAL_CONV1D_SILU = auto()
    BWD_RMSNORM_GATED = auto()
    BWD_FUSED_GATED_ACT = auto()
    BWD_PAIR_GLU = auto()
    BWD_HIRE_CE = auto()
    BWD_RMSNORM = auto()
    BWD_LAYERNORM = auto()
    BWD_ROPE = auto()
    BWD_SOFTMAX = auto()
    BWD_LOGSUMEXP = auto()
    BWD_ELEMENTWISE = auto()
    BWD_SPLIT = auto()
    BWD_SLICE = auto()
    BWD_CONCAT = auto()
    BWD_REDUCE_SUM = auto()
    BWD_REDUCE_MEAN = auto()
    BWD_REDUCE_MAX = auto()
    BWD_REDUCE_MIN = auto()


COMPARISON_OPS: frozenset[OpKind] = frozenset({
    OpKind.LT,
    OpKind.LE,
    OpKind.GT,
    OpKind.GE,
    OpKind.EQ,
    OpKind.NE,
})

ELEMWISE_POINTWISE_OPS: frozenset[OpKind] = frozenset({
    OpKind.ADD,
    OpKind.SUB,
    OpKind.MUL,
    OpKind.DIV,
    OpKind.NEG,
    OpKind.SCALE,
    OpKind.POW,
    OpKind.EXP,
    OpKind.LOG,
    OpKind.SQRT,
    OpKind.RSQRT,
    OpKind.SILU,
    OpKind.GELU,
    OpKind.RELU,
    OpKind.SIGMOID,
    OpKind.TANH,
    OpKind.ABS,
    OpKind.SIN,
    OpKind.COS,
    OpKind.SOFTPLUS,
    OpKind.MINIMUM,
    OpKind.MAXIMUM,
    OpKind.LT,
    OpKind.LE,
    OpKind.GT,
    OpKind.GE,
    OpKind.EQ,
    OpKind.NE,
    OpKind.WHERE,
    OpKind.DROPOUT,
    OpKind.CLAMP,
    OpKind.CAST,
})

ELEMWISE_FUSIBLE_OPS: frozenset[OpKind] = ELEMWISE_POINTWISE_OPS | frozenset({
    OpKind.RMSNORM,
    OpKind.LAYERNORM,
})

VIEW_OPS: frozenset[OpKind] = frozenset({
    OpKind.VIEW,
    OpKind.STOP_GRAD,
})

COLLECTIVE_OPS: frozenset[OpKind] = frozenset({
    OpKind.ALL_REDUCE,
    OpKind.REDUCE_SCATTER,
    OpKind.ALL_GATHER,
    OpKind.ALL_TO_ALL,
    OpKind.SEND,
    OpKind.RECV,
})

# Builtin .tape call name -> OpKind
BUILTIN_CALL_MAP: dict[str, OpKind] = {
    "embed": OpKind.EMBED,
    "gemm": OpKind.GEMM,
    "linear": OpKind.GEMM,
    "attn": OpKind.ATTN,
    "sparse_index": OpKind.SPARSE_INDEX,
    "sparse_index_kl": OpKind.SPARSE_INDEX_KL,
    "gdn": OpKind.GDN,
    "kda": OpKind.KDA,
    "ssd": OpKind.SSD,
    "moe": OpKind.MOE,
    "moe_aux_loss": OpKind.MOE_AUX_LOSS,
    "conv1d": OpKind.CONV1D,
    "engram": OpKind.ENGRAM,
    "mhc": OpKind.MHC,
    "attn_res": OpKind.ATTN_RES,
    "dca_mix": OpKind.DCA_MIX,
    "dca_mix3": OpKind.DCA_MIX,
    "ple": OpKind.PLE,
    "ce": OpKind.CE,
    "rmsnorm": OpKind.RMSNORM,
    "layernorm": OpKind.LAYERNORM,
    "rope": OpKind.ROPE,
    "softmax": OpKind.SOFTMAX,
    "logsumexp": OpKind.LOGSUMEXP,
    "lse": OpKind.LOGSUMEXP,
    "silu": OpKind.SILU,
    "gelu": OpKind.GELU,
    "gated_act": OpKind.FUSED_GATED_ACT,
    "pair_glu": OpKind.PAIR_GLU,
    "relu": OpKind.RELU,
    "sigmoid": OpKind.SIGMOID,
    "tanh": OpKind.TANH,
    "abs": OpKind.ABS,
    "sin": OpKind.SIN,
    "cos": OpKind.COS,
    "softplus": OpKind.SOFTPLUS,
    "minimum": OpKind.MINIMUM,
    "maximum": OpKind.MAXIMUM,
    "where": OpKind.WHERE,
    "dropout": OpKind.DROPOUT,
    "exp": OpKind.EXP,
    "log": OpKind.LOG,
    "sqrt": OpKind.SQRT,
    "rsqrt": OpKind.RSQRT,
    "clamp": OpKind.CLAMP,
    "cast": OpKind.CAST,
    "sum": OpKind.REDUCE_SUM,
    "mean": OpKind.REDUCE_MEAN,
    "max": OpKind.REDUCE_MAX,
    "min": OpKind.REDUCE_MIN,
    "split": OpKind.SPLIT,
    "concat": OpKind.CONCAT,
    "cat": OpKind.CONCAT,
    "transpose": OpKind.TRANSPOSE,
    "view": OpKind.VIEW,
    "reshape": OpKind.VIEW,
    "stop_grad": OpKind.STOP_GRAD,
    "detach": OpKind.STOP_GRAD,
    "all_reduce": OpKind.ALL_REDUCE,
    "reduce_scatter": OpKind.REDUCE_SCATTER,
    "all_gather": OpKind.ALL_GATHER,
    "all_to_all": OpKind.ALL_TO_ALL,
}
