"""Configuration, constants, thresholds, and regex patterns for ModelTape architecture audit."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXCLUDED_DIRS = frozenset({".git", "__pycache__", ".modeltape_cache", "node_modules", ".pytest_cache"})

LINE_CAPS: dict[str, int] = {".cu": 750, ".cuh": 750, ".py": 650, ".js": 550, ".css": 550}
NON_WS_BYTE_CAPS: dict[str, int] = {
    ".cu": 38 * 1024,
    ".cuh": 38 * 1024,
    ".py": 28 * 1024,
    ".js": 24 * 1024,
    ".css": 20 * 1024,
}
COMMON_CUH_WARN_CAP = 450
SELF_AUDIT_CAP = 500
SHIM_LINE_CAP = 60

PY_FUNC_CAP = 260
PY_CLASS_CAP = 420
PY_FUNC_STMT_CAP = 160
PY_CLASS_STMT_CAP = 320

PY_MAX_SEMI_LINES = 3
PY_MAX_SINGLE_LINE_SUITES = 3
C_MAX_TWO_STMT_PCT = 4.0
C_MAX_COLLAPSED_BLOCKS = 3

LONG_LINE_CHARS = 140
LONG_LINE_MAX_PCT = 5.0
LONG_LINE_MIN_HITS = 3
LONG_LINE_HARD_CHARS = 220
DENSITY_MIN_LINES = 10
DENSITY_TINY_HARD_CAP = 120.0
DENSITY_CAPS: dict[str, float] = {".py": 72.0, ".cu": 82.0, ".cuh": 82.0, ".js": 75.0}

CU_MAX_KERNELS_FAIL = 18
CU_MAX_KERNELS_WARN = 16
CU_KERNEL_LINE_CAP = 450
CU_DEVICE_LINE_CAP = 450

DUP_DEVICE_MIN_LINES = 8
DUP_BODY_MIN_LINES = 12

MAX_FILES_PER_DIR = 10
FORBIDDEN_DUMPSTER_DIRS = frozenset({"utils", "util", "helpers", "helper", "misc", "stuff", "extras"})
DUMPSTER_STEM_RE = re.compile(
    r"(?:(?:_part\d+|_p\d+|_extra\d*|_misc\d*|_overflow\d*|_cont\d*|_split\d*)(?:$|_)"
    r"|^(?:utils|util|helpers|helper|misc|stuff|extras|common2)$)",
    re.I,
)

FORBIDDEN_LEGACY_FILES: tuple[str, ...] = (
    "csrc/attention/attn_flex.cu",
    "csrc/linear_attn/delta_rule.cu",
    "csrc/linear_attn/conv_norm.cu",
    "csrc/indexer/sparse_index.cu",
    "csrc/moe/moe_fused.cu",
    "csrc/gemm/gemm_hmma.cu",
    "csrc/memory/wrappers.cu",
    "csrc/optim/optimizers.cu",
    "csrc/elementwise/loss_ce.cu",
    "csrc/elementwise/norms_rope.cu",
    "csrc/core/weight_quant.cu",
    "csrc/core/train_utils.cu",
    "tests/bench_godfile_parity.py",
    "tests/test_anti_snowflake.py",
)
COMPAT_SHIM_FILES: tuple[str, ...] = (
    "modeltape/runtime/weight_loader.py",
    "modeltape/runtime/safetensors_io.py",
    "modeltape/profile/collector.py",
    "modeltape/codegen/elemwise_cuda.py",
)
REQUIRED_OPS_PACKAGES: tuple[str, ...] = (
    "attention",
    "core",
    "elementwise",
    "gemm",
    "linear_attn",
    "loss_ce",
    "memory",
    "moe",
)
ALLOWED_OPS_ROOT_FILES = frozenset({"__init__.py", "_ctx.py", "dispatch.py"})
FORBIDDEN_IMPORTS = frozenset({"torch", "tensorflow", "jax", "flax"})

_RAW_PTX_PATTERNS: tuple[tuple[str, str], ...] = (
    ("mma.sync.", r"\bmma\.sync\."),
    ("ldmatrix.sync.", r"\bldmatrix\.sync\."),
    ("cvt.rn.satfinite.e2m1", r"\bcvt\.rn\.satfinite\.e2m1"),
    ("cvt.rn.satfinite.e4m3", r"\bcvt\.rn\.satfinite\.e4m3"),
    ("cvt.rp.satfinite.ue8m0", r"\bcvt\.rp\.satfinite\.ue8m0"),
    ("ld.global.L1::evict_first", r"\bld\.global\.L1::evict_first"),
    ("st.global.L1::evict_first", r"\bst\.global\.L1::evict_first"),
    ("cp.async.ca", r"\bcp\.async\.ca"),
    ("cp.async.cg", r"\bcp\.async\.cg"),
    ("cp.reduce.async.bulk", r"\bcp\.reduce\.async\.bulk"),
    ("mbarrier.init", r"\bmbarrier\.init"),
    ("mbarrier.arrive", r"\bmbarrier\.arrive"),
    ("mbarrier.try_wait", r"\bmbarrier\.try_wait"),
    ("red.global.add", r"\bred\.global\.add"),
    ("cp.async.bulk", r"\bcp\.async\.bulk\b"),
    ("stmatrix.sync", r"\bstmatrix\.sync\b"),
    ("movmatrix.sync", r"\bmovmatrix\.sync\b"),
    ("griddepcontrol", r"\bgriddepcontrol\b"),
    ("clusterlaunchcontrol", r"\bclusterlaunchcontrol\b"),
    ("setmaxnreg", r"\bsetmaxnreg\b"),
    ("elect.sync", r"\belect\.sync\b"),
    ("redux.sync", r"\bredux\.sync\b"),
    ("bar.cta.red", r"\bbar\.cta\.red\b"),
    ("discard.global.L2", r"\bdiscard\.global\.L2\b"),
    ("applypriority.global", r"\bapplypriority\.global\b"),
    ("st.global.L1::no_allocate", r"\bst\.global\.L1::no_allocate\b"),
    ("ld.global.L1::no_allocate", r"\bld\.global\.L1::no_allocate\b"),
    ("barrier.cluster", r"\bbarrier\.cluster\b"),
    ("tensormap.replace", r"\btensormap\.replace\b"),
    ("mma.sp::ordered_metadata", r"\bmma\.sp::ordered_metadata\b"),
    ("red.relaxed.gpu.global", r"\bred\.relaxed\.gpu\.global\b"),
    ("cvt.rn.satfinite.scaled", r"\bcvt\.rn\.satfinite\.scaled\b"),
    (".s2f6x2", r"\.s2f6x2\b"),
)
FORBIDDEN_PTX_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (label, re.compile(pat)) for label, pat in _RAW_PTX_PATTERNS
)

LOCAL_REDUCE_DEF_RE = re.compile(
    r"(?:^|[\n;{}])\s*(?:template\s*<[^>]*>\s*)?"
    r"(?:(?:__device__|__forceinline__|__host__|static|inline)\s+)*"
    r"(?:float|double|int|uint32_t|unsigned|T|auto)\s+"
    r"(warp_reduce_sum|warp_reduce_max|block_reduce_sum_256)\s*\([^()]*\)\s*\{",
    re.S,
)
TC_OR_VECMEM_RE = re.compile(
    r"\b(?:mma_m16n8k16|qmma_sf_|omma_sf_|ldmatrix_|load_frag_|hmma_|wmma|"
    r"ld_global_256|st_global_256|ld_global_128|st_global_128|u32x8|u32x4|"
    r"cp_async|tma_reduce|red_global_add|mbarrier_|float4|uint4|int4)\b|"
    r"\b(?:mma\.sync\.|ldmatrix\.sync\.|cp\.async\.|evict_first)\b"
)
INCLUDE_COMMON_RE = re.compile(r'#\s*include\s*["<]common/')
LOCAL_INCLUDE_RE = re.compile(r'#\s*include\s*"([^"]+)"')
C_TOK_RE = re.compile(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')


@dataclass(frozen=True)
class Finding:
    gate: str
    severity: str
    path: str
    line: int
    detail: str
