"""Single source of truth for SM121A nvcc compilation, .cubin caching, 0-spill gate, and SASS audit."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

SM121A_MAX_SMEM_BYTES = 101376  # 99 KB opt-in shared memory on GB10 (SM121A)


class CompileError(RuntimeError):
    pass


class SpillError(CompileError):
    pass


@dataclass(frozen=True)
class KernelResourceInfo:
    name: str
    regs: int
    stack_bytes: int
    spill_stores: int
    spill_loads: int
    smem_bytes: int
    barriers: int = 0


@dataclass(frozen=True)
class CompiledCubin:
    name: str
    cubin_path: Path
    cubin_bytes: bytes
    kernels: tuple[KernelResourceInfo, ...]
    sass_counts: dict[str, int]


def csrc_root() -> Path:
    return Path(__file__).resolve().parents[2] / "csrc"


def cache_root() -> Path:
    base = os.environ.get("MODELTAPE_CACHE_DIR") or os.path.join(tempfile.gettempdir(), "modeltape_sm121_cache")
    p = Path(base)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _parse_ptxas_log(log: str) -> tuple[KernelResourceInfo, ...]:
    cur_fn: str | None = None
    cur_stack = cur_ss = cur_sl = 0
    cur_regs = cur_smem = cur_barriers = 0
    out: list[KernelResourceInfo] = []

    def flush() -> None:
        nonlocal cur_fn, cur_stack, cur_ss, cur_sl, cur_regs, cur_smem, cur_barriers
        if cur_fn is not None:
            out.append(
                KernelResourceInfo(cur_fn, cur_regs, cur_stack, cur_ss, cur_sl, cur_smem, cur_barriers)
            )
        cur_fn = None
        cur_stack = cur_ss = cur_sl = cur_regs = cur_smem = cur_barriers = 0

    for line in log.splitlines():
        m = re.search(r"Compiling entry function '([^']+)'", line)
        if m:
            flush()
            cur_fn = m.group(1)
            continue
        ms = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if ms:
            cur_stack, cur_ss, cur_sl = int(ms.group(1)), int(ms.group(2)), int(ms.group(3))
            continue
        mr = re.search(r"Used (\d+) registers", line)
        if mr:
            cur_regs = int(mr.group(1))
        mb = re.search(r"\bused\s+(\d+)\s+barriers?\b", line, re.I)
        if mb:
            cur_barriers = int(mb.group(1))
        msm = re.search(r"(\d+) bytes smem", line)
        if msm:
            cur_smem = int(msm.group(1))
    flush()
    return tuple(out)


def _collect_header_paths(include_dirs: Sequence[Path], source: str = "") -> list[Path]:
    """Collect deduplicated .cuh headers from csrc/common, include_dirs, and explicit #include targets."""
    root_resolved = csrc_root().resolve()
    seen: dict[Path, Path] = {}
    for inc in include_dirs:
        if not inc.is_dir():
            continue
        common = inc / "common"
        if common.is_dir():
            for p in common.rglob("*.cuh"):
                seen.setdefault(p.resolve(), p)
        if inc.resolve() == root_resolved:
            for p in inc.glob("*.cuh"):
                seen.setdefault(p.resolve(), p)
        else:
            for p in inc.rglob("*.cuh"):
                seen.setdefault(p.resolve(), p)
    # Also hash any cross-subsystem #include "..." headers resolved from csrc_root (transitively)
    pending = list(re.findall(r'^\s*#include\s+"([^"]+)"', source, re.M))
    visited_rel: set[str] = set()
    while pending:
        rel = pending.pop()
        if rel in visited_rel:
            continue
        visited_rel.add(rel)
        cand = root_resolved / rel
        if cand.is_file():
            rc = cand.resolve()
            if rc not in seen:
                seen[rc] = cand
                pending.extend(re.findall(r'^\s*#include\s+"([^"]+)"', cand.read_text(encoding="utf-8", errors="ignore"), re.M))
    return [seen[k] for k in sorted(seen.keys(), key=lambda x: x.as_posix())]


def _hash_with_headers(source: str, include_dirs: Sequence[Path]) -> str:
    h = hashlib.sha256()
    h.update(source.encode("utf-8"))
    # Hash BOTH csrc/common/*.cuh, include_dirs/*.cuh, and explicit cross-dir #include headers
    # so edits to shared or subsystem-local headers automatically invalidate .cubin caches.
    for p in _collect_header_paths(include_dirs, source):
        data = p.read_bytes()
        h.update(b"\0")
        h.update(p.name.encode("utf-8"))
        h.update(b"\0")
        h.update(str(len(data)).encode("ascii"))
        h.update(b"\0")
        h.update(data)
    return h.hexdigest()[:16]


def compile_cuda(
    source: str,
    name: str,
    *,
    arch: str = "sm_121a",
    extra_flags: tuple[str, ...] = (),
    strict_spills: bool = True,
    verify_sass: bool = False,
    expected_sass: tuple[str, ...] = (),
    include_dirs: tuple[Path, ...] = (),
) -> CompiledCubin:
    """Compile CUDA C++ -> SM121A .cubin with content-hash cache, 0-spill gate, and optional SASS check."""
    incs = [csrc_root(), *include_dirs]
    key = _hash_with_headers(source + arch + " ".join(extra_flags), incs)
    cdir = cache_root()
    cu_path = cdir / f"{name}_{key}.cu"
    cubin_path = cdir / f"{name}_{key}.cubin"
    meta_path = cdir / f"{name}_{key}.meta.json"

    if cubin_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        raw_kernels = meta.get("kernels", [])
        has_barriers = all("barriers" in k for k in raw_kernels)
        kernels = tuple(KernelResourceInfo(**k) for k in raw_kernels)
        sass_counts = dict(meta.get("sass_counts", {}))
        if has_barriers and (not verify_sass or sass_counts):
            _enforce_gates(kernels, sass_counts, strict_spills=strict_spills, expected_sass=expected_sass)
            return CompiledCubin(name, cubin_path, cubin_path.read_bytes(), kernels, sass_counts)

    cu_path.write_text(source, encoding="utf-8")
    cmd = [
        "nvcc",
        f"-arch={arch}",
        "-O3",
        "-std=c++17",
        "--cubin",
        "--ptxas-options=-v",
        "-lineinfo",
    ]
    for inc in incs:
        cmd.extend(["-I", str(inc)])
    cmd.extend(extra_flags)
    cmd.extend([str(cu_path), "-o", str(cubin_path)])

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise CompileError(f"nvcc failed for {name}:\n{proc.stderr}\n{proc.stdout}")

    kernels = _parse_ptxas_log(proc.stderr)
    sass_counts: dict[str, int] = {}
    if verify_sass or expected_sass:
        sass_txt = subprocess.check_output(["cuobjdump", "--dump-sass", str(cubin_path)], text=True)
        pats = expected_sass or (
            "HMMA.16816.F32", "QMMA.SF.16832", "OMMA.SF.16864",
            "LDG.E.EF.ENL2.LTC256B.256", "STG.E.EF.ENL2.256",
            "MUFU.EX2", "MUFU.TANH", "MUFU.RSQ", "F2FP.", "SHFL.BFLY",
        )
        for pat in pats:
            sass_counts[pat] = len(re.findall(re.escape(pat), sass_txt))

    _enforce_gates(kernels, sass_counts, strict_spills=strict_spills, expected_sass=expected_sass)

    meta = {
        "name": name,
        "arch": arch,
        "kernels": [k.__dict__ for k in kernels],
        "sass_counts": sass_counts,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return CompiledCubin(name, cubin_path, cubin_path.read_bytes(), kernels, sass_counts)


def compile_csrc_file(
    rel_path: str,
    *,
    arch: str = "sm_121a",
    strict_spills: bool = True,
    verify_sass: bool = False,
    expected_sass: tuple[str, ...] = (),
) -> CompiledCubin:
    """Compile a standalone csrc/<rel_path> .cu file through the 0-spill SM121A cache."""
    root = csrc_root()
    full = root / rel_path
    if not full.exists():
        raise FileNotFoundError(f"CUDA source not found: {full}")
    stem = rel_path.replace("/", "_").replace("\\", "_").removesuffix(".cu")
    rel_parts = Path(rel_path).parts
    sub_root = (root / rel_parts[0]) if len(rel_parts) > 1 else full.parent
    inc_dirs = (full.parent,) if sub_root.resolve() == full.parent.resolve() else (sub_root, full.parent)
    return compile_cuda(
        full.read_text(encoding="utf-8"),
        stem,
        arch=arch,
        strict_spills=strict_spills,
        verify_sass=verify_sass,
        expected_sass=expected_sass,
        include_dirs=inc_dirs,
    )


def _enforce_gates(
    kernels: tuple[KernelResourceInfo, ...],
    sass_counts: dict[str, int],
    *,
    strict_spills: bool,
    expected_sass: tuple[str, ...],
) -> None:
    if strict_spills:
        spilled = [k for k in kernels if k.spill_stores > 0 or k.spill_loads > 0]
        if spilled:
            details = "; ".join(
                f"{k.name}(regs={k.regs}, spill={k.spill_stores}B/{k.spill_loads}B)" for k in spilled
            )
            raise SpillError(f"SM121A 0-spill gate FAILED: {details}")

    over_smem = [k for k in kernels if k.smem_bytes > SM121A_MAX_SMEM_BYTES]
    if over_smem:
        details = "; ".join(f"{k.name}(smem={k.smem_bytes}B > {SM121A_MAX_SMEM_BYTES}B)" for k in over_smem)
        raise CompileError(f"SM121A 99KB SMEM gate FAILED: {details}")

    missing = [p for p in expected_sass if sass_counts.get(p, 0) == 0]
    if missing:
        raise CompileError(f"SM121A SASS gate FAILED — missing instructions: {missing}")
