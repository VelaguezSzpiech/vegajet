#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Fast gfx906 .hip -> .hsaco compiler + in-process strict ISA gate.

Piece B v2:
  * Compiles on /dev/shm using the real-header gfx906 device PCH (/dev/shm/vj_gfx906.pch),
    auto-building it via build_hip_pch.sh when missing/stale. Falls back cleanly to standard
    `hipcc --genco` (no PCH) when a kernel defines conflicting macros before <hip/hip_runtime.h>.
  * Imports repo/tools/vj_strict_gate.py IN-PROCESS (no Python subprocess startup) and runs the
    hard fail-closed strict gate plus the diagnostic ISA audit, returning a structured dict:
      ok, vgpr, sgpr, lds, text, x4_per_wait, hazards, compile_ms, gate_ms, total_ms, ...
  * Supports parallel batch compilation via ThreadPoolExecutor (--batch SPEC.json or
    --batch-src SRC --out-dir DIR --grid GRID.json) for 16-64 autotune variants.

Importable API:
    compile_and_gate(src, out, **opts) -> dict
    compile_batch(jobs, max_workers=None, **opts) -> list[dict]

CLI:
    fast_compile_gate.py SRC OUT [--json] [--max-vgpr 40] [-D K=V ...]
    fast_compile_gate.py --batch spec.json [--json] [--workers N]
    fast_compile_gate.py --batch-src src.hip --out-dir /dev/shm/out --grid grid.json
    fast_compile_gate.py --self-test
"""
from __future__ import annotations

import argparse
import concurrent.futures
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Sequence

REPO = Path(os.environ.get("VJ_REPO", "/srv/dev-bulk/vj-ds41-swarm/repo"))
FAST_LAB = Path(os.environ.get("VJ_FAST_LAB", str(Path(__file__).resolve().parent)))
TOOLS = REPO / "tools"

HIPCC = "/srv/dev/opt/therock-7.12/bin/hipcc"
BUNDLER_CANDIDATES = (
    "/srv/dev/opt/therock-7.12/lib/llvm/bin/clang-offload-bundler",
    "/srv/dev/opt/therock-7.12/llvm/bin/clang-offload-bundler",
    "/opt/rocm/llvm/bin/clang-offload-bundler",
)
BUNDLER = next((p for p in BUNDLER_CANDIDATES if os.path.exists(p)), BUNDLER_CANDIDATES[0])

PCH_PATH = "/dev/shm/vj_gfx906.pch"
PCH_HEADER = FAST_LAB / "vj_pch_header.hpp"
PCH_BUILD_SCRIPT = FAST_LAB / "build_hip_pch.sh"
RAMDISK = "/dev/shm"

# Import the repo strict gate IN-PROCESS. This is the whole point of Piece B: zero per-compile
# Python startup overhead for the gate.
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
import vj_strict_gate as vg  # noqa: E402


_pch_lock = threading.Lock()


# ------------------------------------------------------------------------------------------------
# PCH management (auto-build when missing or stale)
# ------------------------------------------------------------------------------------------------
def pch_is_fresh(pch: str = PCH_PATH) -> bool:
    try:
        pst = os.stat(pch)
        if os.path.getsize(pch) <= 0:
            return False
        if PCH_HEADER.exists() and os.stat(PCH_HEADER).st_mtime > pst.st_mtime:
            return False
        return True
    except OSError:
        return False


def ensure_pch(pch: str = PCH_PATH, auto_build: bool = True, quiet: bool = True) -> float:
    """Build the gfx906 PCH if missing/stale. Returns build time in ms (0 if already fresh)."""
    if pch_is_fresh(pch):
        return 0.0
    if not auto_build:
        return 0.0
    with _pch_lock:
        if pch_is_fresh(pch):
            return 0.0
        if not PCH_BUILD_SCRIPT.exists():
            return 0.0
        t0 = time.perf_counter()
        cmd = ["bash", str(PCH_BUILD_SCRIPT), "--out", pch]
        if quiet:
            cmd.append("--quiet")
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if p.returncode != 0:
            # A failed PCH build must not break compilation; callers fall back to standard hipcc.
            return (time.perf_counter() - t0) * 1000.0
        return (time.perf_counter() - t0) * 1000.0


# ------------------------------------------------------------------------------------------------
# Compile source with optional PCH + clean fallback
# ------------------------------------------------------------------------------------------------
_PCH_HEADER_INCLUDE_RE = re.compile(
    r'^\s*#\s*include\s*[<"]\s*(?:hip/hip_runtime\.h|hip/hip_fp16\.h)\s*[>"]')
_PCH_STDLIB_INCLUDE_RE = re.compile(
    r'^\s*#\s*include\s*[<"]\s*(?:cstdint|stdint\.h)\s*[>"]')
_ANY_INCLUDE_RE = re.compile(r'^\s*#\s*include\b')
_LOCAL_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"')
_PP_DEFINE_RE = re.compile(r'^\s*#\s*(?:define|undef)\b')
_BLOCK_COMMENT_RE = re.compile(r'/\*.*?\*/', re.S)
_LINE_COMMENT_RE = re.compile(r'//[^\n]*')


def _strip_comments(text: str) -> str:
    text = _BLOCK_COMMENT_RE.sub(" ", text)
    return _LINE_COMMENT_RE.sub("", text)


def source_needs_standard_compile(src: os.PathLike | str, defines: Optional[Dict[str, str]] = None) -> str:
    """Return a non-empty reason if the source/defines conflict with the precompiled PCH.

    The PCH hard-includes <hip/hip_runtime.h>, <hip/hip_fp16.h>, <cstdint>, <stdint.h> while the
    real ROCm headers are in their pristine macro state. If the kernel defines/undefines macros
    before including those headers (or includes a local header first, which may define macros),
    PCH reuse could observe a different macro environment than a fresh compile. Fall back to the
    standard hipcc --genco path in that case.
    """
    try:
        text = Path(src).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return "source unreadable"
    text = _strip_comments(text)
    for raw in text.splitlines():
        if _PCH_STDLIB_INCLUDE_RE.match(raw):
            continue
        if _PCH_HEADER_INCLUDE_RE.match(raw):
            break
        if _PP_DEFINE_RE.match(raw):
            return "pre-include macro define/undef before <hip/hip_runtime.h>"
        if _LOCAL_INCLUDE_RE.match(raw):
            return "local header included before <hip/hip_runtime.h>"
        if _ANY_INCLUDE_RE.match(raw):
            # Some other system header before hip: it cannot have changed HIP macros, keep scanning.
            continue
    for key in (defines or {}):
        k = str(key)
        if k.startswith("_") or k.startswith(("HIP", "CUDA", "AMD")) or k == "NDEBUG":
            return f"compile-time macro -D{k} can alter HIP runtime headers"
    return ""


def _normalize_defines(defines: Any) -> Dict[str, Optional[str]]:
    if not defines:
        return {}
    out: Dict[str, Optional[str]] = {}
    if isinstance(defines, dict):
        for k, v in defines.items():
            if isinstance(v, bool):
                out[str(k)] = "1" if v else "0"
            elif v is None:
                out[str(k)] = None
            else:
                out[str(k)] = str(v)
    else:
        for item in defines:
            s = str(item)
            if "=" in s:
                k, v = s.split("=", 1)
                out[k] = v
            else:
                out[s] = None
    return out


def _hipcc_base_cmd(use_pch: bool, pch: str, defines: Dict[str, Optional[str]],
                    extra_flags: Sequence[str], out_bundle: str, src: str) -> List[str]:
    cmd = [
        HIPCC, "--genco", "--offload-arch=gfx906", "-O3", "-fuse-cuid=none",
        "-I", str(REPO), "-I", str(REPO / "ops/kernels"), "-I", str(REPO / "include"),
    ]
    if use_pch:
        cmd += ["-include-pch", pch]
    for k, v in defines.items():
        cmd.append(f"-D{k}" if v is None else f"-D{k}={v}")
    cmd += list(extra_flags)
    cmd += ["-o", out_bundle, src]
    return cmd


def _stage_output(staged: str, out: str) -> None:
    out_abs = os.path.abspath(out)
    parent = os.path.dirname(out_abs)
    if parent:
        os.makedirs(parent, exist_ok=True)
    if out_abs.startswith(RAMDISK + "/"):
        if os.path.exists(out_abs):
            os.unlink(out_abs)
        os.replace(staged, out_abs)
    else:
        shutil.copy2(staged, out_abs)


def _compile_hsaco(
    src: str,
    out: str,
    defines: Optional[Dict[str, Optional[str]]] = None,
    extra_flags: Optional[Sequence[str]] = None,
    use_pch: bool = True,
    pch: str = PCH_PATH,
    auto_build_pch: bool = True,
    timeout: float = 120.0,
) -> Dict[str, Any]:
    """Compile src -> out.hsaco on /dev/shm. Returns timing/status/fallback metadata."""
    defines = _normalize_defines(defines)
    extra_flags = list(extra_flags or [])
    src_abs = os.path.abspath(str(src))
    out_abs = os.path.abspath(str(out))
    pch_build_ms = 0.0
    fallback_reason = source_needs_standard_compile(src_abs, defines)

    if use_pch and not fallback_reason:
        pch_build_ms = ensure_pch(pch, auto_build=auto_build_pch, quiet=True)
        if not pch_is_fresh(pch):
            fallback_reason = "PCH unavailable"
    pch_used = bool(use_pch and not fallback_reason)

    tmpdir = tempfile.mkdtemp(prefix="vjfcg_", dir=RAMDISK)
    bundle = os.path.join(tmpdir, "bundle.o")
    staged = os.path.join(tmpdir, "staged.hsaco")
    t0 = time.perf_counter()
    err_text = ""
    try:
        attempts: List[bool] = [pch_used, False] if pch_used else [False]
        ok = False
        for attempt_idx, try_pch in enumerate(attempts):
            for f in (bundle, staged):
                try:
                    os.unlink(f)
                except OSError:
                    pass
            cmd = _hipcc_base_cmd(try_pch, pch, defines, extra_flags, bundle, src_abs)
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                err_text = f"hipcc timeout after {timeout}s"
                continue
            if p.returncode != 0:
                err_text = (p.stdout + "\n" + p.stderr).strip()
                if try_pch and attempt_idx + 1 < len(attempts):
                    fallback_reason = "PCH compile failed; retried standard hipcc --genco"
                    pch_used = False
                continue
            # Unbundle the device hsaco (hipcc --genco emits a host+device offload bundle).
            unb = subprocess.run(
                [BUNDLER, "--type=o", "--targets=hipv4-amdgcn-amd-amdhsa--gfx906",
                 f"--input={bundle}", f"--output={staged}", "--unbundle"],
                capture_output=True, text=True, timeout=60)
            if unb.returncode != 0 or not os.path.exists(staged) or os.path.getsize(staged) == 0:
                err_text = (f"clang-offload-bundler failed rc={unb.returncode}: "
                            f"{(unb.stdout + unb.stderr).strip()}")
                continue
            with open(staged, "rb") as fh:
                magic = fh.read(4)
            if magic != b"\x7fELF":
                err_text = "unbundled output is not an ELF hsaco"
                continue
            _stage_output(staged, out_abs)
            pch_used = try_pch
            ok = True
            break
        compile_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "ok": ok,
            "compile_ms": compile_ms,
            "pch_build_ms": pch_build_ms,
            "pch_used": pch_used,
            "fallback": fallback_reason or None,
            "error": "" if ok else (err_text or "compile failed"),
            "hsaco": out_abs if ok else None,
        }
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ------------------------------------------------------------------------------------------------
# In-process strict gate + diagnostic audit (imports vj_strict_gate; no CLI subprocess)
# ------------------------------------------------------------------------------------------------
def _gate_args(opts: Dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(
        max_vgpr=int(opts.get("max_vgpr", 40)),
        target_vgpr=int(opts.get("target_vgpr", 40)),
        max_lds=opts.get("max_lds"),
        allow_flat=bool(opts.get("allow_flat", False)),
        allow_mul_u32=bool(opts.get("allow_mul_u32", False)),
        no_atomics=bool(opts.get("no_atomics", False)),
        no_barriers_or_atomics=bool(opts.get("no_barriers_or_atomics", False)),
    )


def run_in_process_gate(
    hsaco: str,
    src_paths: Optional[Sequence[str]] = None,
    kernarg_maps: Optional[Sequence[str]] = None,
    abi_headers: Optional[Sequence[str]] = None,
    opts: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run vj_strict_gate's hard fail-closed gate AND diagnostic audit in this Python process."""
    t0 = time.perf_counter()
    opts = opts or {}
    errors: List[str] = []
    banned: List[str] = []
    if src_paths:
        banned = vg.scan_source_for_banned_asm(list(src_paths))
        for hit in banned:
            errors.append(f"BANNED_ASM {hit}")

    kernels: List[dict] = []
    dis_stats: Dict[str, dict] = {}
    audit_report: Dict[str, dict] = {}
    objdump_err = ""
    try:
        kernels = vg.parse_amdhsa_notes(hsaco)
        raw = subprocess.check_output(
            [vg.LLVM_OBJDUMP, "-d", "--mcpu=gfx906", hsaco],
            text=True, stderr=subprocess.STDOUT)
        dis_stats = vg.parse_disasm_text(raw)
        # Match vj_strict_gate.scan_disasm's burst-kernel x4_per_wait augmentation.
        burst = [n for n in dis_stats if n.startswith(
            ("vj_verify_dense_v3_", "vj_verify_dense_v4_", "vj_verify_down_gemv_v4_"))]
        if burst:
            for name, aud in vg.audit_disasm_text(raw, burst).items():
                dis_stats[name]["x4_per_wait"] = aud["x4_per_wait"]
        insns = vg.parse_disasm_instructions(raw)
        names = [k["name"] for k in kernels] if kernels else list(insns.keys())
        for name in names:
            audit_report[name] = vg.audit_instructions(insns.get(name, []), name)
    except (OSError, subprocess.CalledProcessError) as exc:
        objdump_err = str(exc)
        errors.append(f"disasm/readelf failed: {exc}")

    # Optional gate binaries if this checkout has them built (matches CLI gates).
    gate_bin = TOOLS / "build"
    isa_scan = gate_bin / "vj_isa_scan"
    if isa_scan.exists() and os.access(isa_scan, os.X_OK):
        r = subprocess.run([str(isa_scan), hsaco], capture_output=True, text=True)
        if r.returncode != 0:
            errors.append(f"vj_isa_scan failed: {(r.stdout + r.stderr).strip()}")
    hsaco_gate = gate_bin / "vj_hsaco_gate"
    if hsaco_gate.exists() and os.access(hsaco_gate, os.X_OK):
        r = subprocess.run([str(hsaco_gate), hsaco], capture_output=True, text=True)
        if r.returncode != 0:
            errors.append(f"vj_hsaco_gate failed: {(r.stdout + r.stderr).strip()}")

    kernarg_map: Dict[str, int] = {}
    map_provided = bool(kernarg_maps or abi_headers)
    if map_provided:
        try:
            kernarg_map = vg.load_kernarg_maps(list(kernarg_maps or []), list(abi_headers or []))
        except (OSError, ValueError) as exc:
            errors.append(f"kernarg map/header: {exc}")
            kernarg_map = {}
        if not kernarg_map:
            errors.append("--kernarg-map/--abi-header supplied but produced no kernel mappings")

    gargs = _gate_args(opts)
    matched_map = False
    kernel_results: List[Dict[str, Any]] = []
    for k in kernels:
        name = k["name"]
        d = dis_stats.get(name, {
            "flat": 0, "mul_u32": 0, "s_bfe_i64": 0, "barriers": 0, "atomics": 0,
            "global_atomics": 0, "endpgm": 0, "ins": 0, "bad_decode": 0, "deny": [],
        })
        host_kb = None
        if map_provided:
            if name in kernarg_map:
                host_kb = kernarg_map[name]
                matched_map = True
            elif "*" in kernarg_map:
                host_kb = kernarg_map["*"]
                matched_map = True
        kerrs = vg.evaluate_kernel_errors(k, d, gargs, host_kb)
        if kerrs:
            errors.append(f"{name}: " + ",".join(kerrs))
        aud = audit_report.get(name, {})
        hz = (len(aud.get("load_use_hazard_details", []))
              + len(aud.get("terminal_hazards", []))
              + len(aud.get("barrier_hazards", [])))
        kernel_results.append({
            "name": name,
            "vgpr": int(k.get("vgpr", 0)),
            "sgpr": int(k.get("sgpr", 0)),
            "lds": int(k.get("lds", 0)),
            "scratch": int(k.get("scratch", 0)),
            "text": int(k.get("text", 0)),
            "kernarg_segment_size": k.get("kernarg_segment_size"),
            "wavefront": k.get("wavefront"),
            "x4_per_wait": round(float(aud.get("x4_per_wait", d.get("x4_per_wait", 0.0))), 3),
            "hazards": hz,
            "audit_status": aud.get("status", "NO_AUDIT"),
            "audit_flags": list(aud.get("flags", [])),
            "load_use_hazards": len(aud.get("load_use_hazard_details", [])),
            "terminal_hazards": len(aud.get("terminal_hazards", [])),
            "barrier_hazards": len(aud.get("barrier_hazards", [])),
            "load_use_min": aud.get("load_use_min", 0),
            "load_use_avg": round(float(aud.get("load_use_avg", 0.0)), 2),
            "ins": aud.get("insns", d.get("ins", 0)),
            "vmem_loads": aud.get("vmem_loads", 0),
            "vmem_x4": aud.get("vmem_x4", 0),
            "vmcnt0_waits": aud.get("vmcnt0_waits", 0),
            "mul_u32": int(d.get("mul_u32", 0)),
            "errors": kerrs,
            "status": "PASS" if not kerrs else "FAIL(" + ",".join(kerrs) + ")",
        })
    if map_provided and not matched_map and kernels:
        errors.append("kernarg map/header matched no kernel")
    if not kernels and not objdump_err:
        errors.append("no AMDHSA kernels found in hsaco")

    gate_ms = (time.perf_counter() - t0) * 1000.0
    if kernel_results:
        vgpr = max(r["vgpr"] for r in kernel_results)
        sgpr = max(r["sgpr"] for r in kernel_results)
        lds = max(r["lds"] for r in kernel_results)
        text = max(r["text"] for r in kernel_results)
        x4s = [r["x4_per_wait"] for r in kernel_results if r["x4_per_wait"] > 0]
        x4_per_wait = min(x4s) if x4s else 0.0
        hazards = sum(r["hazards"] for r in kernel_results)
        audit_flags = sorted({f for r in kernel_results for f in r["audit_flags"]})
        primary = kernel_results[0]["name"]
    else:
        vgpr = sgpr = lds = text = hazards = 0
        x4_per_wait = 0.0
        audit_flags = []
        primary = ""

    ok = not errors
    return {
        "ok": ok,
        "status": "PASS" if ok else "FAIL",
        "kernel": primary,
        "vgpr": vgpr,
        "sgpr": sgpr,
        "lds": lds,
        "text": text,
        "x4_per_wait": x4_per_wait,
        "hazards": hazards,
        "errors": errors,
        "banned_asm": banned,
        "audit_flags": audit_flags,
        "audit_status": kernel_results[0]["audit_status"] if kernel_results else "NO_AUDIT",
        "kernels": kernel_results,
        "gate_ms": gate_ms,
    }


# ------------------------------------------------------------------------------------------------
# Public compile + gate API
# ------------------------------------------------------------------------------------------------
def compile_and_gate(
    src: os.PathLike | str,
    out: os.PathLike | str,
    defines: Optional[Any] = None,
    extra_flags: Optional[Sequence[str]] = None,
    max_vgpr: int = 40,
    target_vgpr: int = 40,
    max_lds: Optional[int] = None,
    allow_flat: bool = False,
    allow_mul_u32: bool = False,
    no_atomics: bool = False,
    no_barriers_or_atomics: bool = False,
    kernarg_map: Optional[Sequence[str]] = None,
    abi_header: Optional[Sequence[str]] = None,
    src_scan: Optional[Sequence[str]] = None,
    use_pch: bool = True,
    pch: str = PCH_PATH,
    auto_build_pch: bool = True,
    timeout: float = 120.0,
) -> Dict[str, Any]:
    """Compile src -> out.hsaco and run the strict gate + audit in-process. Never raises on
    expected compile/gate failures; returns a structured dict with ok=False on any failure."""
    compile_info = _compile_hsaco(
        src=str(src), out=str(out), defines=defines, extra_flags=extra_flags,
        use_pch=use_pch, pch=pch, auto_build_pch=auto_build_pch, timeout=timeout)
    if not compile_info["ok"]:
        res = {
            "ok": False,
            "status": "COMPILE_FAIL",
            "kernel": "",
            "vgpr": 0, "sgpr": 0, "lds": 0, "text": 0,
            "x4_per_wait": 0.0, "hazards": 0,
            "errors": [compile_info["error"]],
            "banned_asm": [],
            "audit_flags": [],
            "audit_status": "NO_AUDIT",
            "kernels": [],
            "compile_ms": round(compile_info["compile_ms"], 2),
            "gate_ms": 0.0,
            "total_ms": round(compile_info["pch_build_ms"] + compile_info["compile_ms"], 2),
            "pch_build_ms": round(compile_info["pch_build_ms"], 2),
            "pch_used": compile_info["pch_used"],
            "fallback": compile_info["fallback"],
            "hsaco": None,
            "src": os.path.abspath(str(src)),
            "out": os.path.abspath(str(out)),
        }
        return res

    scan_paths = [str(src)]
    if src_scan:
        scan_paths.extend(str(p) for p in src_scan)
    opts = {
        "max_vgpr": max_vgpr, "target_vgpr": target_vgpr, "max_lds": max_lds,
        "allow_flat": allow_flat, "allow_mul_u32": allow_mul_u32,
        "no_atomics": no_atomics, "no_barriers_or_atomics": no_barriers_or_atomics,
    }
    gate = run_in_process_gate(
        compile_info["hsaco"], src_paths=scan_paths,
        kernarg_maps=kernarg_map, abi_headers=abi_header, opts=opts)
    result = {
        "ok": gate["ok"],
        "status": gate["status"],
        "kernel": gate["kernel"],
        "vgpr": gate["vgpr"],
        "sgpr": gate["sgpr"],
        "lds": gate["lds"],
        "text": gate["text"],
        "x4_per_wait": gate["x4_per_wait"],
        "hazards": gate["hazards"],
        "errors": gate["errors"],
        "banned_asm": gate["banned_asm"],
        "audit_flags": gate["audit_flags"],
        "audit_status": gate["audit_status"],
        "kernels": gate["kernels"],
        "compile_ms": round(compile_info["compile_ms"], 2),
        "gate_ms": round(gate["gate_ms"], 2),
        "total_ms": round(compile_info["pch_build_ms"] + compile_info["compile_ms"] + gate["gate_ms"], 2),
        "pch_build_ms": round(compile_info["pch_build_ms"], 2),
        "pch_used": compile_info["pch_used"],
        "fallback": compile_info["fallback"],
        "hsaco": compile_info["hsaco"],
        "src": os.path.abspath(str(src)),
        "out": os.path.abspath(str(out)),
    }
    return result


def compile_batch(
    jobs: Sequence[Dict[str, Any]],
    max_workers: Optional[int] = None,
    defaults: Optional[Dict[str, Any]] = None,
    **common_opts: Any,
) -> List[Dict[str, Any]]:
    """Compile+gate many variants in parallel with ThreadPoolExecutor.

    Each job dict may contain: src, out, defines/macros, extra_flags, max_vgpr, target_vgpr,
    max_lds, allow_flat, allow_mul_u32, no_atomics, no_barriers_or_atomics, kernarg_map,
    abi_header, src_scan, use_pch, pch, auto_build_pch, timeout.
    """
    if not jobs:
        return []
    defaults = dict(defaults or {})
    # Ensure the PCH once before fan-out so worker threads don't race to build it.
    use_pch_any = any(j.get("use_pch", common_opts.get("use_pch", defaults.get("use_pch", True)))
                      for j in jobs)
    if use_pch_any:
        pch = common_opts.get("pch", defaults.get("pch", PCH_PATH))
        auto = common_opts.get("auto_build_pch", defaults.get("auto_build_pch", True))
        ensure_pch(pch, auto_build=auto, quiet=True)

    def run_one(idx_job):
        idx, job = idx_job
        kw: Dict[str, Any] = {}
        kw.update(defaults)
        kw.update(common_opts)
        kw.update(job)
        defines = kw.get("defines", kw.get("macros", {}))
        src = kw.pop("src")
        out = kw.pop("out")
        if not out:
            raise ValueError(f"batch job {idx} missing 'out'")
        kw.pop("defines", None)
        kw.pop("macros", None)
        kw.pop("id", None)
        kw.pop("name", None)
        res = compile_and_gate(src, out, defines=defines, **kw)
        res["id"] = job.get("id", job.get("name", f"v{idx:03d}"))
        res["defines"] = _normalize_defines(defines)
        return res

    workers = max_workers or common_opts.get("max_workers") or min(len(jobs), os.cpu_count() or 4)
    results: List[Optional[Dict[str, Any]]] = [None] * len(jobs)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_one, (i, j)): i for i, j in enumerate(jobs)}
        for fut in concurrent.futures.as_completed(futs):
            i = futs[fut]
            try:
                results[i] = fut.result()
            except Exception as exc:  # fail-closed per job
                job = jobs[i]
                results[i] = {
                    "id": job.get("id", job.get("name", f"v{i:03d}")),
                    "defines": _normalize_defines(job.get("defines", job.get("macros", {}))),
                    "ok": False, "status": "EXCEPTION",
                    "kernel": "", "vgpr": 0, "sgpr": 0, "lds": 0, "text": 0,
                    "x4_per_wait": 0.0, "hazards": 0,
                    "errors": [f"{type(exc).__name__}: {exc}"],
                    "banned_asm": [], "audit_flags": [], "audit_status": "NO_AUDIT",
                    "kernels": [], "compile_ms": 0.0, "gate_ms": 0.0, "total_ms": 0.0,
                    "pch_build_ms": 0.0, "pch_used": False, "fallback": None,
                    "hsaco": None, "src": str(job.get("src", "")), "out": str(job.get("out", "")),
                }
    return [r for r in results if r is not None]


# ------------------------------------------------------------------------------------------------
# Self-test (fully offline, zero GPU access)
# ------------------------------------------------------------------------------------------------
def _load_batch_spec(spec_path: str) -> Dict[str, Any]:
    if spec_path == "-":
        data = json.load(sys.stdin)
    else:
        with open(spec_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    if isinstance(data, list):
        return {"jobs": data}
    if not isinstance(data, dict) or "jobs" not in data:
        raise SystemExit("--batch spec must be a JSON list of jobs or {'jobs': [...], ...}")
    return data


def _build_grid_jobs(batch_src: str, out_dir: str, grid: Any, defaults: Dict[str, Any]) -> List[Dict[str, Any]]:
    if isinstance(grid, list):
        variants = grid
    elif isinstance(grid, dict):
        keys = sorted(grid.keys())
        values = []
        for k in keys:
            v = grid[k]
            values.append(v if isinstance(v, list) else [v])
        variants = [dict(zip(keys, combo)) for combo in itertools.product(*values)]
    else:
        raise SystemExit("--grid must be a JSON object {macro: [values]} or a list of define dicts")
    os.makedirs(out_dir, exist_ok=True)
    jobs = []
    for i, defs in enumerate(variants):
        job = dict(defaults)
        job.update({"src": batch_src, "out": os.path.join(out_dir, f"v{i:03d}.hsaco"),
                    "defines": defs, "id": f"v{i:03d}"})
        jobs.append(job)
    return jobs


def self_test() -> int:
    print("=== fast_compile_gate.py --self-test (offline, zero GPU) ===")
    os.environ["VJ_ALLOW_GPU"] = "0"
    os.environ.setdefault("HOME", "$HOME")
    tmp = tempfile.mkdtemp(prefix="vjfcg_selftest_", dir=RAMDISK)
    failures: List[str] = []
    try:
        # Ensure PCH is present/built.
        build_ms = ensure_pch(PCH_PATH, auto_build=True, quiet=False)
        if build_ms > 0:
            print(f"[pch] built {PCH_PATH} in {build_ms:.1f} ms ({os.path.getsize(PCH_PATH)} bytes)")
        else:
            print(f"[pch] ready {PCH_PATH} ({os.path.getsize(PCH_PATH)} bytes)")
        if not pch_is_fresh(PCH_PATH):
            failures.append("PCH missing after build")
            print("FAIL: PCH unavailable")
            return 1

        # ------------------------------------------------------------------ 1. benchmark real kernel
        real_src = REPO / "ops/kernels/vj_ds41_verify_ar_post_v5.hip"
        if not real_src.exists():
            real_src = Path(os.environ.get("VJ_REPO", "/srv/dev-bulk/vj-ds41-swarm/repo")) / "ops/kernels/vj_ds41_verify_ar_post_v5.hip"
        out_std = os.path.join(tmp, "ar_v5_std.hsaco")
        out_pch = os.path.join(tmp, "ar_v5_pch.hsaco")
        r_std = compile_and_gate(real_src, out_std, use_pch=False, max_vgpr=40, target_vgpr=40)
        r_pch = compile_and_gate(real_src, out_pch, use_pch=True, max_vgpr=40, target_vgpr=40)
        print("[1] benchmark real kernel:", real_src)
        print(f"    standard hipcc --genco + in-process gate : "
              f"total={r_std['total_ms']:.1f} ms (compile={r_std['compile_ms']:.1f} "
              f"gate={r_std['gate_ms']:.1f}) ok={r_std['ok']} vgpr={r_std['vgpr']} "
              f"lds={r_std['lds']} x4/wait={r_std['x4_per_wait']} hazards={r_std['hazards']}")
        print(f"    PCH + /dev/shm + in-process gate         : "
              f"total={r_pch['total_ms']:.1f} ms (compile={r_pch['compile_ms']:.1f} "
              f"gate={r_pch['gate_ms']:.1f}) ok={r_pch['ok']} vgpr={r_pch['vgpr']} "
              f"lds={r_pch['lds']} x4/wait={r_pch['x4_per_wait']} hazards={r_pch['hazards']}")
        if not r_std["ok"]:
            failures.append(f"standard compile/gate failed: {r_std['errors']}")
        if not r_pch["ok"]:
            failures.append(f"PCH compile/gate failed: {r_pch['errors']}")
        if not r_pch.get("pch_used"):
            failures.append("PCH was not used for real kernel compile")
        speedup_total = (r_std["total_ms"] / r_pch["total_ms"]) if r_pch["total_ms"] > 0 else 0.0
        speedup_compile = (r_std["compile_ms"] / r_pch["compile_ms"]) if r_pch["compile_ms"] > 0 else 0.0
        print(f"    speedup: total={speedup_total:.2f}x compile={speedup_compile:.2f}x "
              f"(delta={r_std['total_ms'] - r_pch['total_ms']:.1f} ms)")

        # ------------------------------------------------------------------ 2. negative control
        bad_src = os.path.join(tmp, "vj_bad_negative_control.hip")
        with open(bad_src, "w", encoding="utf-8") as fh:
            fh.write('''#include <hip/hip_runtime.h>
#include <cstdint>
extern "C" __global__ void vj_bad_negative_control(const float* in, float* out) {
    uint32_t addr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(in));
    asm volatile("buffer_load_dword v0, %0, s[0:3], 0 offen\\n\\ts_waitcnt vmcnt(1)"
                 ::"v"(addr) : "v0", "memory");
    out[threadIdx.x] = 1.0f;
}
''')
        bad_out = os.path.join(tmp, "bad_neg.hsaco")
        r_bad = compile_and_gate(bad_src, bad_out, use_pch=True, max_vgpr=40)
        print(f"[2] negative control (inline-asm buffer_load_dword + s_waitcnt vmcnt(1)): "
              f"ok={r_bad['ok']} status={r_bad['status']} banned={len(r_bad['banned_asm'])}")
        for e in r_bad["errors"][:4]:
            print(f"    rejected: {e}")
        if r_bad["ok"]:
            failures.append("negative control was NOT rejected fail-closed")
        if not r_bad["banned_asm"] and not any("BANNED" in e for e in r_bad["errors"]):
            failures.append("negative control rejected but without banned-asm evidence")
        if r_bad["status"] == "COMPILE_FAIL":
            failures.append("negative control did not reach the gate (compile failed)")

        # ------------------------------------------------------------------ 3. 4-variant parallel batch
        batch_src = os.path.join(tmp, "vj_batch_variant.hip")
        with open(batch_src, "w", encoding="utf-8") as fh:
            fh.write('''#include <hip/hip_runtime.h>
#include <cstdint>
#ifndef VJ_VARIANT
#define VJ_VARIANT 0
#endif
extern "C" __global__ __launch_bounds__(64, 6)
void vj_batch_variant(const float* __restrict__ in, float* __restrict__ out, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] * static_cast<float>(VJ_VARIANT + 1) +
                        static_cast<float>(threadIdx.x & 63u);
}
''')
        jobs = [{"src": batch_src, "out": os.path.join(tmp, f"batch_v{i}.hsaco"),
                 "defines": {"VJ_VARIANT": i}, "id": f"v{i:03d}", "max_vgpr": 40}
                for i in range(4)]
        t0 = time.perf_counter()
        bres = compile_batch(jobs, max_workers=4, use_pch=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ok_count = sum(1 for r in bres if r["ok"])
        print(f"[3] 4-variant parallel batch: {ok_count}/4 ok in {elapsed_ms:.1f} ms "
              f"(<2000 ms required)")
        for r in bres:
            print(f"    {r['id']} defs={r['defines']} ok={r['ok']} vgpr={r['vgpr']} "
                  f"total={r['total_ms']:.1f}ms pch={r['pch_used']}")
        if ok_count != 4:
            failures.append(f"parallel batch only {ok_count}/4 succeeded")
        if elapsed_ms >= 2000.0:
            failures.append(f"parallel batch took {elapsed_ms:.1f} ms (>= 2000 ms)")

        # ------------------------------------------------------------------ 4. conflicting-macro fallback
        fb_src = os.path.join(tmp, "vj_conflict_macro.hip")
        with open(fb_src, "w", encoding="utf-8") as fh:
            fh.write('''#define __HIP_PLATFORM_AMD__ 1
#include <hip/hip_runtime.h>
extern "C" __global__ void vj_conflict_macro(float* out) {
    out[threadIdx.x] = 2.0f;
}
''')
        fb_out = os.path.join(tmp, "conflict_macro.hsaco")
        r_fb = compile_and_gate(fb_src, fb_out, use_pch=True, max_vgpr=40)
        print(f"[4] conflicting pre-include macro fallback: ok={r_fb['ok']} pch_used={r_fb['pch_used']} "
              f"fallback={r_fb['fallback']!r}")
        if not r_fb["ok"]:
            failures.append(f"conflicting-macro fallback failed: {r_fb['errors']}")
        if r_fb.get("pch_used"):
            failures.append("conflicting-macro source wrongly used PCH")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    if failures:
        print("SELF-TEST FAILED:")
        for f in failures:
            print("  -", f)
        return 1
    print("SELF-TEST PASS: all offline checks succeeded")
    return 0


# ------------------------------------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------------------------------------
def _print_single(res: Dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(res, indent=2))
        return
    print(f"ok={res['ok']} status={res['status']} kernel={res.get('kernel', '')}")
    print(f"  vgpr={res['vgpr']} sgpr={res['sgpr']} lds={res['lds']} text={res['text']} "
          f"x4_per_wait={res['x4_per_wait']} hazards={res['hazards']}")
    print(f"  compile_ms={res['compile_ms']} gate_ms={res['gate_ms']} total_ms={res['total_ms']} "
          f"pch_used={res.get('pch_used')} fallback={res.get('fallback')}")
    if res.get("errors"):
        for e in res["errors"]:
            print(f"  ERROR: {e}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Fast PCH gfx906 .hip->.hsaco compile + in-process strict gate")
    ap.add_argument("src", nargs="?", help="source .hip")
    ap.add_argument("out", nargs="?", help="output .hsaco")
    ap.add_argument("--json", action="store_true", help="emit full structured JSON")
    ap.add_argument("--max-vgpr", type=int, default=40)
    ap.add_argument("--target-vgpr", type=int, default=40)
    ap.add_argument("--max-lds", type=int)
    ap.add_argument("--allow-flat", action="store_true")
    ap.add_argument("--allow-mul-u32", action="store_true")
    ap.add_argument("--no-atomics", action="store_true")
    ap.add_argument("--kernarg-map", action="append", default=[])
    ap.add_argument("--abi-header", action="append", default=[])
    ap.add_argument("--src", dest="scan_src", action="append", default=[])
    ap.add_argument("-D", "--define", dest="defines", action="append", default=[])
    ap.add_argument("--extra-flag", action="append", default=[])
    ap.add_argument("--no-pch", action="store_true")
    ap.add_argument("--no-auto-pch", action="store_true")
    ap.add_argument("--pch", default=PCH_PATH)
    ap.add_argument("--batch", nargs="?", const="-", metavar="SPEC.json",
                    help="parallel batch from a JSON spec (list of jobs or {'jobs': [...]})")
    ap.add_argument("--batch-src", help="source .hip for grid-based batch")
    ap.add_argument("--out-dir", help="output directory for --batch-src grid variants")
    ap.add_argument("--grid", help="JSON object {macro: [values]} or list of define dicts")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    common: Dict[str, Any] = {
        "extra_flags": args.extra_flag,
        "max_vgpr": args.max_vgpr, "target_vgpr": args.target_vgpr, "max_lds": args.max_lds,
        "allow_flat": args.allow_flat, "allow_mul_u32": args.allow_mul_u32,
        "no_atomics": args.no_atomics,
        "kernarg_map": args.kernarg_map or None, "abi_header": args.abi_header or None,
        "use_pch": not args.no_pch, "pch": args.pch,
        "auto_build_pch": not args.no_auto_pch,
    }

    if args.batch:
        if args.batch_src or args.grid:
            spec = {"jobs": []}
        else:
            spec = _load_batch_spec(args.batch)
            defaults = spec.get("defaults", {})
            jobs = spec["jobs"]
            t0 = time.perf_counter()
            res = compile_batch(jobs, max_workers=(args.workers or spec.get("max_workers")),
                                defaults=defaults, **common)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            summary = {
                "ok": all(r["ok"] for r in res),
                "count": len(res),
                "ok_count": sum(1 for r in res if r["ok"]),
                "elapsed_ms": round(elapsed_ms, 2),
                "results": res,
            }
            if args.json:
                print(json.dumps(summary, indent=2))
            else:
                print(f"batch: {summary['ok_count']}/{summary['count']} ok in {elapsed_ms:.1f} ms")
                for r in res:
                    print(f"  {r.get('id', ''):<8} ok={r['ok']} status={r['status']} "
                          f"vgpr={r['vgpr']} lds={r['lds']} text={r['text']} "
                          f"total={r['total_ms']}ms pch={r.get('pch_used')}")
                    for e in r.get("errors", [])[:2]:
                        print(f"    ERROR: {e}")
            return 0 if summary["ok"] else 1

    if args.batch_src or args.grid:
        if not (args.batch_src and args.out_dir and args.grid):
            ap.error("--batch-src requires --out-dir and --grid")
        with open(args.grid, "r", encoding="utf-8") as fh:
            grid = json.load(fh)
        defaults = {k: v for k, v in common.items() if k not in ("use_pch",)}
        # Keep common options; grid defines only supplies -D macros.
        jobs = _build_grid_jobs(args.batch_src, args.out_dir, grid, {})
        t0 = time.perf_counter()
        res = compile_batch(jobs, max_workers=(args.workers or None), defaults=defaults, **common)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        summary = {
            "ok": all(r["ok"] for r in res),
            "count": len(res),
            "ok_count": sum(1 for r in res if r["ok"]),
            "elapsed_ms": round(elapsed_ms, 2),
            "results": res,
        }
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(f"batch: {summary['ok_count']}/{summary['count']} ok in {elapsed_ms:.1f} ms")
            for r in res:
                print(f"  {r.get('id', ''):<8} ok={r['ok']} status={r['status']} "
                      f"vgpr={r['vgpr']} lds={r['lds']} text={r['text']} "
                      f"total={r['total_ms']}ms pch={r.get('pch_used')}")
                for e in r.get("errors", [])[:2]:
                    print(f"    ERROR: {e}")
        return 0 if summary["ok"] else 1

    if not (args.src and args.out):
        ap.error("SRC and OUT are required unless --batch/--self-test")
    res = compile_and_gate(
        args.src, args.out, defines=args.defines or None,
        src_scan=args.scan_src or None, **common)
    _print_single(res, args.json)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
