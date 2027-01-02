#!/usr/bin/env python3
"""Closed-loop AlphaEvolve/FunSearch-style evolutionary kernel optimizer (gfx906 .hip).

Zero-GPU offline test:
    ./vj_evo_search.py --offline-test

Live loop (one generation):
  1. Build tiny <=4 KB context prompt: top-2 .hip sources, exact hot-loop ISA excerpts,
     previous metrics (VGPR/LDS/x4_per_wait/us/GB/s/PMC), and 5 proven gfx906 laws.
  2. Spawn K parallel fast LLM mutations via
       pi --provider opencode-go --model deepseek-v4.1-flash --thinking high -p ...
  3. Compile + fail-closed strict-gate all K in parallel (fast_compile_gate.py when
     present, else compile_hsaco.sh). Any spill/bad-ISA/over-VGPR mutant is discarded.
  4. Optionally sweep autotune_hsaco.py grid knobs, then evaluate survivors through
     resident_benchd.py (Unix socket) or bench_bin on cards 0/1/2.
  5. Run rocprofv3 PMCs (SQ_WAVES, SQ_LDS_BANK_CONFLICT, TCC_HIT, TCC_MISS) ONLY for
     the top-2 survivors of each generation.
  6. Append every generation to <work-dir>/evo_ledger.jsonl and refresh
     best.hip / best.hsaco / best_summary.json.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import os
import re
import shlex
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

FAST_LAB = Path(os.environ.get("VJ_FAST_LAB", str(Path(__file__).resolve().parent)))
REPO = Path(os.environ.get("VJ_REPO", "/srv/dev-bulk/vj-ds41-swarm/repo"))
PROVEN_DOC = FAST_LAB.parent / "PROVEN_MOVES_AND_DEAD_ENDS.md"
COMPILE_SH = FAST_LAB / "compile_hsaco.sh"
FAST_COMPILE_GATE = FAST_LAB / "fast_compile_gate.py"
AUTOTUNE = FAST_LAB / "autotune_hsaco.py"
STRICT_GATE = REPO / "tools/vj_strict_gate.py"
OBJDUMP = "/srv/dev/opt/therock-7.12/lib/llvm/bin/llvm-objdump"
for _c in (OBJDUMP, "/opt/rocm/llvm/bin/llvm-objdump", "llvm-objdump"):
    if os.path.exists(_c) or _c == "llvm-objdump":
        OBJDUMP = _c
        break
READELF = "/srv/dev/opt/therock-7.12/lib/llvm/bin/llvm-readelf"
for _c in (READELF, "/opt/rocm/llvm/bin/llvm-readelf", "llvm-readelf"):
    if os.path.exists(_c) or _c == "llvm-readelf":
        READELF = _c
        break

PROMPT_MAX_BYTES = 4096
PMC_COUNTERS = ["SQ_WAVES", "SQ_LDS_BANK_CONFLICT", "TCC_HIT", "TCC_MISS"]

# Five gfx906 laws distilled verbatim from PROVEN_MOVES_AND_DEAD_ENDS.md.
GFX906_LAWS = [
    "Strict <=40 VGPR (6-wave) streaming kernels; ANY spill or >40 VGPR is rejected fail-closed.",
    "LDS cliff: keep M<=4 kernels <=12 KB LDS and M=5..6 <16.1 KB (<=15.8 KB for 4 WGs/CU).",
    "Batch x4/b128 loads before the first vmcnt(0); target >=2.5 x4/wait (~638 GB/s, 84% HBM2).",
    "Keep SQ_WAVES >=~240 on streaming GEMVs; keep cross-WG sync grids <=60 WGs and BAR0 AR <=40 tiles.",
    "Never re-quantize activations per WG; never >60-WG spin-waits; inline-asm buffer_load/global_load or manual vmcnt(>0) is banned.",
]

OFFLINE_TEMPLATE = """#include <hip/hip_runtime.h>
#ifndef UNROLL_N
#define UNROLL_N 1
#endif
extern "C" __global__ void evo_vec(const float* __restrict__ a, float* __restrict__ b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float acc = 0.0f;
  #pragma unroll UNROLL_N
  for (int k = 0; k < UNROLL_N; ++k) {
    if (i + k < n) acc += a[i + k];
  }
  if (i < n) b[i] = acc;
}
"""

ILLEGAL_HIP = """#include <hip/hip_runtime.h>
extern "C" __global__ void evo_bad(float* b) {
  int i = threadIdx.x;
  asm volatile("buffer_load_dword v0, off, s[0:3], 0\\ns_waitcnt vmcnt(1)" ::: "memory");
  b[i] = 1.0f;
}
"""


# --------------------------------------------------------------------------- utils
def _truncate_bytes(text: str, limit: int, marker: str = "\n...[truncated]") -> str:
    """Return text encoded in <= limit bytes (valid UTF-8, marker included if cut)."""
    if limit <= 0:
        return ""
    raw = text.encode("utf-8", errors="ignore")
    if len(raw) <= limit:
        return text
    mb = marker.encode("utf-8")
    if len(mb) >= limit:
        return raw[:limit].decode("utf-8", errors="ignore")
    keep = raw[: limit - len(mb)]
    # Avoid splitting a multi-byte UTF-8 codepoint.
    while keep and (keep[-1] & 0xC0) == 0x80:
        keep = keep[:-1]
    while keep:
        try:
            s = keep.decode("utf-8")
            break
        except UnicodeDecodeError:
            keep = keep[:-1]
    else:
        s = ""
    return s + marker


def _latest_error_line(txt: str) -> str:
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if any(k in ln for k in ("FAIL", "error:", "BANNED", "fatal", "ERROR", "undef")):
            return ln[:300]
    return (lines[-1] if lines else "unknown error")[:300]


def parse_gate_output(txt: str) -> Dict[str, Any]:
    """Parse vj_strict_gate.py table + audit output into compact metrics."""
    kernels = []
    audit = []
    for line in txt.splitlines():
        s = line.strip()
        m = re.match(
            r"^(\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(PASS\S*|FAIL\S*)",
            s,
        )
        if m:
            kernels.append(
                {
                    "name": m.group(1),
                    "vgpr": int(m.group(2)),
                    "sgpr": int(m.group(3)),
                    "lds": int(m.group(4)),
                    "scratch": int(m.group(5)),
                    "text": int(m.group(6)),
                    "status": m.group(10),
                }
            )
        ma = re.match(
            r"^(\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+(\d+)\s+([\d.]+)\s+(\d+)\s+(FAIL\(\d+\)|OK|FLAG\(\d+\))\s+(\d+)\s+(\S+)",
            s,
        )
        if ma:
            audit.append(
                {
                    "name": ma.group(1),
                    "x4_per_wait": float(ma.group(6)),
                    "hazards": int(ma.group(11)),
                    "status": ma.group(12),
                }
            )
    vgpr = max((k["vgpr"] for k in kernels), default=0)
    lds = max((k["lds"] for k in kernels), default=0)
    scratch = max((k["scratch"] for k in kernels), default=0)
    text = max((k["text"] for k in kernels), default=0)
    x4w = max((a["x4_per_wait"] for a in audit), default=0.0)
    hazards = sum(a["hazards"] for a in audit)
    failed = any("FAIL" in k["status"] for k in kernels) or not kernels
    return {
        "kernels": kernels,
        "audit": audit,
        "vgpr": vgpr,
        "sgpr": max((k["sgpr"] for k in kernels), default=0),
        "lds": lds,
        "scratch": scratch,
        "text": text,
        "x4_per_wait": round(x4w, 3),
        "hazards": hazards,
        "failed": failed,
    }


# ------------------------------------------------------------------ hot-loop ISA
def extract_hot_loop_isa(hsaco_path: Path, max_chars: int = 900) -> str:
    """Return exact gfx906 disassembly excerpt of the hottest inner loop."""
    if not hsaco_path or not Path(hsaco_path).exists():
        return "(ISA unavailable)"
    try:
        p = subprocess.run(
            [OBJDUMP, "-d", "--mcpu=gfx906", str(hsaco_path)],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception as exc:
        return f"(ISA unavailable: {exc})"
    if p.returncode != 0:
        return "(ISA unavailable: objdump failed)"
    funcs: Dict[str, List[Tuple[int, str, str]]] = {}
    func_start: Dict[str, int] = {}
    cur = None
    for line in p.stdout.splitlines():
        m = re.match(r"^([0-9a-fA-F]+)\s+<([^>]+)>:", line)
        if m:
            cur = m.group(2)
            func_start[cur] = int(m.group(1), 16)
            funcs.setdefault(cur, [])
            continue
        if cur is None:
            continue
        mi = re.match(r"^\s*([0-9a-fA-F]+):\s+(.*)$", line)
        if not mi:
            continue
        addr = int(mi.group(1), 16)
        body = mi.group(2)
        code = body.split("//", 1)[0].strip()
        if not code or code.startswith("."):
            continue
        funcs[cur].append((addr, code, line.strip()))
    best_seg: List[str] = []
    best_score = -1
    mem_re = re.compile(r"\b(?:buffer_load|global_load|flat_load|ds_read|s_load)\b")
    for fn, insns in funcs.items():
        if not insns:
            continue
        by_addr = {a: i for i, (a, _c, _l) in enumerate(insns)}
        loops: List[Tuple[int, int]] = []
        base = func_start.get(fn, insns[0][0])
        for i, (addr, code, _l) in enumerate(insns):
            if code.startswith(("s_branch", "s_cbranch")):
                tgt = None
                mt = re.search(r"<" + re.escape(fn) + r"\+0x([0-9a-fA-F]+)>", code)
                if mt:
                    tgt = base + int(mt.group(1), 16)
                else:
                    mt = re.search(r"0x([0-9a-fA-F]+)", code)
                    if mt:
                        tgt = int(mt.group(1), 16)
                if tgt is not None and tgt <= addr and tgt in by_addr:
                    j = by_addr[tgt]
                    if j < i:
                        loops.append((j, i))
        if not loops:
            # Fallback: window around first memory load.
            for i, (_a, code, _l) in enumerate(insns):
                if mem_re.search(code):
                    loops.append((max(0, i - 3), min(len(insns) - 1, i + 14)))
                    break
        for j, i in loops:
            seg = insns[j : i + 1]
            score = sum(1 for _a, c, _l in seg if mem_re.search(c))
            score = score * 100 - len(seg)  # prefer inner (smaller) with more loads
            if score > best_score:
                best_score = score
                best_seg = [f"  {c}" for _a, c, _l in seg]
        if best_score >= 0 and not loops:
            continue
    if not best_seg:
        return "(ISA unavailable: no instructions)"
    text = "\n".join(best_seg)
    if len(text) > max_chars:
        text = text[:max_chars] + "\n  ...[ISA excerpt truncated]"
    return text


# -------------------------------------------------------------------- compilation
_FCG_MOD: Any = None
_FCG_LOADED = False


def _load_fast_compile_gate():
    global _FCG_MOD, _FCG_LOADED
    if _FCG_LOADED:
        return _FCG_MOD
    _FCG_LOADED = True
    if not FAST_COMPILE_GATE.exists():
        return None
    try:
        spec = importlib.util.spec_from_file_location("vj_fast_compile_gate", str(FAST_COMPILE_GATE))
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _FCG_MOD = mod
    except Exception:
        _FCG_MOD = None
    return _FCG_MOD


def _normalize_fcg_result(res: Any, hsaco: Path, max_vgpr: int) -> Optional[Dict[str, Any]]:
    if not isinstance(res, dict):
        return None
    ok = bool(res.get("ok", False))
    out = {
        "ok": ok,
        "vgpr": int(res.get("vgpr", 0) or 0),
        "sgpr": int(res.get("sgpr", 0) or 0),
        "lds": int(res.get("lds", 0) or 0),
        "scratch": int(res.get("scratch", 0) or 0),
        "text": int(res.get("text", 0) or 0),
        "x4_per_wait": float(res.get("x4_per_wait", 0.0) or 0.0),
        "hazards": int(res.get("hazards", 0) or 0),
        "compile_ms": float(res.get("compile_ms", 0.0) or 0.0),
        "gate_ms": float(res.get("gate_ms", 0.0) or 0.0),
        "total_ms": float(res.get("total_ms", 0.0) or 0.0),
        "backend": "fast_compile_gate",
        "status": str(res.get("status", "") or ""),
        "error": "",
    }
    err_bits: List[str] = []
    if res.get("error"):
        err_bits.append(str(res["error"]))
    if res.get("reason"):
        err_bits.append(str(res["reason"]))
    for e in res.get("errors") or []:
        if e:
            err_bits.append(str(e))
    for b in res.get("banned_asm") or []:
        if b:
            err_bits.append(str(b))
    if err_bits:
        out["error"] = "; ".join(err_bits)[:400]
    if ok and (out["vgpr"] > max_vgpr or out["scratch"] > 0 or not hsaco.exists()):
        out["ok"] = False
        out["error"] = out["error"] or f"gate violation vgpr={out['vgpr']} scratch={out['scratch']}"
    if not ok and not out["error"]:
        out["error"] = f"fast_compile_gate rejected ({out.get('status') or 'FAIL'})"
    return out


def _compile_via_fast_gate(hip: Path, hsaco: Path, max_vgpr: int) -> Optional[Dict[str, Any]]:
    mod = _load_fast_compile_gate()
    if mod is None:
        return None
    # Try documented/in-process compile entrypoints (accept several common names).
    fn = None
    for name in ("compile_and_gate", "compile_hip", "compile_file", "compile_one", "compile_src", "compile"):
        cand = getattr(mod, name, None)
        if callable(cand):
            fn = cand
            break
    if fn is None:
        return None
    t0 = time.monotonic()
    try:
        try:
            res = fn(str(hip), str(hsaco), max_vgpr=max_vgpr)
        except TypeError:
            try:
                res = fn(str(hip), str(hsaco), max_vgpr)
            except TypeError:
                res = fn(hip=str(hip), out=str(hsaco), max_vgpr=max_vgpr)
        norm = _normalize_fcg_result(res, hsaco, max_vgpr)
        if norm is not None:
            if norm.get("total_ms", 0.0) <= 0:
                norm["total_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
            return norm
    except Exception:
        return None
    return None


def compile_and_gate(hip: Path, hsaco: Path, max_vgpr: int) -> Dict[str, Any]:
    """Fail-closed compile + strict gate. Prefers fast_compile_gate.py, else compile_hsaco.sh."""
    if hsaco.exists():
        try:
            hsaco.unlink()
        except OSError:
            pass
    t0 = time.monotonic()
    # 1. Preferred fast in-process gate (Piece B).
    fast = _compile_via_fast_gate(hip, hsaco, max_vgpr)
    if fast is not None:
        return fast
    # 2. Fallback: compile_hsaco.sh (hipcc --genco + vj_strict_gate.py hard fail-closed).
    env = dict(os.environ, HOME="$HOME", VJ_ALLOW_GPU="0")
    cmd = [str(COMPILE_SH), str(hip), str(hsaco), "--max-vgpr", str(max_vgpr)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=env)
    except subprocess.TimeoutExpired:
        return {"ok": False, "backend": "compile_hsaco", "error": "compile timeout", "vgpr": 0,
                "lds": 0, "text": 0, "x4_per_wait": 0.0, "total_ms": 120000.0}
    ms = round((time.monotonic() - t0) * 1000.0, 1)
    out = p.stdout + "\n" + p.stderr
    gate = parse_gate_output(out)
    ok = (
        p.returncode == 0
        and hsaco.exists()
        and not gate["failed"]
        and gate["vgpr"] <= max_vgpr
        and gate["scratch"] == 0
    )
    res = {
        "ok": ok,
        "vgpr": gate["vgpr"],
        "sgpr": gate["sgpr"],
        "lds": gate["lds"],
        "scratch": gate["scratch"],
        "text": gate["text"],
        "x4_per_wait": gate["x4_per_wait"],
        "hazards": gate["hazards"],
        "total_ms": ms,
        "backend": "compile_hsaco",
        "error": "" if ok else _latest_error_line(out),
    }
    if not ok and hsaco.exists():
        try:
            hsaco.unlink()
        except OSError:
            pass
    return res


# ------------------------------------------------------------------ LLM mutations
def extract_fenced_hip(text: str) -> Optional[str]:
    """Extract a clean fenced HIP/C++ code block from LLM output."""
    blocks = re.findall(r"```(?:hip|cpp|c\+\+|cuda|CUDA|HIP)?[ \t]*\r?\n(.*?)```", text, flags=re.S | re.I)
    if not blocks:
        # Also accept ```hip { ... } ``` on one line? Fall back to any fenced block.
        blocks = re.findall(r"```[^\n]*\n(.*?)```", text, flags=re.S)
    if not blocks:
        return None
    # Prefer a block containing a global kernel definition, else the longest block.
    kernel_blocks = [b.strip() for b in blocks if "__global__" in b]
    pick = max(kernel_blocks, key=len) if kernel_blocks else max((b.strip() for b in blocks), key=len)
    return pick if pick.strip() else None


def _parse_model_spec(model: str, provider_override: str = "") -> Tuple[str, str]:
    provider = provider_override or "opencode-go"
    m = model.strip()
    if "/" in m:
        p, name = m.split("/", 1)
        if not provider_override:
            provider = p
        m = name
    return provider, m


def spawn_llm_mutants(
    prompt: str,
    k: int,
    model: str,
    gen_dir: Path,
    provider_override: str = "",
    timeout_s: int = 180,
) -> List[Dict[str, Any]]:
    """Spawn K parallel pi mutations; write clean fenced .hip candidates."""
    provider, model_name = _parse_model_spec(model, provider_override)
    env = dict(os.environ, HOME="$HOME", VJ_ALLOW_GPU="0")
    pi_bin = shutil.which("pi", path=env.get("PATH", os.environ.get("PATH", ""))) or "$HOME/.local/bin/pi"

    def one(idx: int) -> Dict[str, Any]:
        cid = f"cand_{idx:02d}"
        hip_path = gen_dir / f"{cid}.hip"
        cmd = [
            pi_bin,
            "--provider",
            provider,
            "--model",
            model_name,
            "--thinking",
            "high",
            "-p",
            prompt,
        ]
        t0 = time.monotonic()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, env=env, cwd=str(gen_dir))
            out = p.stdout + "\n" + p.stderr
            ms = round((time.monotonic() - t0) * 1000.0, 1)
            if p.returncode != 0:
                return {"id": cid, "hip": str(hip_path), "ok_llm": False,
                        "llm_error": _latest_error_line(out), "llm_ms": ms}
            code = extract_fenced_hip(p.stdout)
            if not code:
                return {"id": cid, "hip": str(hip_path), "ok_llm": False,
                        "llm_error": "no fenced HIP code block in pi output", "llm_ms": ms}
            hip_path.write_text(code + "\n")
            return {"id": cid, "hip": str(hip_path), "ok_llm": True, "llm_error": "", "llm_ms": ms}
        except subprocess.TimeoutExpired:
            return {"id": cid, "hip": str(hip_path), "ok_llm": False,
                    "llm_error": f"pi timeout after {timeout_s}s", "llm_ms": timeout_s * 1000.0}
        except Exception as exc:
            return {"id": cid, "hip": str(hip_path), "ok_llm": False, "llm_error": str(exc), "llm_ms": 0.0}

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, k)) as ex:
        return list(ex.map(one, range(k)))


# ------------------------------------------------------------------ mock mutator
def _template_unroll(src: str) -> int:
    m = re.search(r"#define\s+UNROLL_N\s+(\d+)", src)
    return int(m.group(1)) if m else 1


def _set_unroll(src: str, n: int) -> str:
    return re.sub(r"#define\s+UNROLL_N\s+\d+", f"#define UNROLL_N {n}", src, count=1)


def mock_spawn_mutants(gen: int, k: int, archives: List[Dict[str, Any]], gen_dir: Path, base_src: str) -> List[Dict[str, Any]]:
    """Deterministic offline mutator: gen1 includes exactly one intentionally illegal mutant."""
    parent = archives[0] if archives else {"hip": "", "source": base_src}
    try:
        psrc = Path(parent["hip"]).read_text()
    except Exception:
        psrc = base_src
    cur_n = _template_unroll(psrc)
    out = []
    for idx in range(k):
        cid = f"cand_{idx:02d}"
        hip_path = gen_dir / f"{cid}.hip"
        if gen == 1 and idx == k - 1:
            # Intentionally illegal mutant (banned inline-asm buffer_load + vmcnt(1)).
            hip_path.write_text(ILLEGAL_HIP)
            out.append({"id": cid, "hip": str(hip_path), "ok_llm": True, "llm_error": "", "llm_ms": 0.0,
                        "mock_note": "intentionally_illegal"})
            continue
        if gen == 1:
            new_n = 2 + 2 * idx  # idx0 -> 2
        else:
            new_n = cur_n + 2 + idx  # gen2 -> 4, 5 ...
        src = _set_unroll(psrc if gen > 1 else base_src, new_n)
        src += f"\n// offline mock mutation gen={gen} idx={idx} unroll={new_n}\n"
        hip_path.write_text(src)
        out.append({"id": cid, "hip": str(hip_path), "ok_llm": True, "llm_error": "", "llm_ms": 0.0,
                    "mock_note": f"mock_unroll_{new_n}"})
    return out


# ------------------------------------------------------------ KernelPro diagnosis
def diagnose_bottlenecks(c: Dict[str, Any], max_vgpr: int = 40, sol_floor_us: float = 0.0) -> str:
    """Shared KernelPro-style deterministic semantic bottleneck tagger (Trigger -> Action)."""
    try:
        if str(FAST_LAB) not in sys.path:
            sys.path.insert(0, str(FAST_LAB))
        import semantic_diag as _sd
        return _sd.format_tags(c, max_vgpr=max_vgpr, sol_floor_us=sol_floor_us)
    except Exception:
        return "CLEAN_STATIC"


# -------------------------------------------------------------------- prompt build
def build_context_prompt(gen: int, archives: List[Dict[str, Any]], laws: List[str],
                         max_vgpr: int = 40, sol_floor_us: float = 0.0) -> str:
    """Build a TINY <=4096-byte prompt: ONLY top-2 .hip files, their hot-loop ISA,
    KernelPro semantic bottleneck tags, previous metrics, and 5 gfx906 laws."""
    top = archives[:2]
    intro = (
        f"GFX906 CLEAN-SLATE COLLAPSE GEN {gen}: apply Delete -> 5x-15x Clean-Slate -> Never Patch.\n"
        "Reject timid 5-10% tweaks on starved kernels: radically redesign tiling, LDS staging, sub-wave layout, "
        "or phase fusion from scratch; preserve parity-clean stepping stones that slash VGPRs/LDS/barriers.\n"
        "Proven: 6-wave <=40V, 2-deep b128 x4/wait>=2.5, Wave64 DPP, 8/16-lane short-K, L2-cached partials, glc+slc weights.\n"
        "Dead ends: SQ_WAVES<240 wave-drop, <=24V 40-wave cliff, >16KB LDS (>12KB M<=4), per-WG requant, global grid_sync, asm loads.\n"
        "Hard rules: <=40 VGPR, 0 spills, .text<16KB, gfx906-only ISA, bit-exact math, keep extern \"C\" kernel name/ABI.\n"
        "Output exactly ONE fenced ```hip block with a complete compilable .hip file. No prose.\n"
    )
    laws_txt = "GFX906_LAWS (from PROVEN_MOVES_AND_DEAD_ENDS.md):\n" + "\n".join(
        f"{i+1}. {law}" for i, law in enumerate(laws[:5])
    )

    metric_lines = ["PREVIOUS_TOP_METRICS:"]
    for rank, c in enumerate(top, 1):
        pmc = c.get("pmcs") or {}
        pmc_s = ",".join(f"{k}={pmc.get(k)}" for k in PMC_COUNTERS) if pmc else "none"
        diag = diagnose_bottlenecks(c, max_vgpr=max_vgpr, sol_floor_us=sol_floor_us)
        metric_lines.append(
            f"#{rank} {c['id']} gen={c.get('generation')} VGPR={c.get('vgpr')} LDS={c.get('lds')} "
            f"x4/wait={c.get('x4_per_wait')} us={c.get('us')} GB/s={c.get('gbs')} PMC[{pmc_s}] DIAG[{diag}]"
        )
    if not top:
        metric_lines.append("#0 none")
    metrics_txt = "\n".join(metric_lines)

    # Reserve fixed sections, then split remaining budget between ISA and .hip excerpts.
    fixed_len = sum(len(x.encode()) for x in (intro, laws_txt, metrics_txt)) + 220
    avail = max(400, PROMPT_MAX_BYTES - fixed_len)
    n = max(1, len(top))
    isa_budget_total = min(avail // 2, 760)
    isa_each = max(80, isa_budget_total // n)
    hip_budget_total = max(300, avail - isa_each * n)
    hip_each = max(160, (hip_budget_total - 30 * n) // n)

    parts = [intro, laws_txt, metrics_txt, "--- TOP CANDIDATE KERNELS ---"]
    for rank, c in enumerate(top, 1):
        hip_p = Path(c.get("hip", ""))
        try:
            src = hip_p.read_text() if c.get("hip") and hip_p.exists() else ""
        except Exception:
            src = ""
        if not src:
            src = c.get("source", "") or "(source unavailable)"
        src_cut = _truncate_bytes(src, hip_each, "\n//...[hip truncated]")
        parts.append(f"=== TOP{rank} {c['id']} HIP ({len(src.encode())}B total) ===\n{src_cut}")
        isa = c.get("isa_excerpt") or extract_hot_loop_isa(Path(c.get("hsaco", "")), isa_each)
        isa_cut = _truncate_bytes(isa, isa_each, "\n  //...[ISA truncated]")
        parts.append(f"--- TOP{rank} HOT-LOOP ISA EXCERPT ---\n{isa_cut}")
    if not top:
        parts.append("(no parent kernel yet)")
    prompt = "\n".join(parts)
    # Hard guarantee <= 4 KB.
    if len(prompt.encode("utf-8")) > PROMPT_MAX_BYTES:
        prompt = _truncate_bytes(prompt, PROMPT_MAX_BYTES, "\n...[prompt truncated]")
    assert len(prompt.encode("utf-8")) <= PROMPT_MAX_BYTES
    return prompt


# --------------------------------------------------------------------- evaluation
def guess_kernel_name(hip: Optional[Path], hsaco: Optional[Path] = None) -> str:
    if hip and hip.exists():
        try:
            txt = hip.read_text(errors="ignore")
            m = re.search(r"__global__\s+(?:[A-Za-z0-9_:<>\s\*]+?)\s+([A-Za-z_]\w*)\s*\(", txt)
            if m:
                return m.group(1)
        except Exception:
            pass
    if hsaco and hsaco.exists():
        try:
            p = subprocess.run([READELF, "--symbols", str(hsaco)], capture_output=True, text=True, timeout=10)
            for ln in p.stdout.splitlines():
                parts = ln.split()
                if len(parts) >= 8 and parts[3] == "FUNC" and parts[7] != "_DYNAMIC":
                    return parts[7]
        except Exception:
            pass
    return "main"


def _parse_us_gbs(txt: str) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[str]]:
    us = None
    m_us = re.findall(r"(?:cand|kernel|us|v\d+)=([\d.]+)\s*us", txt)
    if m_us:
        us = float(m_us[-1])
    else:
        m_any = re.findall(r"([\d.]+)\s*us", txt)
        if m_any:
            us = float(m_any[-1])
    gbs = None
    m_g = re.search(r"([\d.]+)\s*GB/s", txt)
    if m_g:
        gbs = float(m_g.group(1))
    sp = None
    m_sp = re.search(r"speedup=([\d.]+)x", txt)
    if m_sp:
        sp = float(m_sp.group(1))
    par = None
    m_par = re.search(r"parity=(\S+)", txt)
    if m_par:
        par = m_par.group(1)
    return us, gbs, sp, par


def _parse_rocpd_pmcs(db_path: Path) -> Dict[str, float]:
    pmcs: Dict[str, float] = {}
    if not db_path.exists():
        return pmcs
    try:
        con = sqlite3.connect(str(db_path))
        cur = con.cursor()
        tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for t in tables:
            if "pmc" in t.lower() or "counter" in t.lower():
                cols = [r[1] for r in cur.execute(f"PRAGMA table_info({t})")]
                if "name" in cols and "value" in cols:
                    for name, val in cur.execute(f"SELECT name, AVG(value) FROM {t} GROUP BY name"):
                        if name in PMC_COUNTERS:
                            pmcs[name] = round(float(val), 2)
        con.close()
    except Exception:
        pass
    return pmcs


def _resident_rpc(sock_path: str, req: Dict[str, Any], timeout: float = 240.0) -> Dict[str, Any]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as c:
        c.settimeout(timeout)
        c.connect(sock_path)
        c.sendall((json.dumps(req, separators=(",", ":")) + "\n").encode("utf-8"))
        buf = bytearray()
        while b"\n" not in buf:
            ch = c.recv(65536)
            if not ch:
                break
            buf.extend(ch)
    if not buf:
        return {"ok": False, "error": "empty resident bench response"}
    try:
        return json.loads(bytes(buf).split(b"\n", 1)[0].decode("utf-8"))
    except Exception as exc:
        return {"ok": False, "error": f"invalid resident JSON: {exc}"}


class Evaluator:
    def __init__(self, args: argparse.Namespace, work_dir: Path):
        self.args = args
        self.work_dir = work_dir
        self.cards = [int(c.strip()) for c in args.cards.split(",") if c.strip()] or [0]

    # ---- mock (offline, zero GPU) ----
    def mock_eval(self, cand: Dict[str, Any]) -> Dict[str, Any]:
        try:
            src = Path(cand["hip"]).read_text(errors="ignore")
        except Exception:
            src = ""
        n = _template_unroll(src)
        h = sum(src.encode()) % 100
        us = round(max(1.0, 61.0 - 3.0 * n - (h % 7) * 0.1), 2)
        gbs = round(610.0 + 18.0 * n + (h % 23), 1)
        cand["us"] = us
        cand["gbs"] = gbs
        cand["speedup"] = round(60.0 / us, 3)
        cand["parity"] = "mock_exact"
        cand["eval_source"] = "mock"
        return cand

    def mock_pmc(self, cand: Dict[str, Any]) -> Dict[str, float]:
        h = sum(str(cand.get("hip", "")).encode()) % 997
        return {
            "SQ_WAVES": 240 + h % 120,
            "SQ_LDS_BANK_CONFLICT": h % 5000,
            "TCC_HIT": 400 + h % 300,
            "TCC_MISS": 120 + h % 80,
            "_mock": True,
        }

    # ---- live evaluation ----
    def eval_resident(self, cand: Dict[str, Any], pmc: bool = False) -> Dict[str, Any]:
        sock = self.args.resident_sock
        if not sock or not Path(sock).exists():
            cand["us"] = None
            cand["eval_source"] = "no_resident_socket"
            cand["eval_error"] = f"socket missing: {sock}"
            return cand
        req = {
            "cmd": "eval",
            "hsaco": cand.get("hsaco", ""),
            "kernel": guess_kernel_name(Path(cand["hip"]), Path(cand.get("hsaco", ""))),
            "grid_x": self.args.grid_x,
            "wg_x": self.args.wg_x,
            "lds": 0,
            "shape": self.args.shape,
            "iters": self.args.iters,
            "warmup": self.args.warmup,
        }
        if pmc:
            req["top_survivor_pmc"] = True
            req["pmc"] = True
        try:
            resp = _resident_rpc(sock, req, timeout=self.args.io_timeout)
        except Exception as exc:
            cand["us"] = None
            cand["eval_source"] = "resident_sock"
            cand["eval_error"] = str(exc)
            return cand
        if not resp.get("ok", False):
            cand["eval_source"] = "resident_sock"
            cand["eval_error"] = str(resp.get("error", resp.get("stage", "eval failed")))
            return cand
        us = resp.get("us")
        if us is None:
            us = (resp.get("metrics") or {}).get("us")
        gbs = resp.get("gbs")
        if gbs is None:
            gbs = (resp.get("metrics") or {}).get("gbs")
        cand["us"] = float(us) if us is not None else None
        cand["gbs"] = float(gbs) if gbs is not None else None
        if resp.get("max_abs_err") is not None:
            cand["max_abs_err"] = resp.get("max_abs_err")
        cand["eval_source"] = "resident_sock"
        cand.pop("eval_error", None)
        if pmc:
            pm = resp.get("pmcs") or resp.get("pmc") or {}
            if isinstance(pm, dict) and pm:
                cand["pmcs"] = pm
        return cand

    def eval_bench_bin(self, cand: Dict[str, Any], card: int) -> Dict[str, Any]:
        bench = self.args.bench_bin
        if not bench or not Path(bench).exists():
            cand["us"] = None
            cand["eval_source"] = "bench_bin"
            cand["eval_error"] = f"bench_bin missing: {bench}"
            return cand
        hsaco = cand.get("hsaco", "")
        args_str = self.args.bench_args.replace("{hsaco}", str(hsaco)).replace("{id}", cand["id"])
        cmd = ["gpuq", "run", "--cards", str(card), "--max-sec", "90", "--", bench] + shlex.split(args_str)
        env = dict(os.environ, HOME="$HOME", VJ_ALLOW_GPU="1")
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=110, env=env)
            out = p.stdout + "\n" + p.stderr
            us, gbs, sp, par = _parse_us_gbs(out)
            if p.returncode != 0 or us is None:
                cand["us"] = us
                cand["eval_source"] = f"bench_bin:card{card}"
                cand["eval_error"] = _latest_error_line(out)
            else:
                cand["us"] = us
                cand["gbs"] = gbs
                if sp is not None:
                    cand["speedup"] = sp
                if par is not None:
                    cand["parity"] = par
                cand["eval_source"] = f"bench_bin:card{card}"
                cand.pop("eval_error", None)
        except Exception as exc:
            cand["us"] = None
            cand["eval_source"] = f"bench_bin:card{card}"
            cand["eval_error"] = str(exc)
        return cand

    def run_autotune(self, cand: Dict[str, Any], gen_dir: Path) -> Dict[str, Any]:
        grid = self.args.grid_json
        if not grid or not AUTOTUNE.exists():
            return cand
        tune_dir = gen_dir / f"tune_{cand['id']}"
        tune_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(AUTOTUNE),
            "--src",
            str(cand["hip"]),
            "--grid",
            str(grid),
            "--work-dir",
            str(tune_dir),
            "--max-vgpr",
            str(self.args.max_vgpr),
            "--cards",
            ",".join(str(c) for c in self.cards),
        ]
        if self.args.bench_bin and not self.args.offline_test:
            cmd += ["--bench-bin", str(self.args.bench_bin), "--bench-args", self.args.bench_args]
        else:
            cmd += ["--offline-only"]
        env = dict(os.environ, HOME="$HOME", VJ_ALLOW_GPU="0")
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=240, env=env)
        except Exception as exc:
            cand["autotune_error"] = str(exc)
            return cand
        res_file = tune_dir / "autotune_results.json"
        if p.returncode != 0 or not res_file.exists():
            cand["autotune_error"] = _latest_error_line(p.stdout + "\n" + p.stderr)
            return cand
        try:
            data = json.loads(res_file.read_text())
            survivors = data.get("survivors") or []
            if survivors:
                best = survivors[0]
                cand["autotune_best"] = {
                    "id": best.get("id"),
                    "macros": best.get("macros"),
                    "vgpr": best.get("vgpr"),
                    "lds": best.get("lds"),
                    "x4_per_wait": best.get("x4_per_wait"),
                    "us": best.get("us"),
                    "gbs": best.get("gbs"),
                }
                if best.get("hsaco") and Path(best["hsaco"]).exists():
                    tuned = tune_dir / "best.hsaco"
                    if Path(best["hsaco"]).resolve() != tuned.resolve():
                        shutil.copy2(best["hsaco"], tuned)
                    cand["hsaco"] = str(tuned)
                for k in ("vgpr", "lds", "x4_per_wait"):
                    if best.get(k) is not None:
                        cand[k] = best[k]
                if best.get("us") is not None:
                    cand["us"] = best.get("us")
                if best.get("gbs") is not None:
                    cand["gbs"] = best.get("gbs")
                if cand.get("hsaco"):
                    cand["isa_excerpt"] = extract_hot_loop_isa(Path(cand["hsaco"]))
        except Exception as exc:
            cand["autotune_error"] = f"parse error: {exc}"
        return cand

    def eval_candidate(self, cand: Dict[str, Any], gen_dir: Path) -> Dict[str, Any]:
        if self.args.offline_test:
            return self.mock_eval(cand)
        cand = self.run_autotune(cand, gen_dir)
        if self.args.resident_sock:
            return self.eval_resident(cand, pmc=False)
        if self.args.bench_bin:
            return self.eval_bench_bin(cand, card=self.cards[hash(cand["id"]) % len(self.cards)])
        # No GPU evaluator configured: rank statically only.
        cand["us"] = None
        cand["eval_source"] = "static_only"
        return cand

    def pmc_top2(self, top2: List[Dict[str, Any]], gen: int, gen_dir: Path) -> None:
        """PMCs ONLY for top-2 survivors of this generation (never every mutant)."""
        if self.args.offline_test:
            for c in top2:
                c["pmcs"] = self.mock_pmc(c)
                c["pmc_source"] = "mock"
            return
        if self.args.resident_sock:
            for c in top2:
                c = self.eval_resident(c, pmc=True)
                if c.get("pmcs"):
                    c["pmc_source"] = "rocprofv3:resident_benchd"
                else:
                    c["pmc_source"] = "resident_benchd_no_pmc"
            return
        if not self.args.bench_bin:
            return
        for idx, c in enumerate(top2):
            card = self.cards[idx % len(self.cards)]
            tmpdir = gen_dir / f"pmc_{c['id']}"
            if tmpdir.exists():
                shutil.rmtree(tmpdir, ignore_errors=True)
            tmpdir.mkdir(parents=True, exist_ok=True)
            args_str = self.args.bench_args.replace("{hsaco}", str(c.get("hsaco", ""))).replace("{id}", c["id"])
            cmd = [
                "gpuq",
                "run",
                "--cards",
                str(card),
                "--max-sec",
                "45",
                "--",
                "rocprofv3",
                "--pmc",
                *PMC_COUNTERS,
                "--output-format",
                "rocpd",
                "-d",
                str(tmpdir),
                "-o",
                "pmc",
                "--",
                str(self.args.bench_bin),
            ] + shlex.split(args_str)
            env = dict(os.environ, HOME="$HOME", VJ_ALLOW_GPU="1")
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=70, env=env)
                dbs = list(tmpdir.glob("*_results.db"))
                pmcs = _parse_rocpd_pmcs(dbs[0]) if dbs else {}
                if pmcs:
                    c["pmcs"] = pmcs
                    c["pmc_source"] = f"rocprofv3:card{card}"
                else:
                    c["pmc_source"] = f"rocprofv3_no_data:rc{p.returncode}"
            except Exception as exc:
                c["pmc_source"] = f"rocprofv3_error:{exc}"


# --------------------------------------------------------------------- ranking
def rank_key(c: Dict[str, Any]):
    us = c.get("us")
    return (
        us is None,
        float(us) if us is not None else 1e9,
        int(c.get("vgpr", 999)),
        -float(c.get("x4_per_wait", 0.0)),
        int(c.get("text", 10**9)),
    )


def static_key(c: Dict[str, Any]):
    return (
        int(c.get("vgpr", 999)),
        -float(c.get("x4_per_wait", 0.0)),
        int(c.get("lds", 10**9)),
        int(c.get("text", 10**9)),
    )


def better_than(best: Optional[Dict[str, Any]], cand: Dict[str, Any]) -> bool:
    if best is None:
        return True
    b_us, c_us = best.get("us"), cand.get("us")
    if c_us is not None and b_us is not None:
        return float(c_us) < float(b_us)
    if c_us is not None and b_us is None:
        return True
    if c_us is None and b_us is not None:
        return False
    return static_key(cand) < static_key(best)


def save_best(work_dir: Path, best: Dict[str, Any], args: argparse.Namespace, gen: int) -> None:
    if not best or not best.get("hip"):
        return
    shutil.copy2(best["hip"], work_dir / "best.hip")
    if best.get("hsaco") and Path(best["hsaco"]).exists():
        shutil.copy2(best["hsaco"], work_dir / "best.hsaco")
    summary = {
        "id": best.get("id"),
        "generation": best.get("generation", gen),
        "hip": str(work_dir / "best.hip"),
        "hsaco": str(work_dir / "best.hsaco"),
        "vgpr": best.get("vgpr"),
        "sgpr": best.get("sgpr"),
        "lds": best.get("lds"),
        "text": best.get("text"),
        "x4_per_wait": best.get("x4_per_wait"),
        "us": best.get("us"),
        "gbs": best.get("gbs"),
        "speedup": best.get("speedup"),
        "parity": best.get("parity"),
        "max_abs_err": best.get("max_abs_err"),
        "pmcs": best.get("pmcs", {}),
        "pmc_source": best.get("pmc_source"),
        "eval_source": best.get("eval_source"),
        "model": args.model,
        "max_vgpr": args.max_vgpr,
        "offline_test": bool(args.offline_test),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (work_dir / "best_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


# --------------------------------------------------------------------- main loop
def append_ledger(work_dir: Path, entry: Dict[str, Any]) -> None:
    with open(work_dir / "evo_ledger.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")


def run_search(args: argparse.Namespace) -> int:
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    ledger = work_dir / "evo_ledger.jsonl"
    if ledger.exists() and not args.resume_ledger:
        ledger.unlink()

    offline = bool(args.offline_test)
    if offline:
        # Create a deterministic tiny base kernel for the offline self-test.
        base_src = OFFLINE_TEMPLATE
        seed_dir = work_dir / "seed"
        seed_dir.mkdir(parents=True, exist_ok=True)
        base_hip = seed_dir / "offline_base.hip"
        base_hip.write_text(base_src)
    else:
        base_hip = Path(args.base_hip)
        if not base_hip.exists():
            print(f"[evo] ERROR: base hip not found: {base_hip}", file=sys.stderr)
            return 2
        base_src = base_hip.read_text(errors="ignore")
        seed_dir = work_dir / "seed"
        seed_dir.mkdir(parents=True, exist_ok=True)
        seed_copy = seed_dir / "base.hip"
        shutil.copy2(base_hip, seed_copy)
        base_hip = seed_copy

    evaluator = Evaluator(args, work_dir)
    t_start = time.monotonic()

    # Compile + fails-closed gate the seed as the initial incumbent.
    seed_hsaco = seed_dir / "base.hsaco"
    seed_gate = compile_and_gate(base_hip, seed_hsaco, args.max_vgpr)
    seed = {
        "id": "seed",
        "generation": 0,
        "hip": str(base_hip),
        "hsaco": str(seed_hsaco) if seed_gate.get("ok") else "",
        "ok": bool(seed_gate.get("ok")),
        "vgpr": seed_gate.get("vgpr", 0),
        "sgpr": seed_gate.get("sgpr", 0),
        "lds": seed_gate.get("lds", 0),
        "scratch": seed_gate.get("scratch", 0),
        "text": seed_gate.get("text", 0),
        "x4_per_wait": seed_gate.get("x4_per_wait", 0.0),
        "gate_ms": seed_gate.get("total_ms", 0.0),
        "source": base_src,
    }
    if seed_gate.get("ok"):
        seed["isa_excerpt"] = extract_hot_loop_isa(seed_hsaco)
        if offline:
            evaluator.mock_eval(seed)
            # Make the seed a realistic but beatable baseline.
            seed["us"] = max(float(seed["us"]), 58.0)
            seed["eval_source"] = "mock"
            seed["pmcs"] = {}
            seed["pmc_source"] = "none_seed"
        elif args.resident_sock or args.bench_bin:
            # Zero-LLM First: run deterministic autotune_hsaco.py on seed BEFORE Gen 1 LLM mutations
            if args.grid_json:
                seed = evaluator.run_autotune(seed, seed_dir)
            seed = evaluator.eval_candidate(seed, seed_dir)
    else:
        seed["isa_excerpt"] = "(seed failed strict gate)"
        print(f"[evo] WARN seed rejected by strict gate: {seed_gate.get('error')}", file=sys.stderr)

    archives: List[Dict[str, Any]] = [seed] if seed.get("ok") else []
    best: Optional[Dict[str, Any]] = archives[0] if archives else None
    if best:
        save_best(work_dir, best, args, 0)

    all_rejected = 0
    for gen in range(1, args.generations + 1):
        gen_t0 = time.monotonic()
        gen_dir = work_dir / f"gen_{gen:02d}"
        gen_dir.mkdir(parents=True, exist_ok=True)

        # (a) Tiny <=4 KB context prompt from current top-2 only.
        ranked_for_prompt = sorted(archives, key=rank_key)[:2] if archives else []
        prompt = build_context_prompt(
            gen, ranked_for_prompt, GFX906_LAWS,
            max_vgpr=args.max_vgpr,
            sol_floor_us=getattr(args, "sol_floor_us", 0.0),
        )
        prompt_bytes = len(prompt.encode("utf-8"))
        assert prompt_bytes <= PROMPT_MAX_BYTES, f"prompt {prompt_bytes}B > {PROMPT_MAX_BYTES}B"
        (gen_dir / "prompt.txt").write_text(prompt)

        # (b) Spawn K parallel fast LLM mutations (or deterministic offline mock mutator).
        if offline:
            mutants = mock_spawn_mutants(gen, args.pop_size, ranked_for_prompt, gen_dir, base_src)
            mutator = "mock"
        else:
            mutants = spawn_llm_mutants(
                prompt, args.pop_size, args.model, gen_dir, provider_override=args.provider,
                timeout_s=args.llm_timeout,
            )
            mutator = f"pi:{args.model}"

        # (c) Compile + fail-closed strict-gate all K in parallel; discard bad mutants.
        def compile_mutant(m: Dict[str, Any]) -> Dict[str, Any]:
            cid = m["id"]
            rec: Dict[str, Any] = {
                "id": f"g{gen}_{cid}",
                "generation": gen,
                "hip": m["hip"],
                "ok": False,
                "llm_ok": m.get("ok_llm", False),
                "llm_error": m.get("llm_error", ""),
                "llm_ms": m.get("llm_ms", 0.0),
                "mock_note": m.get("mock_note", ""),
            }
            if not m.get("ok_llm", False):
                rec["reject_stage"] = "llm"
                rec["reject_reason"] = m.get("llm_error") or "llm failed"
                return rec
            hsaco = gen_dir / f"{cid}.hsaco"
            gate = compile_and_gate(Path(m["hip"]), hsaco, args.max_vgpr)
            rec.update(
                {
                    "ok": bool(gate.get("ok")),
                    "hsaco": str(hsaco) if gate.get("ok") else "",
                    "vgpr": gate.get("vgpr", 0),
                    "sgpr": gate.get("sgpr", 0),
                    "lds": gate.get("lds", 0),
                    "scratch": gate.get("scratch", 0),
                    "text": gate.get("text", 0),
                    "x4_per_wait": gate.get("x4_per_wait", 0.0),
                    "hazards": gate.get("hazards", 0),
                    "gate_ms": gate.get("total_ms", 0.0),
                    "gate_backend": gate.get("backend", ""),
                }
            )
            if not rec["ok"]:
                rec["reject_stage"] = "strict_gate"
                rec["reject_reason"] = gate.get("error") or "strict gate rejected"
                return rec
            rec["isa_excerpt"] = extract_hot_loop_isa(hsaco)
            return rec

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(mutants))) as ex:
            candidates = list(ex.map(compile_mutant, mutants))

        rejected = [c for c in candidates if not c["ok"]]
        survivors = [c for c in candidates if c["ok"]]
        all_rejected += len(rejected)

        # (d) Evaluate surviving mutants (optional autotune sweep / resident bench / bench bin).
        if survivors:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(len(survivors), max(1, len(evaluator.cards))))) as ex:
                survivors = list(ex.map(lambda c: evaluator.eval_candidate(c, gen_dir), survivors))
        # Sort survivors by timing (if present), else static quality.
        survivors.sort(key=rank_key)

        # (e) PMCs ONLY on top-2 survivors of this generation.
        top2 = survivors[:2]
        if top2:
            evaluator.pmc_top2(top2, gen, gen_dir)

        # Update archive + global best (best considers all valid mutants incl seed).
        for c in survivors:
            archives.append(c)
            if better_than(best, c):
                best = c
        if best:
            save_best(work_dir, best, args, gen)

        # (e2) Optional periodic live 40L swap_one verification (prevents Card-0-to-40L drift).
        live_40l = None
        if (not offline and getattr(args, "hot_socket", "") and getattr(args, "swap_module", "")
                and best and best.get("hsaco") and gen % max(1, getattr(args, "verify_every", 2)) == 0):
            hc = FAST_LAB / "vj_hot_client.py"
            if hc.exists():
                cmd40 = [
                    sys.executable, str(hc), "--socket", args.hot_socket,
                    "--swap-one", args.swap_module, str(best["hsaco"]),
                    "-n", "64", "--sweep", "2", "eval",
                ]
                try:
                    p40 = subprocess.run(cmd40, capture_output=True, text=True, timeout=60)
                    live_40l = json.loads(p40.stdout) if p40.stdout.strip().startswith("{") else {"ok": False, "raw": p40.stderr[-200:]}
                except Exception as exc:
                    live_40l = {"ok": False, "error": str(exc)}

        # (f) Ledger row for every generation.
        gen_ms = round((time.monotonic() - gen_t0) * 1000.0, 1)
        entry = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "generation": gen,
            "offline_test": offline,
            "mutator": mutator,
            "model": args.model,
            "prompt_bytes": prompt_bytes,
            "prompt_max_bytes": PROMPT_MAX_BYTES,
            "pop_size": args.pop_size,
            "max_vgpr": args.max_vgpr,
            "gen_ms": gen_ms,
            "prompt_top_ids": [c["id"] for c in ranked_for_prompt],
            "candidates": candidates,
            "survivors": len(survivors),
            "rejected": len(rejected),
            "top2_pmc": [
                {
                    "id": c["id"],
                    "us": c.get("us"),
                    "gbs": c.get("gbs"),
                    "vgpr": c.get("vgpr"),
                    "lds": c.get("lds"),
                    "x4_per_wait": c.get("x4_per_wait"),
                    "pmcs": c.get("pmcs", {}),
                    "pmc_source": c.get("pmc_source", ""),
                    "diag": diagnose_bottlenecks(c, args.max_vgpr, getattr(args, "sol_floor_us", 0.0)),
                }
                for c in top2
            ],
            "best_id": best.get("id") if best else None,
            "best_us": best.get("us") if best else None,
            "best_gbs": best.get("gbs") if best else None,
            "live_40l": live_40l,
        }
        append_ledger(work_dir, entry)
        print(
            f"[evo] gen {gen}/{args.generations}: prompt={prompt_bytes}B "
            f"survivors={len(survivors)}/{len(candidates)} rejected={len(rejected)} "
            f"top={survivors[0]['id'] if survivors else '-'} us={survivors[0].get('us') if survivors else '-'} "
            f"best={best.get('id') if best else '-'} ({gen_ms}ms)"
        )

    elapsed = round(time.monotonic() - t_start, 2)
    if best:
        save_best(work_dir, best, args, args.generations)
    print(
        f"[evo] DONE generations={args.generations} total_rejected={all_rejected} "
        f"best={best.get('id') if best else 'NONE'} us={best.get('us') if best else None} "
        f"elapsed={elapsed}s work_dir={work_dir}"
    )
    if best is None:
        return 1
    return 0


# ------------------------------------------------------------------ offline test
def offline_self_test() -> int:
    """Zero-GPU 2-generation mock-mutator + REAL compile/strict-gate loop (<5 s)."""
    t0 = time.monotonic()
    # Enforce zero GPU touch for this process and all children.
    os.environ["VJ_ALLOW_GPU"] = "0"
    os.environ["HOME"] = "$HOME"
    tmp = Path(tempfile.mkdtemp(prefix="vj_evo_offline_", dir=str(FAST_LAB)))
    try:
        args = argparse.Namespace(
            base_hip="",
            work_dir=str(tmp),
            generations=2,
            pop_size=2,
            max_vgpr=40,
            grid_json="",
            bench_bin="",
            resident_sock="",
            model="opencode-go/deepseek-v4.1-flash",
            offline_test=True,
            provider="opencode-go",
            llm_timeout=30,
            bench_args="{hsaco}",
            cards="0",
            grid_x=240,
            wg_x=256,
            shape="vec",
            iters=50,
            warmup=5,
            io_timeout=30.0,
            resume_ledger=False,
            hot_socket="",
            swap_module="",
            verify_every=2,
            sol_floor_us=0.0,
            allow_deep_search=False,
        )
        rc = run_search(args)
        assert rc == 0, f"offline search returned rc={rc}"

        # Verify ledger has 2 rows and one illegal mutant was rejected.
        ledger_path = tmp / "evo_ledger.jsonl"
        assert ledger_path.exists(), "missing evo_ledger.jsonl"
        rows = [json.loads(ln) for ln in ledger_path.read_text().splitlines() if ln.strip()]
        assert len(rows) == 2, f"expected 2 ledger rows, got {len(rows)}"
        rejected = []
        for r in rows:
            assert r["prompt_bytes"] <= 4096, f"prompt too large: {r['prompt_bytes']}"
            for c in r["candidates"]:
                if not c["ok"]:
                    rejected.append(c)
            assert len(r["top2_pmc"]) <= 2, "PMCs were run on more than top-2 survivors"
            assert len(r["top2_pmc"]) >= 1, "expected at least one top survivor PMC row"
        assert len(rejected) >= 1, "intentionally illegal mutant was NOT rejected"
        assert any("BANNED" in (c.get("reject_reason", "") + c.get("llm_error", "")) or "strict_gate" == c.get("reject_stage") for c in rejected), \
            f"illegal mutant did not fail at strict_gate: {rejected}"
        # Verify prompt files are <= 4 KB and contain ISA + laws + 2 top hip excerpts in gen2.
        prompts = [p.read_text() for p in sorted(tmp.glob("gen_*/prompt.txt"))]
        assert len(prompts) == 2
        for p in prompts:
            assert len(p.encode()) <= 4096
            assert "GFX906_LAWS" in p and "HOT-LOOP ISA" in p and "HIP (" in p and "DIAG[" in p
        assert "TOP2" in prompts[1], "generation 2 prompt did not include top-2 kernels"

        # Verify best artifacts.
        for name in ("best.hip", "best.hsaco", "best_summary.json"):
            assert (tmp / name).exists() and (tmp / name).stat().st_size > 0, f"missing {name}"
        bs = json.loads((tmp / "best_summary.json").read_text())
        assert bs["offline_test"] is True and bs["vgpr"] <= 40
        assert bs["us"] is not None, "missing mock timing score"
        elapsed = round(time.monotonic() - t0, 2)
        assert elapsed < 5.0, f"offline test took {elapsed}s (limit 5s)"
        print(
            f"[vj_evo_search --offline-test] PASS in {elapsed}s: 2 generations, "
            f"prompt<=4KB, {len(rejected)} illegal mutant rejected by strict gate, "
            f"mock us={bs['us']} GB/s={bs['gbs']}, ledger={ledger_path.name}"
        )
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Closed-loop evolutionary gfx906 .hip kernel optimizer")
    ap.add_argument("--base-hip", default="", help="seed .hip kernel")
    ap.add_argument("--work-dir", default=str(FAST_LAB / "evo_work"), help="output/work directory")
    ap.add_argument("--generations", type=int, default=3)
    ap.add_argument("--pop-size", type=int, default=4)
    ap.add_argument("--max-vgpr", type=int, default=40)
    ap.add_argument("--grid-json", default="", help="optional autotune macro grid (path or inline JSON)")
    ap.add_argument("--bench-bin", default="", help="standalone bench binary (evaluated via gpuq cards 0/1/2)")
    ap.add_argument("--resident-sock", default="", help="resident_benchd Unix socket")
    ap.add_argument("--model", default="opencode-go/deepseek-v4.1-flash")
    ap.add_argument("--provider", default="", help="optional pi provider override")
    ap.add_argument("--offline-test", action="store_true", help="zero-GPU 2-generation self test (<5s)")
    ap.add_argument("--bench-args", default="{hsaco}", help="bench argv template ({hsaco},{id})")
    ap.add_argument("--cards", default="0,1,2", help="comma-separated cards for bench/PMC")
    ap.add_argument("--grid-x", type=int, default=240)
    ap.add_argument("--wg-x", type=int, default=256)
    ap.add_argument("--shape", default="vec")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--io-timeout", type=float, default=240.0)
    ap.add_argument("--llm-timeout", type=int, default=180)
    ap.add_argument("--resume-ledger", action="store_true", help="append to existing evo_ledger.jsonl")
    ap.add_argument("--hot-socket", default="", help="optional live 40L --serve-socket path for periodic swap_one verification")
    ap.add_argument("--swap-module", default="", help="module name for --hot-socket swap_one verification")
    ap.add_argument("--verify-every", type=int, default=2, help="run live 40L swap_one every N generations (default 2)")
    ap.add_argument("--sol-floor-us", type=float, default=0.0, help="physical SOL floor in us (triggers SOL_PLAUSIBILITY_ALARM if beaten)")
    ap.add_argument("--allow-deep-search", action="store_true", help="override KernelBlaster saturation cap (width<=8, depth<=4)")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.offline_test:
        return offline_self_test()
    if not args.base_hip:
        ap.error("--base-hip is required (or use --offline-test)")
    if not args.allow_deep_search:
        if args.pop_size > 8:
            print(f"[evo] clamping pop_size {args.pop_size} -> 8 (KernelBlaster saturation cap; pass --allow-deep-search to override)", file=sys.stderr)
            args.pop_size = 8
        if args.generations > 4:
            print(f"[evo] clamping generations {args.generations} -> 4 (KernelBlaster saturation cap; pass --allow-deep-search to override)", file=sys.stderr)
            args.generations = 4
    return run_search(args)


if __name__ == "__main__":
    sys.exit(main())
