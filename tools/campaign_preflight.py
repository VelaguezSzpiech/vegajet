#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only (<2 s) static preflight validator for VegaJet campaign step files and commands.

Catches all 12 harness defect classes before touching gpuq or any device node:
  1.  MALFORMED_COMMAND           Empty command or broken shell quoting
  2.  BINARY_MISSING              Target binary/script missing or not executable
  3.  INVALID_QUEUE_ARGS          Invalid rig_queue.sh flags, cards, priority, or timeout
  4.  CARDS_TP_MISMATCH           Allocated --cards count does not match --tp
  5.  TP1_MULTICARD_MODEL         TP=1 used with a multi-card model or multi-card allocation
  6.  UNKNOWN_FLAG                Flag unrecognized by target binary/subcommand
  7.  POSITIONAL_ARG_ERROR        Missing/extra positional args or flag missing its value
  8.  MISSING_COMPANION_FILE      Referenced companion file (--manifest, SHA256SUMS, --hw-profile, etc.) missing
  9.  MISSING_LLVM_TOOL           Required LLVM tool (clang, lld, llvm-objdump) missing for HSACO/audit steps
  10. VRAM_OOM_RISK               Context length (--ctx) + TP exceeds conservative per-card VRAM budget
  11. DUPLICATE_OUTPUT_PATH       Multiple steps write to the same output path
  12. BROKEN_ARTIFACT_DEPENDENCY  Consumer step references an unproduced or later-produced artifact

Usage:
  tools/campaign_preflight.py <steps_file> [--json] [--json-out report.json] [--relaxed]
  tools/campaign_preflight.py --cmd "..." [--cmd "..."] [--json]
  tools/campaign_preflight.py --self-test
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent

# Conservative VRAM model constants (aligned with tools/vj_tp3_preflight.py)
DEFAULT_VRAM_GIB = 32.0
ARENA_CAP_GIB = 30.5
WORKSPACE_GIB = 1.5
DEFAULT_HEADROOM_MB = 256.0
DEFAULT_CONSERVATIVE_BASE_GIB = 27.5
DEFAULT_KV_MB_PER_1K = 384.0
DEFAULT_RIG_CARDS = 3

# Defect class codes
D_MALFORMED_COMMAND = "MALFORMED_COMMAND"
D_BINARY_MISSING = "BINARY_MISSING"
D_INVALID_QUEUE_ARGS = "INVALID_QUEUE_ARGS"
D_CARDS_TP_MISMATCH = "CARDS_TP_MISMATCH"
D_TP1_MULTICARD_MODEL = "TP1_MULTICARD_MODEL"
D_UNKNOWN_FLAG = "UNKNOWN_FLAG"
D_POSITIONAL_ARG_ERROR = "POSITIONAL_ARG_ERROR"
D_MISSING_COMPANION_FILE = "MISSING_COMPANION_FILE"
D_MISSING_LLVM_TOOL = "MISSING_LLVM_TOOL"
D_VRAM_OOM_RISK = "VRAM_OOM_RISK"
D_DUPLICATE_OUTPUT_PATH = "DUPLICATE_OUTPUT_PATH"
D_BROKEN_ARTIFACT_DEPENDENCY = "BROKEN_ARTIFACT_DEPENDENCY"

ALL_DEFECT_CLASSES = (
    D_MALFORMED_COMMAND,
    D_BINARY_MISSING,
    D_INVALID_QUEUE_ARGS,
    D_CARDS_TP_MISMATCH,
    D_TP1_MULTICARD_MODEL,
    D_UNKNOWN_FLAG,
    D_POSITIONAL_ARG_ERROR,
    D_MISSING_COMPANION_FILE,
    D_MISSING_LLVM_TOOL,
    D_VRAM_OOM_RISK,
    D_DUPLICATE_OUTPUT_PATH,
    D_BROKEN_ARTIFACT_DEPENDENCY,
)

# Sources whose argv loops define the real flags of a vegajet subcommand. The hand-written tables below are a floor;
# _source_flags() adds every `a == "--flag"` the parser accepts, so a real but unlisted flag (e.g. bench
# --spec-force-reject, 2026-12-01) is never reported as UNKNOWN_FLAG. A flag whose branch calls next() or
# reads argv[++i] takes a value; any other branch is boolean.
VEGAJET_FLAG_SOURCES: Dict[str, str] = {"bench": "cli/bench.cpp", "serve": "cli/serve_cmd.cpp"}
_FLAG_BRANCH = re.compile(r'a\s*==\s*"(-{1,2}[A-Za-z0-9][A-Za-z0-9-]*)"')


def _source_flags(base_dir: Path, subcmd: str) -> Tuple[Set[str], Set[str]]:
    """(value_flags, bool_flags) parsed from the subcommand's C++ argv loop; empty if the source is absent."""
    rel = VEGAJET_FLAG_SOURCES.get(subcmd)
    if not rel:
        return set(), set()
    try:
        text = (base_dir / rel).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return set(), set()
    values: Set[str] = set()
    bools: Set[str] = set()
    for line in text.splitlines():
        flags = _FLAG_BRANCH.findall(line)
        if not flags:
            continue
        # The branch body is on the same line in these parsers; next()/argv[++i] means the flag takes a value.
        takes_value = ("next()" in line) or ("argv[++i]" in line) or ("need_value" in line)
        (values if takes_value else bools).update(flags)
    return values, bools - values


# Flags that take a following value vs boolean flags for known binaries/subcommands.
# Schema entry: {"value_flags": set, "bool_flags": set, "min_pos": int, "max_pos": Optional[int], "gpu": bool}
VEGAJET_SUBCOMMANDS: Dict[str, Dict[str, Any]] = {
    "bench": {
        "value_flags": {
            "--tp", "--ctx", "--context", "-c", "--n-predict", "-n", "--prompt", "-p",
            "--json-out", "--dump-tokens", "--dump-logits", "--mask", "--gpu", "--cards",
            "--threads", "-t", "--batch", "-b", "--seed", "--temp", "--warmup", "--runs",
            "--iters", "--kv-quant", "--hw-profile", "--out", "-o",
        },
        "bool_flags": {"--json", "--no-mmap", "--mlock", "--verbose", "-v", "--help", "-h", "--version"},
        "min_pos": 1,
        "max_pos": 1,
        "gpu": True,
    },
    "serve": {
        "value_flags": {
            "--tp", "--ctx", "--context", "-c", "--gpu", "--mask", "--cards", "--port",
            "--host", "--listen", "--max-queue", "--threads", "-t", "--batch", "-b",
            "--hw-profile", "--api-key",
        },
        "bool_flags": {"--no-mmap", "--mlock", "--verbose", "-v", "--help", "-h"},
        "min_pos": 1,
        "max_pos": 1,
        "gpu": True,
    },
    "doctor": {
        "value_flags": {"--hw-profile", "--json-out", "--out", "-o"},
        "bool_flags": {"--json", "--bench", "--fix", "--verbose", "-v", "--help", "-h"},
        "min_pos": 0,
        "max_pos": 0,
        "gpu": True,
    },
    "run": {
        "value_flags": {
            "--tp", "--ctx", "--context", "-c", "--n-predict", "-n", "--prompt", "-p",
            "--gpu", "--mask", "--cards", "--temp", "--seed", "--hw-profile",
        },
        "bool_flags": {"--verbose", "-v", "--help", "-h"},
        "min_pos": 1,
        "max_pos": 1,
        "gpu": True,
    },
    "info": {
        "value_flags": set(),
        "bool_flags": {"--json", "--help", "-h"},
        "min_pos": 1,
        "max_pos": 1,
        "gpu": False,
    },
}

TOOL_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "golden_capture.py": {
        "value_flags": {
            "--model", "--out", "--date", "--vegajet", "--tp", "--cards", "--priority",
            "--timeout", "--prompt", "--decode-tokens", "--hw-profile",
        },
        "bool_flags": {"--rig", "--dry-run", "--json", "--help", "-h"},
        "min_pos": 0,
        "max_pos": 0,
        "gpu": True,
    },
    "golden_compare.py": {
        "value_flags": {"--baseline", "--candidate", "--manifest", "--out", "--json-out", "--tol", "--kld-max"},
        "bool_flags": {"--json", "--strict", "--help", "-h"},
        "min_pos": 0,
        "max_pos": 2,
        "gpu": False,
    },
    "hsaco_audit.py": {
        "value_flags": {"--manifest", "--objdump", "--llvm-objdump", "--out", "--json-out", "--arch", "--hsaco"},
        "bool_flags": {"--json", "--strict", "--help", "-h"},
        "min_pos": 0,
        "max_pos": None,
        "gpu": False,
        "llvm": True,
    },
    "hsaco_manifest.py": {
        "value_flags": {"--out", "--manifest", "--dir", "--arch", "--json-out"},
        "bool_flags": {"--json", "--help", "-h"},
        "min_pos": 0,
        "max_pos": None,
        "gpu": False,
        "llvm": True,
    },
    "gguf_slice.py": {
        "value_flags": {"--layers", "--inspect", "--create-synthetic", "--alignment", "--arch"},
        "bool_flags": {"--json", "--self-test", "--help", "-h"},
        "min_pos": 0,
        "max_pos": 2,
        "gpu": False,
    },
    "swarm_router.py": {
        "value_flags": {"--listen", "--worker", "--max-queue", "--affinity-wait"},
        "bool_flags": {"--help", "-h"},
        "min_pos": 0,
        "max_pos": 0,
        "gpu": False,
    },
    "vj_tp3_preflight.py": {
        "subcommands": {
            "profile": {"value_flags": set(), "bool_flags": {"--help", "-h"}, "min_pos": 1, "max_pos": None},
            "plan": {
                "value_flags": {"--profile", "--shares", "--vram-gib", "--ctx", "--reserve-gib", "--row-unit", "--overhead-gib"},
                "bool_flags": {"--json", "--help", "-h"},
                "min_pos": 0,
                "max_pos": 0,
            },
            "swarm-manifest": {
                "value_flags": {"--gpus", "--base-port", "--router-port"},
                "bool_flags": {"--help", "-h"},
                "min_pos": 0,
                "max_pos": 0,
            },
            "validate-swarm": {
                "value_flags": {"--router", "--operations", "--profile", "--vram-gib"},
                "bool_flags": {"--json", "--help", "-h"},
                "min_pos": 1,
                "max_pos": 1,
            },
        },
        "gpu": False,
    },
    "bench_compare.py": {
        "value_flags": {"--baseline", "--candidate", "--out", "--json-out", "--manifest"},
        "bool_flags": {"--json", "--help", "-h"},
        "min_pos": 0,
        "max_pos": 2,
        "gpu": False,
    },
    "token_compare.py": {
        "value_flags": {"--baseline", "--candidate", "--out", "--json-out"},
        "bool_flags": {"--json", "--help", "-h"},
        "min_pos": 0,
        "max_pos": 2,
        "gpu": False,
    },
    "scorecard.py": {
        "value_flags": {"--out", "--json-out", "--manifest", "--dir", "--baseline"},
        "bool_flags": {"--json", "--help", "-h"},
        "min_pos": 0,
        "max_pos": None,
        "gpu": False,
    },
}

RIG_QUEUE_VALUE_FLAGS = frozenset({"--cards", "--priority", "--timeout", "--label"})
RIG_QUEUE_BOOL_FLAGS = frozenset({"--rig"})

OUTPUT_VALUE_FLAGS = frozenset({"--json-out", "--out", "-o", "--dump-tokens", "--dump-logits", "--output"})
COMPANION_INPUT_FLAGS = frozenset({
    "--manifest", "--hw-profile", "--profile", "--router", "--operations",
    "--baseline", "--candidate", "--hsaco", "--inspect",
})
ARTIFACT_EXTENSIONS = frozenset({".json", ".vjlg", ".tokens", ".hsaco", ".sha256", ".jsonl"})
COMPANION_BASENAMES = frozenset({"SHA256SUMS", "manifest.json", "hw_profile.json", "hw_profile.sanitized.json"})

INTERPRETERS = frozenset({"python", "python3", "bash", "sh", "env"})
QUEUE_WRAPPERS = frozenset({"rig_queue.sh", "gpuq"})
LLVM_TRIGGER_NAMES = frozenset({"hsaco_audit.py", "hsaco_manifest.py", "hsaco_gate", "vj_isa_scan"})

# Minimal GGUF header reader (for fast VRAM estimation when a model file exists on disk)
_GGUF_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_GGML_BLOCKS = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144),
    13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74),
    18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
    23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
    29: (256, 56), 30: (1, 2), 34: (256, 54), 35: (256, 66), 39: (32, 17),
    40: (64, 36), 41: (128, 18), 42: (64, 18), 43: (1, 1),
}


def _quick_gguf_vram_info(path: Path) -> Optional[Dict[str, Any]]:
    """Read GGUF header only (<5 ms) to extract total weight bytes and KV dims."""
    try:
        with open(path, "rb") as fh:
            if fh.read(4) != b"GGUF":
                return None
            ver = struct.unpack("<I", fh.read(4))[0]
            if ver not in (2, 3):
                return None
            n_t, n_kv = struct.unpack("<QQ", fh.read(16))

            def rd_str() -> str:
                n = struct.unpack("<Q", fh.read(8))[0]
                return fh.read(n).decode("utf-8", "replace")

            def skip_or_rd(vt: int, keep: bool) -> Any:
                if vt in _GGUF_SCALAR:
                    fmt = _GGUF_SCALAR[vt]
                    return struct.unpack("<" + fmt, fh.read(struct.calcsize("<" + fmt)))[0]
                if vt == 8:
                    return rd_str()
                if vt == 9:
                    et, cnt = struct.unpack("<IQ", fh.read(12))
                    if et in _GGUF_SCALAR and not keep:
                        fh.seek(cnt * struct.calcsize("<" + _GGUF_SCALAR[et]), os.SEEK_CUR)
                        return cnt
                    vals = [skip_or_rd(et, keep) for _ in range(cnt)]
                    return vals if keep else cnt
                raise ValueError("bad vt")

            meta: Dict[str, Any] = {}
            for _ in range(n_kv):
                k = rd_str()
                vt = struct.unpack("<I", fh.read(4))[0]
                keep = not k.startswith("tokenizer.")
                meta[k] = skip_or_rd(vt, keep)

            total_bytes = 0
            attn_layers = set()
            for _ in range(n_t):
                name = rd_str()
                nd = struct.unpack("<I", fh.read(4))[0]
                dims = struct.unpack("<%dQ" % nd, fh.read(8 * nd)) if nd else ()
                tt, _off = struct.unpack("<IQ", fh.read(12))
                if tt in _GGML_BLOCKS:
                    be, bb = _GGML_BLOCKS[tt]
                    ne = 1
                    for d in dims:
                        ne *= d
                    total_bytes += (ne // be) * bb
                m = re.match(r"blk\.(\d+)\.attn_k\.weight", name)
                if m:
                    attn_layers.add(int(m.group(1)))

            arch = meta.get("general.architecture", "")
            n_layer = int(meta.get("%s.block_count" % arch, 0) or 0)
            n_kv_heads = meta.get("%s.attention.head_count_kv" % arch, 0)
            if isinstance(n_kv_heads, list):
                n_kv_heads = max(n_kv_heads) if n_kv_heads else 0
            head_dim = int(meta.get("%s.attention.key_length" % arch, 0) or 0)
            if not head_dim:
                emb = int(meta.get("%s.embedding_length" % arch, 0) or 0)
                nh = meta.get("%s.attention.head_count" % arch, 0)
                if isinstance(nh, list):
                    nh = max(nh) if nh else 0
                if emb and nh:
                    head_dim = emb // int(nh)
            return {
                "weight_bytes": total_bytes,
                "n_layer": n_layer,
                "attn_layers": len(attn_layers) or n_layer,
                "n_head_kv": int(n_kv_heads or 0),
                "head_dim": int(head_dim or 0),
            }
    except (OSError, struct.error, ValueError, ZeroDivisionError):
        return None


def _norm_path(p: str, base_dir: Path) -> str:
    expanded = os.path.expanduser(p)
    path = Path(expanded)
    if not path.is_absolute():
        path = base_dir / path
    return os.path.normpath(str(path))


def _resolve_existing(p: str, base_dir: Path) -> Optional[Path]:
    expanded = os.path.expanduser(p)
    path = Path(expanded)
    if path.is_absolute():
        return path if path.exists() else None
    cand = base_dir / path
    if cand.exists():
        return cand
    cand2 = Path.cwd() / path
    if cand2.exists():
        return cand2
    return None


def _parse_cards_spec(spec: str, rig_cards: int) -> Tuple[Optional[List[int]], Optional[str]]:
    if not spec.strip():
        return None, "empty --cards specification"
    parts = spec.split(",")
    cards: List[int] = []
    seen: Set[int] = set()
    for part in parts:
        p = part.strip()
        if not re.fullmatch(r"\d+", p):
            return None, "invalid card id %r in --cards %r" % (p, spec)
        cid = int(p)
        if cid < 0 or cid >= rig_cards:
            return None, "card id %d out of range [0, %d)" % (cid, rig_cards)
        if cid in seen:
            return None, "duplicate card id %d in --cards %r" % (cid, spec)
        seen.add(cid)
        cards.append(cid)
    return cards, None


_SHELL_CONTROL = ("&&", "||", ";", "|")
_SETUP_COMMANDS = ("cd", "pushd", "mkdir", "export", "set", ":", "true")


def _primary_command(tokens: List[str]) -> List[str]:
    """The command a gpuq steps line exists to run.

    gpuq --file steps are shell lines (`cd repo && vegajet bench ... > log 2>&1 || echo "x rc=$?"`). Split on the
    control operators, skip leading setup commands (cd, mkdir, export, ...) and ignore everything after the first
    real command: what follows `||` or `;` is a fallback or report, not the job being validated.
    """
    segments: List[List[str]] = [[]]
    for t in tokens:
        if t in _SHELL_CONTROL:
            segments.append([])
        else:
            segments[-1].append(t)
    for seg in segments:
        if seg and seg[0] not in _SETUP_COMMANDS:
            return seg
    # Only setup commands (e.g. a lone `mkdir -p dir`): validate the last one as-is.
    real = [s for s in segments if s]
    return real[-1] if real else []


def load_steps_from_file(path: str) -> List[Dict[str, Any]]:
    """Load campaign steps from a JSON file or newline-delimited command file."""
    text = Path(path).read_text(encoding="utf-8")
    stripped = text.strip()
    if not stripped:
        return []
    if stripped.startswith("[") or stripped.startswith("{"):
        data = json.loads(stripped)
        raw_steps = data["steps"] if isinstance(data, dict) and "steps" in data else data
        if not isinstance(raw_steps, list):
            raise ValueError("JSON campaign file must be a list or an object with a 'steps' list")
        steps: List[Dict[str, Any]] = []
        for idx, item in enumerate(raw_steps, 1):
            if isinstance(item, str):
                steps.append({"id": "step-%d" % idx, "cmd": item})
            elif isinstance(item, dict):
                sid = str(item.get("name") or item.get("id") or ("step-%d" % idx))
                cmd = item.get("cmd", "")
                entry: Dict[str, Any] = {"id": sid, "cmd": cmd}
                for extra in ("model_vram_gib", "depends_on", "inputs", "outputs"):
                    if extra in item:
                        entry[extra] = item[extra]
                steps.append(entry)
            else:
                raise ValueError("unsupported step entry at index %d" % idx)
        return steps

    # Newline-delimited commands with backslash continuation and # comments
    steps = []
    buf = ""
    step_idx = 0
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not buf and (not line or line.startswith("#")):
            continue
        if line.endswith("\\"):
            buf += line[:-1].rstrip() + " "
            continue
        full = (buf + line).strip()
        buf = ""
        if not full or full.startswith("#"):
            continue
        step_idx += 1
        # Optional label prefix like "J1: <cmd>" or "[J1] <cmd>"
        m = re.match(r"^(?:\[([A-Za-z0-9_.-]+)\]|([A-Za-z0-9_.-]+):)\s+(.+)$", full)
        if m:
            sid = m.group(1) or m.group(2)
            cmd_str = m.group(3)
        else:
            sid = "step-%d" % step_idx
            cmd_str = full
        steps.append({"id": sid, "cmd": cmd_str})
    if buf.strip():
        step_idx += 1
        steps.append({"id": "step-%d" % step_idx, "cmd": buf.strip()})
    return steps


def _split_redirections(tokens: List[str]) -> Tuple[List[str], List[str]]:
    """Separate simple shell output redirections ('>', '>>', '1>') from argv tokens."""
    clean: List[str] = []
    redir_outputs: List[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in (">", ">>", "1>", "1>>"):
            if i + 1 < len(tokens):
                redir_outputs.append(tokens[i + 1])
                i += 2
                continue
        if tok in ("2>&1", "1>&2"):
            i += 1
            continue
        if tok.startswith(">") and len(tok) > 1 and not tok.startswith(">>"):
            redir_outputs.append(tok[1:])
            i += 1
            continue
        clean.append(tok)
        i += 1
    return clean, redir_outputs


def _strip_env_assignments(tokens: List[str]) -> Tuple[Dict[str, str], List[str]]:
    env_vars: Dict[str, str] = {}
    i = 0
    while i < len(tokens) and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tokens[i]):
        k, v = tokens[i].split("=", 1)
        env_vars[k] = v
        i += 1
    return env_vars, tokens[i:]


def _check_binary(
    token: str,
    base_dir: Path,
    relaxed: bool,
    step_id: str,
    findings: List[Dict[str, Any]],
) -> Optional[Path]:
    """Verify binary/script exists and is executable (or warn in --relaxed mode)."""
    sev = "warning" if relaxed else "error"
    if "/" in token:
        resolved = _resolve_existing(token, base_dir)
        if resolved is None:
            findings.append({
                "step": step_id,
                "code": D_BINARY_MISSING,
                "severity": sev,
                "detail": "binary or script does not exist: %s" % token,
            })
            return None
        if resolved.is_dir():
            findings.append({
                "step": step_id,
                "code": D_BINARY_MISSING,
                "severity": sev,
                "detail": "target path is a directory, not an executable: %s" % token,
            })
            return None
        if not os.access(str(resolved), os.X_OK):
            findings.append({
                "step": step_id,
                "code": D_BINARY_MISSING,
                "severity": sev,
                "detail": "binary or script is not executable: %s" % token,
            })
        return resolved
    found = shutil.which(token)
    if found is None:
        findings.append({
            "step": step_id,
            "code": D_BINARY_MISSING,
            "severity": sev,
            "detail": "command not found on PATH: %s" % token,
        })
        return None
    return Path(found)


def _parse_flags_and_positionals(
    args: List[str],
    value_flags: Set[str],
    bool_flags: Set[str],
    strict_flags: bool,
    step_id: str,
    target_label: str,
    findings: List[Dict[str, Any]],
) -> Tuple[Dict[str, List[str]], Set[str], List[str]]:
    """Parse argv against known value_flags and bool_flags, recording unknown flags & missing values."""
    values: Dict[str, List[str]] = {}
    present_bools: Set[str] = set()
    positionals: List[str] = []
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--":
            positionals.extend(args[i + 1:])
            break
        if tok.startswith("-") and tok != "-":
            # Handle --flag=value form
            if "=" in tok and tok.startswith("--"):
                flag, val = tok.split("=", 1)
                if flag in value_flags:
                    values.setdefault(flag, []).append(val)
                elif flag in bool_flags:
                    findings.append({
                        "step": step_id,
                        "code": D_UNKNOWN_FLAG,
                        "severity": "error",
                        "detail": "%s: boolean flag %s does not accept a value" % (target_label, flag),
                    })
                elif strict_flags:
                    findings.append({
                        "step": step_id,
                        "code": D_UNKNOWN_FLAG,
                        "severity": "error",
                        "detail": "%s: unrecognized flag %s" % (target_label, flag),
                    })
                else:
                    values.setdefault(flag, []).append(val)
                i += 1
                continue

            if tok in value_flags:
                if i + 1 >= len(args):
                    findings.append({
                        "step": step_id,
                        "code": D_POSITIONAL_ARG_ERROR,
                        "severity": "error",
                        "detail": "%s: flag %s requires a value" % (target_label, tok),
                    })
                    break
                values.setdefault(tok, []).append(args[i + 1])
                i += 2
                continue
            if tok in bool_flags:
                present_bools.add(tok)
                i += 1
                continue
            if strict_flags:
                findings.append({
                    "step": step_id,
                    "code": D_UNKNOWN_FLAG,
                    "severity": "error",
                    "detail": "%s: unrecognized flag %s" % (target_label, tok),
                })
                # Consume following token only if it clearly looks like a flag value (not another flag)
                if i + 1 < len(args) and not args[i + 1].startswith("-"):
                    i += 2
                else:
                    i += 1
                continue
            # Unknown tool: best-effort heuristic
            if i + 1 < len(args) and not args[i + 1].startswith("-"):
                values.setdefault(tok, []).append(args[i + 1])
                i += 2
            else:
                present_bools.add(tok)
                i += 1
            continue
        positionals.append(tok)
        i += 1
    return values, present_bools, positionals


def validate_campaign(
    steps: List[Dict[str, Any]],
    repo_root: Optional[Path] = None,
    relaxed: bool = False,
    vram_gib: float = DEFAULT_VRAM_GIB,
    headroom_mb: float = DEFAULT_HEADROOM_MB,
    rig_cards: int = DEFAULT_RIG_CARDS,
    model_vram_gib: Optional[float] = None,
    kv_mb_per_1k: float = DEFAULT_KV_MB_PER_1K,
    llvm_bin_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate a list of campaign steps statically in <2 s without touching any GPU."""
    t0 = time.monotonic()
    base_dir = (repo_root or REPO_ROOT).resolve()
    findings: List[Dict[str, Any]] = []
    step_summaries: List[Dict[str, Any]] = []

    # Track outputs and inputs across steps for duplicate-output & producer->consumer checks.
    # producer_map: norm_path -> first producing step index (0-based)
    output_owners: Dict[str, List[str]] = {}
    step_outputs_list: List[Set[str]] = []
    step_inputs_list: List[List[Tuple[str, str, str]]] = []  # (norm_path, raw_path, kind: 'companion'|'artifact')
    needs_llvm_steps: List[Tuple[str, Dict[str, str]]] = []

    usable_gib = min(ARENA_CAP_GIB, max(0.0, vram_gib - 1.5))
    usable_mb = usable_gib * 1024.0
    budget_mb = usable_mb - headroom_mb

    for idx, step in enumerate(steps):
        step_id = str(step.get("id") or ("step-%d" % (idx + 1)))
        raw_cmd = step.get("cmd", "")
        step_outs: Set[str] = set()
        step_ins: List[Tuple[str, str, str]] = []
        step_outputs_list.append(step_outs)
        step_inputs_list.append(step_ins)

        # Explicit step metadata outputs/inputs/depends_on if provided
        for out_p in step.get("outputs", []) or []:
            np = _norm_path(str(out_p), base_dir)
            step_outs.add(np)
            output_owners.setdefault(np, []).append(step_id)
        for in_p in (step.get("inputs", []) or []) + (step.get("depends_on", []) or []):
            np = _norm_path(str(in_p), base_dir)
            step_ins.append((np, str(in_p), "artifact"))

        # 1. Tokenize command
        if isinstance(raw_cmd, list):
            tokens = [str(x) for x in raw_cmd]
        elif isinstance(raw_cmd, str):
            if not raw_cmd.strip():
                findings.append({
                    "step": step_id,
                    "code": D_MALFORMED_COMMAND,
                    "severity": "error",
                    "detail": "empty command",
                })
                step_summaries.append({"id": step_id, "ok": False})
                continue
            try:
                tokens = shlex.split(raw_cmd)
            except ValueError as exc:
                findings.append({
                    "step": step_id,
                    "code": D_MALFORMED_COMMAND,
                    "severity": "error",
                    "detail": "shell quoting error: %s" % exc,
                })
                step_summaries.append({"id": step_id, "ok": False})
                continue
        else:
            findings.append({
                "step": step_id,
                "code": D_MALFORMED_COMMAND,
                "severity": "error",
                "detail": "command must be a string or list of strings",
            })
            step_summaries.append({"id": step_id, "ok": False})
            continue

        if not tokens:
            findings.append({
                "step": step_id,
                "code": D_MALFORMED_COMMAND,
                "severity": "error",
                "detail": "empty command after tokenization",
            })
            step_summaries.append({"id": step_id, "ok": False})
            continue

        tokens = _primary_command(tokens)
        if not tokens:
            findings.append({
                "step": step_id,
                "code": D_MALFORMED_COMMAND,
                "severity": "error",
                "detail": "no command left after removing shell control operators",
            })
            step_summaries.append({"id": step_id, "ok": False})
            continue

        tokens, redir_outputs = _split_redirections(tokens)
        for ro in redir_outputs:
            np = _norm_path(ro, base_dir)
            step_outs.add(np)
            output_owners.setdefault(np, []).append(step_id)

        _env_vars, tokens = _strip_env_assignments(tokens)
        if not tokens:
            findings.append({
                "step": step_id,
                "code": D_MALFORMED_COMMAND,
                "severity": "error",
                "detail": "command has only environment assignments and no executable",
            })
            step_summaries.append({"id": step_id, "ok": False})
            continue

        # 2. Unwrap rig_queue.sh / gpuq if present
        allocated_cards: Optional[List[int]] = None
        head_name = os.path.basename(tokens[0])
        if head_name in QUEUE_WRAPPERS:
            _check_binary(tokens[0], base_dir, relaxed, step_id, findings)
            if "--" not in tokens[1:]:
                findings.append({
                    "step": step_id,
                    "code": D_INVALID_QUEUE_ARGS,
                    "severity": "error",
                    "detail": "%s requires '--' before the wrapped command" % head_name,
                })
                step_summaries.append({"id": step_id, "ok": False})
                continue
            sep_idx = tokens.index("--", 1)
            q_args = tokens[1:sep_idx]
            inner_tokens = tokens[sep_idx + 1:]
            if not inner_tokens:
                findings.append({
                    "step": step_id,
                    "code": D_INVALID_QUEUE_ARGS,
                    "severity": "error",
                    "detail": "%s has no command after '--'" % head_name,
                })
                step_summaries.append({"id": step_id, "ok": False})
                continue

            q_vals, q_bools, q_pos = _parse_flags_and_positionals(
                q_args, set(RIG_QUEUE_VALUE_FLAGS), set(RIG_QUEUE_BOOL_FLAGS),
                True, step_id, head_name, findings
            )
            if q_pos:
                findings.append({
                    "step": step_id,
                    "code": D_INVALID_QUEUE_ARGS,
                    "severity": "error",
                    "detail": "%s: unexpected positional args before '--': %s" % (head_name, q_pos),
                })
            has_rig = "--rig" in q_bools
            has_cards = "--cards" in q_vals
            if not has_rig and not has_cards:
                findings.append({
                    "step": step_id,
                    "code": D_INVALID_QUEUE_ARGS,
                    "severity": "error",
                    "detail": "%s requires --cards or --rig" % head_name,
                })
            elif has_rig:
                allocated_cards = list(range(rig_cards))
            elif has_cards:
                cards_list, err = _parse_cards_spec(q_vals["--cards"][-1], rig_cards)
                if err:
                    findings.append({
                        "step": step_id,
                        "code": D_INVALID_QUEUE_ARGS,
                        "severity": "error",
                        "detail": "%s: %s" % (head_name, err),
                    })
                else:
                    allocated_cards = cards_list

            if "--priority" in q_vals:
                pr = q_vals["--priority"][-1]
                if not re.fullmatch(r"[0-4]", pr):
                    findings.append({
                        "step": step_id,
                        "code": D_INVALID_QUEUE_ARGS,
                        "severity": "error",
                        "detail": "%s: --priority must be 0..4, got %r" % (head_name, pr),
                    })
            if "--timeout" in q_vals:
                to_s = q_vals["--timeout"][-1]
                if not re.fullmatch(r"\d+", to_s) or int(to_s) <= 0:
                    findings.append({
                        "step": step_id,
                        "code": D_INVALID_QUEUE_ARGS,
                        "severity": "error",
                        "detail": "%s: --timeout must be a positive integer, got %r" % (head_name, to_s),
                    })
            _env2, tokens = _strip_env_assignments(inner_tokens)
            if not tokens:
                findings.append({
                    "step": step_id,
                    "code": D_MALFORMED_COMMAND,
                    "severity": "error",
                    "detail": "wrapped command has no executable",
                })
                step_summaries.append({"id": step_id, "ok": False})
                continue

        # 3. Unwrap interpreter prefix (python3 / bash / env) to check script & binary
        cmd_tokens = list(tokens)
        exec_tok = cmd_tokens[0]
        exec_base = os.path.basename(exec_tok)
        if exec_base == "env":
            # Strip env and any VAR=val
            _, cmd_tokens = _strip_env_assignments(cmd_tokens[1:])
            if not cmd_tokens:
                findings.append({
                    "step": step_id,
                    "code": D_MALFORMED_COMMAND,
                    "severity": "error",
                    "detail": "env invoked with no command",
                })
                step_summaries.append({"id": step_id, "ok": False})
                continue
            exec_tok = cmd_tokens[0]
            exec_base = os.path.basename(exec_tok)

        if exec_base in ("python", "python3", "bash", "sh") and len(cmd_tokens) >= 2 and not cmd_tokens[1].startswith("-"):
            # Check interpreter exists on PATH, and script exists on disk (executable bit not required when run via interpreter)
            _check_binary(exec_tok, base_dir, relaxed, step_id, findings)
            script_tok = cmd_tokens[1]
            resolved_script = _resolve_existing(script_tok, base_dir)
            if resolved_script is None:
                findings.append({
                    "step": step_id,
                    "code": D_BINARY_MISSING,
                    "severity": "warning" if relaxed else "error",
                    "detail": "script does not exist: %s" % script_tok,
                })
            target_name = os.path.basename(script_tok)
            target_args = cmd_tokens[2:]
        else:
            _check_binary(exec_tok, base_dir, relaxed, step_id, findings)
            target_name = exec_base
            target_args = cmd_tokens[1:]

        # 4. Schema-based flag & positional validation
        schema: Optional[Dict[str, Any]] = None
        target_label = target_name
        subcmd_name: Optional[str] = None
        parse_args = target_args

        if target_name == "vegajet":
            if not target_args or target_args[0].startswith("-"):
                if not any(f in target_args for f in ("--help", "-h", "--version")):
                    findings.append({
                        "step": step_id,
                        "code": D_POSITIONAL_ARG_ERROR,
                        "severity": "error",
                        "detail": "vegajet requires a subcommand (%s)" % ", ".join(sorted(VEGAJET_SUBCOMMANDS)),
                    })
            else:
                subcmd_name = target_args[0]
                if subcmd_name in VEGAJET_SUBCOMMANDS:
                    schema = dict(VEGAJET_SUBCOMMANDS[subcmd_name])
                    src_values, src_bools = _source_flags(base_dir, subcmd_name)
                    if src_values or src_bools:
                        schema["value_flags"] = set(schema["value_flags"]) | src_values
                        schema["bool_flags"] = (set(schema["bool_flags"]) | src_bools) - schema["value_flags"]
                    target_label = "vegajet %s" % subcmd_name
                    parse_args = target_args[1:]
                else:
                    findings.append({
                        "step": step_id,
                        "code": D_POSITIONAL_ARG_ERROR,
                        "severity": "error",
                        "detail": "unknown vegajet subcommand: %s" % subcmd_name,
                    })
        elif target_name in TOOL_SCHEMAS:
            tschema = TOOL_SCHEMAS[target_name]
            if "subcommands" in tschema:
                if not target_args or target_args[0].startswith("-"):
                    if not any(f in target_args for f in ("--help", "-h")):
                        findings.append({
                            "step": step_id,
                            "code": D_POSITIONAL_ARG_ERROR,
                            "severity": "error",
                            "detail": "%s requires a subcommand (%s)" % (target_name, ", ".join(sorted(tschema["subcommands"]))),
                        })
                else:
                    subcmd_name = target_args[0]
                    if subcmd_name in tschema["subcommands"]:
                        schema = tschema["subcommands"][subcmd_name]
                        target_label = "%s %s" % (target_name, subcmd_name)
                        parse_args = target_args[1:]
                    else:
                        findings.append({
                            "step": step_id,
                            "code": D_POSITIONAL_ARG_ERROR,
                            "severity": "error",
                            "detail": "%s: unknown subcommand %s" % (target_name, subcmd_name),
                        })
            else:
                schema = tschema

        if schema is not None:
            vals, bools, positionals = _parse_flags_and_positionals(
                parse_args, set(schema["value_flags"]), set(schema["bool_flags"]),
                True, step_id, target_label, findings
            )
            if "--help" not in bools and "-h" not in bools and "--version" not in bools and "--self-test" not in bools:
                min_pos = schema.get("min_pos", 0)
                max_pos = schema.get("max_pos")
                # Special case for gguf_slice.py: --inspect / --create-synthetic take 0 positionals, else 2
                if target_name == "gguf_slice.py":
                    if "--inspect" in vals or "--create-synthetic" in vals:
                        min_pos, max_pos = 0, 0
                    else:
                        min_pos, max_pos = 2, 2
                if len(positionals) < min_pos:
                    findings.append({
                        "step": step_id,
                        "code": D_POSITIONAL_ARG_ERROR,
                        "severity": "error",
                        "detail": "%s: expected at least %d positional arg(s), got %d" % (target_label, min_pos, len(positionals)),
                    })
                elif max_pos is not None and len(positionals) > max_pos:
                    findings.append({
                        "step": step_id,
                        "code": D_POSITIONAL_ARG_ERROR,
                        "severity": "error",
                        "detail": "%s: expected at most %d positional arg(s), got %d (%s)"
                        % (target_label, max_pos, len(positionals), positionals),
                    })
        else:
            vals, bools, positionals = _parse_flags_and_positionals(
                parse_args, set(OUTPUT_VALUE_FLAGS) | set(COMPANION_INPUT_FLAGS) | {"--tp", "--ctx", "--cards", "--model"},
                set(), False, step_id, target_label, findings
            )

        # 5. Cards vs TP consistency
        cmd_cards: Optional[List[int]] = None
        if "--cards" in vals:
            c_list, err = _parse_cards_spec(vals["--cards"][-1], rig_cards)
            if err:
                findings.append({
                    "step": step_id,
                    "code": D_INVALID_QUEUE_ARGS,
                    "severity": "error",
                    "detail": "%s: %s" % (target_label, err),
                })
            else:
                cmd_cards = c_list
        if "--rig" in bools:
            cmd_cards = list(range(rig_cards))
        # The engine's own GPU selection (bench/run/serve --gpu, else VJ_GPU_DEVICES) is what actually decides the
        # TP group; rig_queue --cards only locks cards. On 2026-12-01 a `--tp 2` run picked GPUs 0,1 that way while
        # the step meant 0,2, so a selection that disagrees with --tp is an error here too.
        gpu_sel = vals["--gpu"][-1] if "--gpu" in vals else (_env_vars or {}).get("VJ_GPU_DEVICES")
        if gpu_sel and gpu_sel != "all":
            g_list, err = _parse_cards_spec(gpu_sel, rig_cards)
            if not err:
                cmd_cards = g_list

        effective_cards = cmd_cards if cmd_cards is not None else allocated_cards
        tp_val: Optional[int] = None
        if "--tp" in vals:
            tp_raw = vals["--tp"][-1]
            if not re.fullmatch(r"\d+", tp_raw) or int(tp_raw) < 1:
                findings.append({
                    "step": step_id,
                    "code": D_CARDS_TP_MISMATCH,
                    "severity": "error",
                    "detail": "%s: --tp must be a positive integer, got %r" % (target_label, tp_raw),
                })
            else:
                tp_val = int(tp_raw)

        if effective_cards is not None and tp_val is not None:
            if len(effective_cards) != tp_val:
                findings.append({
                    "step": step_id,
                    "code": D_CARDS_TP_MISMATCH,
                    "severity": "error",
                    "detail": "%s: --cards allocates %d card(s) (%s) but --tp is %d"
                    % (target_label, len(effective_cards), ",".join(map(str, effective_cards)), tp_val),
                })
            if len(effective_cards) > 1 and tp_val == 1:
                findings.append({
                    "step": step_id,
                    "code": D_TP1_MULTICARD_MODEL,
                    "severity": "error",
                    "detail": "%s: TP=1 requested while %d cards are allocated" % (target_label, len(effective_cards)),
                })

        # 6. Collect outputs produced by this step
        for oflag in OUTPUT_VALUE_FLAGS:
            for oval in vals.get(oflag, []):
                if target_name == "golden_capture.py" and oflag == "--out":
                    # golden_capture writes a known set of artifacts into --out dir
                    for fname in ("perf.json", "parity_code.tokens", "logits.vjlg", "doctor.json",
                                  "hw_profile.sanitized.json", "manifest.json"):
                        np = _norm_path(os.path.join(oval, fname), base_dir)
                        step_outs.add(np)
                        output_owners.setdefault(np, []).append(step_id)
                else:
                    np = _norm_path(oval, base_dir)
                    step_outs.add(np)
                    output_owners.setdefault(np, []).append(step_id)
        if target_name == "gguf_slice.py":
            if "--create-synthetic" in vals:
                np = _norm_path(vals["--create-synthetic"][-1], base_dir)
                step_outs.add(np)
                output_owners.setdefault(np, []).append(step_id)
            elif len(positionals) == 2:
                np = _norm_path(positionals[1], base_dir)
                step_outs.add(np)
                output_owners.setdefault(np, []).append(step_id)

        # 7. Collect companion & artifact inputs referenced by this step
        for cflag in COMPANION_INPUT_FLAGS:
            for cval in vals.get(cflag, []):
                np = _norm_path(cval, base_dir)
                step_ins.append((np, cval, "companion"))

        for pos_idx, pval in enumerate(positionals):
            # Skip output positional of gguf_slice.py
            if target_name == "gguf_slice.py" and pos_idx == 1:
                continue
            pbase = os.path.basename(pval)
            pext = os.path.splitext(pbase)[1].lower()
            if pbase in COMPANION_BASENAMES:
                step_ins.append((_norm_path(pval, base_dir), pval, "companion"))
            elif pext in ARTIFACT_EXTENSIONS:
                step_ins.append((_norm_path(pval, base_dir), pval, "artifact"))
            elif target_name == "gguf_slice.py" and pos_idx == 0:
                step_ins.append((_norm_path(pval, base_dir), pval, "companion"))

        # 8. LLVM tool requirement detection for HSACO/ISA/audit steps
        is_llvm_step = (
            target_name in LLVM_TRIGGER_NAMES
            or (schema is not None and bool(schema.get("llvm")))
            or any(".hsaco" in t for t in cmd_tokens)
            or "--hsaco" in vals
            or target_name in ("clang", "lld", "ld.lld", "llvm-objdump")
        )
        if is_llvm_step:
            explicit_tools: Dict[str, str] = {}
            if "--objdump" in vals:
                explicit_tools["llvm-objdump"] = vals["--objdump"][-1]
            if "--llvm-objdump" in vals:
                explicit_tools["llvm-objdump"] = vals["--llvm-objdump"][-1]
            needs_llvm_steps.append((step_id, explicit_tools))

        # 9. VRAM & TP=1 multi-card fit check
        is_gpu_infer = (
            (target_name == "vegajet" and subcmd_name in ("bench", "serve", "run"))
            or target_name == "golden_capture.py"
        )
        if is_gpu_infer:
            model_arg: Optional[str] = None
            if "--model" in vals:
                model_arg = vals["--model"][-1]
            elif target_name == "vegajet" and positionals:
                model_arg = positionals[0]

            ctx_val: Optional[int] = None
            for cflag in ("--ctx", "--context", "-c"):
                if cflag in vals:
                    raw_c = vals[cflag][-1]
                    if re.fullmatch(r"\d+", raw_c):
                        ctx_val = int(raw_c)
                    else:
                        findings.append({
                            "step": step_id,
                            "code": D_POSITIONAL_ARG_ERROR,
                            "severity": "error",
                            "detail": "%s: %s must be a positive integer, got %r" % (target_label, cflag, raw_c),
                        })

            eff_tp = tp_val if tp_val is not None else (len(effective_cards) if effective_cards else 1)
            step_model_gib = step.get("model_vram_gib", model_vram_gib)

            gguf_info = None
            if model_arg:
                resolved_model = _resolve_existing(model_arg, base_dir)
                if resolved_model is not None and resolved_model.is_file():
                    gguf_info = _quick_gguf_vram_info(resolved_model)

            est_per_card_mb: Optional[float] = None
            single_card_weights_mb: Optional[float] = None

            if gguf_info is not None:
                weights_mb = gguf_info["weight_bytes"] / (1024.0 * 1024.0)
                single_card_weights_mb = weights_mb + WORKSPACE_GIB * 1024.0
                c_eff = ctx_val if ctx_val is not None else 2048
                kv_bytes = gguf_info["attn_layers"] * 2 * gguf_info["n_head_kv"] * gguf_info["head_dim"] * 2 * c_eff
                kv_mb = (kv_bytes / (1024.0 * 1024.0)) / max(1, eff_tp)
                est_per_card_mb = (weights_mb / max(1, eff_tp)) + kv_mb + WORKSPACE_GIB * 1024.0
            elif step_model_gib is not None:
                weights_mb = float(step_model_gib) * 1024.0
                single_card_weights_mb = weights_mb + WORKSPACE_GIB * 1024.0
                c_eff = ctx_val if ctx_val is not None else 2048
                kv_mb = (c_eff / 1024.0) * kv_mb_per_1k / max(1, eff_tp)
                est_per_card_mb = (weights_mb / max(1, eff_tp)) + kv_mb + WORKSPACE_GIB * 1024.0
            elif ctx_val is not None:
                # Conservative rig default when model file is not present locally
                scale = 2.0 / max(1, eff_tp)
                kv_mb = (ctx_val / 1024.0) * kv_mb_per_1k * min(1.0, scale)
                est_per_card_mb = DEFAULT_CONSERVATIVE_BASE_GIB * 1024.0 * min(2.0, scale) + kv_mb

            if single_card_weights_mb is not None and eff_tp == 1 and single_card_weights_mb > budget_mb:
                findings.append({
                    "step": step_id,
                    "code": D_TP1_MULTICARD_MODEL,
                    "severity": "error",
                    "detail": (
                        "%s: TP=1 on multi-card model (needs %.0f MiB on 1 card vs %.0f MiB budget)"
                        % (target_label, single_card_weights_mb, budget_mb)
                    ),
                })

            if est_per_card_mb is not None and est_per_card_mb > budget_mb:
                findings.append({
                    "step": step_id,
                    "code": D_VRAM_OOM_RISK,
                    "severity": "error",
                    "detail": (
                        "%s: estimated %.0f MiB/card (tp=%d, ctx=%s) exceeds %.0f MiB budget "
                        "(usable %.0f MiB - %.0f MiB headroom)"
                        % (target_label, est_per_card_mb, eff_tp, ctx_val if ctx_val is not None else "default",
                           budget_mb, usable_mb, headroom_mb)
                    ),
                })

        step_summaries.append({"id": step_id, "target": target_label, "outputs": sorted(step_outs)})

    # 10. Check duplicate output paths across steps
    for norm_out, owners in sorted(output_owners.items()):
        if len(owners) > 1:
            findings.append({
                "step": owners[-1],
                "code": D_DUPLICATE_OUTPUT_PATH,
                "severity": "error",
                "detail": "conflicting output path %s written by steps %s" % (os.path.basename(norm_out), ", ".join(owners)),
            })

    # 11. Check companion files and producer -> consumer artifact dependencies
    first_producer_idx: Dict[str, int] = {}
    for s_idx, outs in enumerate(step_outputs_list):
        for o in outs:
            first_producer_idx.setdefault(o, s_idx)

    for s_idx, ins in enumerate(step_inputs_list):
        step_id = str(steps[s_idx].get("id") or ("step-%d" % (s_idx + 1)))
        for norm_in, raw_in, kind in ins:
            if norm_in in first_producer_idx:
                prod_idx = first_producer_idx[norm_in]
                if prod_idx > s_idx:
                    prod_id = str(steps[prod_idx].get("id") or ("step-%d" % (prod_idx + 1)))
                    findings.append({
                        "step": step_id,
                        "code": D_BROKEN_ARTIFACT_DEPENDENCY,
                        "severity": "error",
                        "detail": "step %s consumes %s before producer step %s runs" % (step_id, raw_in, prod_id),
                    })
                elif prod_idx == s_idx:
                    findings.append({
                        "step": step_id,
                        "code": D_BROKEN_ARTIFACT_DEPENDENCY,
                        "severity": "error",
                        "detail": "step %s both consumes and writes %s in the same step" % (step_id, raw_in),
                    })
                continue
            # Not produced by any step -> must exist on disk
            if not os.path.exists(norm_in):
                code = D_BROKEN_ARTIFACT_DEPENDENCY if kind == "artifact" else D_MISSING_COMPANION_FILE
                findings.append({
                    "step": step_id,
                    "code": code,
                    "severity": "error",
                    "detail": "missing %s file (not on disk and no earlier producer step): %s" % (kind, raw_in),
                })

    # 12. Check LLVM tools when HSACO/audit steps are present
    if needs_llvm_steps:
        def _find_llvm(tool_names: Tuple[str, ...], override: Optional[str] = None) -> Optional[str]:
            if override:
                if "/" in override:
                    return override if (os.path.isfile(override) and os.access(override, os.X_OK)) else None
                return shutil.which(override)
            for name in tool_names:
                if llvm_bin_dir:
                    cand = os.path.join(llvm_bin_dir, name)
                    if os.path.isfile(cand) and os.access(cand, os.X_OK):
                        return cand
                else:
                    found = shutil.which(name)
                    if found:
                        return found
            return None

        for step_id, explicit_tools in needs_llvm_steps:
            required_llvm = [
                ("clang", ("clang",)),
                ("lld", ("lld", "ld.lld")),
                ("llvm-objdump", ("llvm-objdump",)),
            ]
            for label, candidates in required_llvm:
                ov = explicit_tools.get(label)
                if _find_llvm(candidates, ov) is None:
                    findings.append({
                        "step": step_id,
                        "code": D_MISSING_LLVM_TOOL,
                        "severity": "error",
                        "detail": "required LLVM tool %s not found%s"
                        % (label, (" in %s" % llvm_bin_dir) if llvm_bin_dir else " on PATH"),
                    })

    errors = [f for f in findings if f["severity"] == "error"]
    warnings = [f for f in findings if f["severity"] == "warning"]
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)

    return {
        "schema": "vegajet.campaign_preflight.v1",
        "ok": len(errors) == 0,
        "step_count": len(steps),
        "error_count": len(errors),
        "warning_count": len(warnings),
        "elapsed_ms": elapsed_ms,
        "budget": {
            "vram_gib": vram_gib,
            "usable_gib": usable_gib,
            "headroom_mb": headroom_mb,
            "budget_mb": budget_mb,
            "rig_cards": rig_cards,
        },
        "findings": findings,
        "steps": step_summaries,
    }


def render_summary(report: Dict[str, Any]) -> str:
    lines = [
        "campaign_preflight: %s (%d step(s), %d error(s), %d warning(s), %.1f ms)"
        % (
            "PASS" if report["ok"] else "FAIL",
            report["step_count"],
            report["error_count"],
            report["warning_count"],
            report["elapsed_ms"],
        )
    ]
    for f in report["findings"]:
        lines.append(
            "  [%-7s] %-10s %-26s %s"
            % (f["severity"].upper(), f["step"], f["code"], f["detail"])
        )
    return "\n".join(lines)


def run_self_test() -> int:
    """Built-in CPU-only self-test verifying pass and fail cases."""
    with tempfile.TemporaryDirectory(prefix="campaign_preflight_selftest_") as td:
        root = Path(td)
        # Create fake executable binaries
        vj = root / "vegajet"
        vj.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        vj.chmod(0o755)
        rq = root / "rig_queue.sh"
        rq.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        rq.chmod(0o755)
        model_file = root / "model.bin"
        model_file.write_bytes(b"\x00" * 64)

        # Valid 2-step campaign (J1 produces perf.json, J2 compares it)
        valid_steps = [
            {
                "id": "J1",
                "cmd": "%s --cards 0,1 --priority 2 --timeout 600 -- %s bench %s --tp 2 --ctx 2048 --json-out %s"
                % (rq, vj, model_file, root / "perf.json"),
            },
            {
                "id": "J2",
                "cmd": "%s --cards 0 --priority 2 --timeout 120 -- %s doctor --json --json-out %s"
                % (rq, vj, root / "doctor.json"),
            },
        ]
        rep_ok = validate_campaign(valid_steps, repo_root=root)
        assert rep_ok["ok"], "expected valid campaign to pass: %s" % rep_ok["findings"]

        # Defective campaign: cards/tp mismatch + unknown flag + ctx 8192 OOM
        bad_steps = [
            {
                "id": "B1",
                "cmd": "%s --cards 0 -- %s bench %s --tp 2 --ctx 8192 --bogus-flag 1"
                % (rq, vj, model_file),
            },
        ]
        rep_bad = validate_campaign(bad_steps, repo_root=root)
        codes = {f["code"] for f in rep_bad["findings"]}
        assert not rep_bad["ok"]
        assert D_CARDS_TP_MISMATCH in codes
        assert D_UNKNOWN_FLAG in codes
        assert D_VRAM_OOM_RISK in codes

    print("campaign_preflight self-test: PASS")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="CPU-only static preflight validator for VegaJet campaign steps."
    )
    ap.add_argument("steps_file", nargs="?", help="JSON or newline-delimited campaign steps file")
    ap.add_argument("--cmd", action="append", default=[], help="inline command to validate (repeatable)")
    ap.add_argument("--repo-root", default=str(REPO_ROOT), help="repository root for resolving relative paths")
    ap.add_argument("--relaxed", action="store_true", help="warn instead of fail on missing binaries")
    ap.add_argument("--vram-gib", type=float, default=DEFAULT_VRAM_GIB, help="per-card VRAM in GiB (default: 32.0)")
    ap.add_argument("--headroom-mb", type=float, default=DEFAULT_HEADROOM_MB, help="VRAM headroom in MiB (default: 256)")
    ap.add_argument("--rig-cards", type=int, default=DEFAULT_RIG_CARDS, help="number of cards in rig (default: 3)")
    ap.add_argument("--model-vram-gib", type=float, help="override total model weight VRAM in GiB")
    ap.add_argument("--kv-mb-per-1k", type=float, default=DEFAULT_KV_MB_PER_1K, help="conservative KV MiB per 1k ctx")
    ap.add_argument("--llvm-bin-dir", help="directory containing clang, lld, llvm-objdump")
    ap.add_argument("--json", action="store_true", help="print machine-readable JSON report to stdout")
    ap.add_argument("--json-out", help="write machine-readable JSON report to a file")
    ap.add_argument("--self-test", action="store_true", help="run built-in CPU-only self-test")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        if args.self_test:
            return run_self_test()

        steps: List[Dict[str, Any]] = []
        if args.steps_file:
            steps.extend(load_steps_from_file(args.steps_file))
        for idx, c in enumerate(args.cmd, 1):
            steps.append({"id": "cmd-%d" % idx, "cmd": c})

        if not steps:
            ap.print_usage(sys.stderr)
            return 2

        report = validate_campaign(
            steps,
            repo_root=Path(args.repo_root),
            relaxed=args.relaxed,
            vram_gib=args.vram_gib,
            headroom_mb=args.headroom_mb,
            rig_cards=args.rig_cards,
            model_vram_gib=args.model_vram_gib,
            kv_mb_per_1k=args.kv_mb_per_1k,
            llvm_bin_dir=args.llvm_bin_dir,
        )

        if args.json_out:
            out_path = Path(args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        if args.json:
            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            print(render_summary(report))
        return 0 if report["ok"] else 1
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print("campaign_preflight: %s" % exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
