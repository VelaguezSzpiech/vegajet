#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Fast (<5 s) live ground-truth environment probe for VegaJet.

Replaces stale kickoff docs with live checks:
  - Git branch, HEAD SHA, and dirty working-tree status
  - Oracle freeze checksum status (via tools/check_oracle_freeze.py)
  - Available compilers & build tools (clang++, g++, ninja, ccache, lld)
  - Present build directories (build-cpu, build-gpu, build)
  - DRM card count & RAS ECC health (gracefully skipped if no DRM sysfs)
  - gpuq availability (never invokes gpuq jobs or opens /dev/kfd)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence

RAS_BLOCKS = ("umc", "gfx", "hdp", "mmhub", "pcie_bif", "sdma")
COMPILERS = ("clang++", "g++", "ninja", "ccache", "lld")
BUILD_DIRS = ("build-cpu", "build-gpu", "build")


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def probe_git(root: Path) -> Dict[str, Any]:
    def _git(*args: str) -> Optional[str]:
        try:
            proc = subprocess.run(
                ["git", *args],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0:
                return proc.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
        return None

    branch = _git("rev-parse", "--abbrev-ref", "HEAD") or "unknown"
    head = _git("rev-parse", "HEAD") or "unknown"
    head_short = head[:12] if head != "unknown" else "unknown"
    porcelain = _git("status", "--porcelain")
    if porcelain is None:
        dirty = False
        dirty_count = 0
    else:
        lines = [ln for ln in porcelain.splitlines() if ln.strip()]
        dirty_count = len(lines)
        dirty = dirty_count > 0
    return {
        "branch": branch,
        "head": head,
        "head_short": head_short,
        "dirty": dirty,
        "dirty_files_count": dirty_count,
    }


def probe_oracle_freeze(root: Path) -> Dict[str, Any]:
    script = root / "tools" / "check_oracle_freeze.py"
    if not script.is_file():
        return {"ok": False, "status": "MISSING", "detail": "tools/check_oracle_freeze.py not found", "sha256": None}
    try:
        proc = subprocess.run(
            [sys.executable, str(script), "--root", str(root)],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
        )
    except (OSError, subprocess.SubprocessError) as err:
        return {"ok": False, "status": "ERROR", "detail": str(err), "sha256": None}

    output = (proc.stdout + proc.stderr).strip()
    sha_match = re.search(r"\b([0-9a-f]{64})\b", output)
    sha256 = sha_match.group(1) if sha_match else None
    ok = proc.returncode == 0
    return {
        "ok": ok,
        "status": "PASS" if ok else "FAIL",
        "detail": output,
        "sha256": sha256,
    }


def probe_compilers() -> Dict[str, Dict[str, Any]]:
    result: Dict[str, Dict[str, Any]] = {}
    for tool in COMPILERS:
        found = shutil.which(tool)
        if found is None and tool == "lld":
            found = shutil.which("ld.lld")
        result[tool] = {
            "available": found is not None,
            "path": found,
        }
    return result


def probe_build_dirs(root: Path) -> Dict[str, Dict[str, Any]]:
    result: Dict[str, Dict[str, Any]] = {}
    for name in BUILD_DIRS:
        p = root / name
        exists = p.is_dir()
        generator = None
        if exists:
            if (p / "build.ninja").is_file():
                generator = "ninja"
            elif (p / "Makefile").is_file():
                generator = "make"
        result[name] = {
            "present": exists,
            "generator": generator,
        }
    return result


def probe_drm(drm_root: Path) -> Dict[str, Any]:
    if not drm_root.is_dir():
        return {
            "available": False,
            "skipped": True,
            "card_count": 0,
            "ras_available": False,
            "ras_ue": 0,
            "ras_de": 0,
            "healthy": True,
        }

    try:
        cards = sorted(
            p for p in drm_root.glob("card*")
            if re.fullmatch(r"card[0-9]+", p.name) and p.is_dir()
        )
    except OSError:
        cards = []

    if not cards:
        return {
            "available": False,
            "skipped": True,
            "card_count": 0,
            "ras_available": False,
            "ras_ue": 0,
            "ras_de": 0,
            "healthy": True,
        }

    ue_re = re.compile(r"\bue:\s*([0-9]+)", re.IGNORECASE)
    de_re = re.compile(r"\bde:\s*([0-9]+)", re.IGNORECASE)
    ue_total = 0
    de_total = 0
    ras_available = False

    for card in cards:
        ras_dir = card / "device" / "ras"
        if not ras_dir.is_dir():
            continue
        seen = set()
        candidates: List[Path] = [ras_dir / f"{blk}_err_count" for blk in RAS_BLOCKS]
        try:
            for extra in sorted(ras_dir.glob("*_err_count")):
                if extra not in candidates:
                    candidates.append(extra)
        except OSError:
            pass
        for err_file in candidates:
            if err_file in seen or not err_file.is_file():
                continue
            seen.add(err_file)
            try:
                text = err_file.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            ras_available = True
            for m in ue_re.finditer(text):
                ue_total += int(m.group(1))
            for m in de_re.finditer(text):
                de_total += int(m.group(1))

    return {
        "available": True,
        "skipped": False,
        "card_count": len(cards),
        "ras_available": ras_available,
        "ras_ue": ue_total,
        "ras_de": de_total,
        "healthy": (ue_total == 0 and de_total == 0),
    }


def probe_gpuq() -> Dict[str, Any]:
    path = shutil.which("gpuq")
    return {
        "available": path is not None,
        "path": path,
        "in_window": bool(os.environ.get("GPUQ_TOKEN")),
    }


def collect_env(root: Path, drm_root: Path) -> Dict[str, Any]:
    t0 = time.monotonic()
    data: Dict[str, Any] = {
        "git": probe_git(root),
        "oracle_freeze": probe_oracle_freeze(root),
        "compilers": probe_compilers(),
        "build_dirs": probe_build_dirs(root),
        "drm": probe_drm(drm_root),
        "gpuq": probe_gpuq(),
        "timestamp_utc": utc_now_iso(),
    }
    data["elapsed_sec"] = round(time.monotonic() - t0, 4)
    return data


def format_human(data: Dict[str, Any]) -> str:
    git = data["git"]
    oracle = data["oracle_freeze"]
    compilers = data["compilers"]
    bdirs = data["build_dirs"]
    drm = data["drm"]
    gpuq = data["gpuq"]

    comp_str = ", ".join(
        f"{name}={'yes' if info['available'] else 'no'}" for name, info in compilers.items()
    )
    bdir_str = ", ".join(
        f"{name}={'yes' + ('(' + info['generator'] + ')' if info['generator'] else '') if info['present'] else 'no'}"
        for name, info in bdirs.items()
    )
    if drm["skipped"]:
        drm_str = "skipped (no DRM cards)"
    else:
        health = "HEALTHY" if drm["healthy"] else "UNHEALTHY"
        ras_note = f"UE={drm['ras_ue']} DE={drm['ras_de']}" if drm["ras_available"] else "RAS=n/a"
        drm_str = f"{drm['card_count']} card(s), {ras_note} ({health})"

    rows = [
        ("Git Branch", f"{git['branch']} @ {git['head_short']} ({'dirty: ' + str(git['dirty_files_count']) if git['dirty'] else 'clean'})"),
        ("Oracle Freeze", f"{oracle['status']}" + (f" ({oracle['sha256'][:12]}...)" if oracle.get("sha256") else "")),
        ("Compilers", comp_str),
        ("Build Dirs", bdir_str),
        ("DRM / RAS ECC", drm_str),
        ("gpuq", f"{'available' if gpuq['available'] else 'missing'} (in_window={'yes' if gpuq['in_window'] else 'no'})"),
        ("Probe Time", f"{data['elapsed_sec']:.3f}s"),
    ]
    width = max(len(k) for k, _ in rows)
    lines = ["VegaJet Environment Check", "-" * 60]
    for k, v in rows:
        lines.append(f"{k:<{width}} : {v}")
    return "\n".join(lines)


def run_self_test(repo_root: Path) -> int:
    with tempfile.TemporaryDirectory(prefix="env_check_selftest_") as td:
        tmp = Path(td)
        mock_drm = tmp / "drm"
        ras = mock_drm / "card0" / "device" / "ras"
        ras.mkdir(parents=True)
        (ras / "umc_err_count").write_text("ue: 0\nde: 0\n", encoding="utf-8")

        drm_ok = probe_drm(mock_drm)
        assert drm_ok["card_count"] == 1 and drm_ok["healthy"] is True

        (ras / "gfx_err_count").write_text("ue: 2\nde: 1\n", encoding="utf-8")
        drm_bad = probe_drm(mock_drm)
        assert drm_bad["ras_ue"] == 2 and drm_bad["ras_de"] == 1 and drm_bad["healthy"] is False

        drm_missing = probe_drm(tmp / "nonexistent")
        assert drm_missing["skipped"] is True and drm_missing["card_count"] == 0

        data = collect_env(repo_root, tmp / "nonexistent")
        assert "git" in data and "oracle_freeze" in data and "compilers" in data
        human = format_human(data)
        assert "VegaJet Environment Check" in human

    print(json.dumps({"tool": "env_check", "status": "SELF_TEST_PASS"}))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="env_check.py",
        description="Fast live ground-truth environment probe for VegaJet.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--json", action="store_true", help="Print JSON output (default).")
    mode.add_argument("--human", action="store_true", help="Print human-readable table.")
    parser.add_argument("--self-test", action="store_true", help="Run self-test without touching GPUs.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root directory.",
    )
    parser.add_argument(
        "--drm-root",
        type=Path,
        default=Path("/sys/class/drm"),
        help=argparse.SUPPRESS,
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test(args.root)

    data = collect_env(args.root, args.drm_root)
    if args.human:
        print(format_human(data))
    else:
        print(json.dumps(data, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
