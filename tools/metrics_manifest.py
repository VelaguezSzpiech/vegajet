#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Deterministic repository metrics manifest generator (VJ-102).

Counts tracked files (via `git ls-files`), lines by category (C++/headers,
HIP kernels, Python, CMake/docs, other), test files (`tests/`), and kernel
sources (`ops/kernels/`). Writes `METRICS_MANIFEST.json` deterministically
with sorted keys, 2-space indentation, trailing newline, and no timestamps
or host paths.
"""

from __future__ import annotations

import argparse
import difflib
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

SCHEMA_VERSION = "vegajet.metrics_manifest.v1"
DEFAULT_MANIFEST_NAME = "METRICS_MANIFEST.json"

CPP_HEADER_EXTS = frozenset({".cpp", ".hpp", ".cc", ".cxx", ".c", ".h", ".hh", ".hxx", ".inc"})
HIP_KERNEL_EXTS = frozenset({".hip", ".hiph"})
PYTHON_EXTS = frozenset({".py"})
CMAKE_DOC_EXTS = frozenset({".cmake", ".md"})
CMAKE_DOC_NAMES = frozenset({"CMakeLists.txt"})


def classify_path(rel_path: str) -> str:
    """Map a repository-relative POSIX path to a manifest category."""
    p = Path(rel_path)
    name = p.name
    ext = p.suffix.lower()
    if ext in CPP_HEADER_EXTS:
        return "cpp_headers"
    if ext in HIP_KERNEL_EXTS:
        return "hip_kernels"
    if ext in PYTHON_EXTS:
        return "python"
    if ext in CMAKE_DOC_EXTS or name in CMAKE_DOC_NAMES:
        return "cmake_docs"
    return "other"


def count_lines(path: Path) -> Tuple[int, bool]:
    """Return (line_count, is_binary) using deterministic byte-level counting."""
    data = path.read_bytes()
    if b"\x00" in data:
        return 0, True
    if not data:
        return 0, False
    lines = data.count(b"\n")
    if not data.endswith(b"\n"):
        lines += 1
    return lines, False


def git_ls_files(repo_root: Path) -> List[str]:
    """Return sorted POSIX-style tracked file paths from `git ls-files`."""
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "ls-files", "-z"],
        check=True,
        capture_output=True,
    )
    raw = proc.stdout
    if not raw:
        return []
    paths = [p.decode("utf-8", errors="surrogateescape") for p in raw.split(b"\x00") if p]
    paths.sort()
    return paths


def resolve_repo_root(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            check=True,
            capture_output=True,
            text=True,
        )
        return Path(proc.stdout.strip()).resolve()
    except subprocess.CalledProcessError:
        return Path(__file__).resolve().parent.parent


def build_manifest(repo_root: Path, exclude_rel: str = DEFAULT_MANIFEST_NAME) -> Dict[str, object]:
    """Compute the deterministic metrics manifest dictionary for `repo_root`."""
    tracked = git_ls_files(repo_root)

    categories: Dict[str, Dict[str, int]] = {
        "cmake_docs": {"files": 0, "lines": 0},
        "cpp_headers": {"files": 0, "lines": 0},
        "hip_kernels": {"files": 0, "lines": 0},
        "other": {"files": 0, "lines": 0},
        "python": {"files": 0, "lines": 0},
    }
    tests_files = 0
    tests_lines = 0
    kernel_files = 0
    kernel_hip_sources = 0
    kernel_lines = 0
    text_files = 0
    binary_files = 0
    tracked_lines = 0

    norm_exclude = exclude_rel.lstrip("./")

    for rel in tracked:
        if rel == norm_exclude:
            continue
        full = repo_root / rel
        if not full.is_file() or full.is_symlink():
            continue

        lines, is_bin = count_lines(full)
        if is_bin:
            binary_files += 1
        else:
            text_files += 1
        tracked_lines += lines

        cat = classify_path(rel)
        categories[cat]["files"] += 1
        categories[cat]["lines"] += lines

        if rel.startswith("tests/"):
            tests_files += 1
            tests_lines += lines

        if rel.startswith("ops/kernels/"):
            kernel_files += 1
            kernel_lines += lines
            if Path(rel).suffix.lower() in HIP_KERNEL_EXTS:
                kernel_hip_sources += 1

    return {
        "categories": categories,
        "kernels": {
            "files": kernel_files,
            "hip_sources": kernel_hip_sources,
            "lines": kernel_lines,
            "path": "ops/kernels",
        },
        "schema": SCHEMA_VERSION,
        "tests": {
            "files": tests_files,
            "lines": tests_lines,
            "path": "tests",
        },
        "totals": {
            "binary_files": binary_files,
            "text_files": text_files,
            "tracked_files": text_files + binary_files,
            "tracked_lines": tracked_lines,
        },
    }


def render_manifest(manifest: Dict[str, object]) -> str:
    return json.dumps(manifest, sort_keys=True, indent=2) + "\n"


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate or verify deterministic METRICS_MANIFEST.json."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--write",
        action="store_true",
        help="Write METRICS_MANIFEST.json deterministically.",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="Exit 0 if METRICS_MANIFEST.json matches the current tree, 1 with diff if stale.",
    )
    mode.add_argument(
        "--json",
        action="store_true",
        help="Print deterministic manifest JSON to stdout (default).",
    )
    parser.add_argument(
        "--repo",
        default=None,
        help="Git repository root (defaults to current git toplevel).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Manifest file path for --write/--check (defaults to <repo>/METRICS_MANIFEST.json).",
    )
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = resolve_repo_root(args.repo)
    output_path = Path(args.output).resolve() if args.output else (repo_root / DEFAULT_MANIFEST_NAME)

    try:
        exclude_rel = output_path.relative_to(repo_root).as_posix()
    except ValueError:
        exclude_rel = DEFAULT_MANIFEST_NAME

    manifest = build_manifest(repo_root, exclude_rel=exclude_rel)
    rendered = render_manifest(manifest)

    if args.write:
        output_path.write_text(rendered, encoding="utf-8")
        return 0

    if args.check:
        if not output_path.is_file():
            sys.stderr.write(f"METRICS_MANIFEST.json missing: {output_path.name}\n")
            return 1
        existing = output_path.read_text(encoding="utf-8")
        if existing == rendered:
            return 0
        diff = "".join(
            difflib.unified_diff(
                existing.splitlines(keepends=True),
                rendered.splitlines(keepends=True),
                fromfile=f"a/{output_path.name}",
                tofile=f"b/{output_path.name}",
            )
        )
        sys.stderr.write("METRICS_MANIFEST.json is stale (run `python3 tools/metrics_manifest.py --write`):\n")
        sys.stderr.write(diff)
        return 1

    sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
