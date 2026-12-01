#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Compile GPU-only host paths without a GPU, ROCm, or the CPU-only macro."""
import pathlib
import subprocess
import sys

root = pathlib.Path(sys.argv[2]).resolve()
subprocess.run([
    sys.argv[1], "-std=c++17", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
    "-UVEGAJET_CPU_ONLY", "-fsyntax-only",
    "-I" + str(root), "-I" + str(root / "include"),
    "-I" + str(root / "universal_draft"),
    str(root / "ir/gpu/exec.cpp"), str(root / "tests/test_ir_gpu_bind.cpp"),
], check=True)
print("IR GPU host syntax PASS: executor and GPU parity test (CPU-only macro unset)")
