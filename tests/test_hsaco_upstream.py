#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""VJ-212 checks for the upstream-clang code-object path.

Five properties, all fail-closed:

1. tools/hsaco_audit.py self-test passes (rules, --arch guard, and the baseline gate:
   growth, a new finding, a missing object and a stale pin all fail) and --arch only
   accepts gfx906/gfx908.
2. cmake/lanes/vj212.cmake never silently drops a kernel: every entry of
   VJ212_UPSTREAM_BLOCKED is a real vj_add_hsaco() target (so a rename cannot leave a
   stale exemption behind), and the block list has no duplicates.
3. ops/hsaco_upstream_baseline.json exists, covers both arches, pins at least one finding
   per arch, and names only kernels the gate manifest knows.
4. .github/workflows/ci.yml keeps the job blocking: compile and audit steps present, both
   arches covered, no continue-on-error, and the audit wired to the baseline.
5. If an upstream clang with a HIP-capable driver and clang-offload-bundler is installed,
   one real kernel compiles to a code object for each of gfx906/gfx908 through
   third_party/hip_shim, and the object reports zero private segment. Without such a
   toolchain this test prints SKIP: a missing toolchain is not a pass.

Standard library only. Usage: python3 tests/test_hsaco_upstream.py [--arch gfx906] [--arch gfx908]
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT = ROOT / "tools" / "hsaco_audit.py"
LANE = ROOT / "cmake" / "lanes" / "vj212.cmake"
CI = ROOT / ".github" / "workflows" / "ci.yml"
BASELINE = ROOT / "ops" / "hsaco_upstream_baseline.json"
MANIFEST = ROOT / "ops" / "kernels" / "hsaco_gates.txt"
SHIM = ROOT / "third_party" / "hip_shim"
SMOKE_KERNEL = "ops/kernels/vj_kfd_base.hip"
CLANG_NAMES = ("clang-22", "clang-21", "clang-20", "clang-19", "clang-18", "clang")


def fail(message):
    print("FAIL: " + message)
    return 1


def run(cmd, **kwargs):
    return subprocess.run(cmd, capture_output=True, text=True, **kwargs)


def toolchain():
    """Return (clang, bundler, objdump) of an upstream install, or None."""
    clang = next((shutil.which(n) for n in CLANG_NAMES if shutil.which(n)), None)
    if not clang:
        return None
    version = run([clang, "--version"]).stdout
    major = re.search(r"clang version ([0-9]+)", version)
    if not major or int(major.group(1)) < 21:
        return None   # only the qualified version is exercised; older clangs SKIP, not PASS
    real = Path(os.path.realpath(clang))
    for cand in (real.parent, Path(clang).parent):
        bundler = shutil.which("clang-offload-bundler") or shutil.which(
            "clang-offload-bundler", path=str(cand))
        objdump = shutil.which("llvm-objdump") or shutil.which("llvm-objdump", path=str(cand))
        if bundler and objdump:
            return clang, bundler, objdump
    return None


def blocked_targets():
    text = LANE.read_text()
    match = re.search(r"set\(VJ212_UPSTREAM_BLOCKED(.*?)\)\s*\n", text, re.S)
    if not match:
        raise SystemExit("FAIL: VJ212_UPSTREAM_BLOCKED not found in " + str(LANE))
    names = [t for t in re.findall(r"[A-Za-z0-9_]+", re.sub(r"#[^\n]*", "", match[1]))
             if t not in ("set",)]
    return names


def added_targets():
    """Registered kernel names, read by CMake itself from the single registration manifest."""
    cmake = os.environ.get("VJ_CMAKE") or shutil.which("cmake")
    if not cmake:
        raise SystemExit("FAIL: cmake is required to read cmake/hsaco_manifest.cmake (set VJ_CMAKE)")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "manifest.tsv"
        proc = run([cmake, f"-DVJ_HSACO_LIST_OUT={out}", "-P", str(ROOT / "cmake" / "hsaco_manifest_list.cmake")])
        if proc.returncode:
            raise SystemExit("FAIL: cmake/hsaco_manifest.cmake does not evaluate:\n" + proc.stderr.strip())
        return {line.split("\t", 1)[0] for line in out.read_text().splitlines() if line}


def check_audit_cli():
    proc = run([sys.executable, str(AUDIT), "--self-test"])
    if proc.returncode:
        return fail("hsaco_audit --self-test: " + (proc.stdout + proc.stderr).strip())
    proc = run([sys.executable, str(AUDIT), "--arch", "gfx999", "missing.hsaco"])
    if proc.returncode != 2 or "invalid choice" not in proc.stderr:
        return fail("hsaco_audit accepted an unknown --arch")
    print("PASS: hsaco_audit self-test and --arch guard")
    return 0


def check_blocklist():
    blocked = blocked_targets()
    if not blocked:
        return fail("VJ212_UPSTREAM_BLOCKED is empty; update the comment block if clang was fixed")
    if len(set(blocked)) != len(blocked):
        return fail("VJ212_UPSTREAM_BLOCKED lists a target twice")
    known = added_targets()
    stale = sorted(set(blocked) - known)
    if stale:
        return fail("blocked targets no longer registered in cmake/hsaco_manifest.cmake: " + ", ".join(stale))
    print(f"PASS: {len(blocked)} documented upstream-clang blockers, all current targets")
    return 0


def check_baseline():
    """The pin must exist, cover both arches, and only name kernels the gate manifest knows."""
    if not BASELINE.exists():
        return fail(f"{BASELINE.relative_to(ROOT)} is missing: the blocking audit has nothing to gate against")
    data = json.loads(BASELINE.read_text())
    if data.get("schema") != "vegajet-hsaco-baseline/1":
        return fail("baseline schema is not vegajet-hsaco-baseline/1")
    known = {line.split("#", 1)[0].split()[0] for line in MANIFEST.read_text().splitlines()
             if line.split("#", 1)[0].split()}
    for arch in ("gfx906", "gfx908"):
        entry = data.get("arches", {}).get(arch)
        if not isinstance(entry, dict) or not entry.get("code_objects"):
            return fail(f"baseline has no {arch} entry with a code-object count")
        kernels = entry.get("kernels", {})
        if not kernels:
            return fail(f"baseline {arch} entry pins nothing; delete the code path instead of keeping a stub")
        for name, item in kernels.items():
            if set(item) != {"private", "failures"}:
                return fail(f"baseline {arch}/{name} is not {{private, failures}}")
            if not isinstance(item["private"], int) or item["private"] < 0:
                return fail(f"baseline {arch}/{name} has an invalid private-segment size")
            if item["private"] == 0 and not item["failures"]:
                return fail(f"baseline {arch}/{name} pins nothing")
            if not isinstance(item["failures"], list):
                return fail(f"baseline {arch}/{name} failures is not a list")
            if name not in known:
                return fail(f"baseline {arch}/{name} is not in ops/kernels/hsaco_gates.txt")
    counts = {a: len(data["arches"][a]["kernels"]) for a in ("gfx906", "gfx908")}
    print(f"PASS: baseline pins {counts['gfx906']} gfx906 / {counts['gfx908']} gfx908 findings")
    return 0


def check_ci_blocking():
    """The CI job must stay blocking: no continue-on-error on compile or audit, gate wired."""
    text = CI.read_text()
    match = re.search(r"\n  hsaco-upstream:\n(.*?)(?=\n  [A-Za-z][\w-]*:\s*$|\Z)", text, re.S | re.M)
    if not match:
        return fail("workflow ci.yml has no hsaco-upstream job")
    job = match[1]
    if "continue-on-error" in job:
        return fail("ci.yml hsaco-upstream job lets a step fail without failing the job")
    for needle in ("--target hsaco_upstream\n", "--target hsaco_upstream_audit"):
        if needle not in job:
            return fail("ci.yml hsaco-upstream job does not run " + needle.split()[-1])
    if "gfx908" not in job or "gfx906" not in job:
        return fail("ci.yml hsaco-upstream job does not cover gfx906 and gfx908")
    lane = LANE.read_text()
    if "--baseline" not in lane or "hsaco_upstream_baseline.json" not in lane:
        return fail("cmake/lanes/vj212.cmake audit target does not gate against the baseline")
    print("PASS: ci.yml hsaco-upstream compiles and gates both arches, blocking, no continue-on-error")
    return 0


def check_smoke(arch, tc):
    clang, bundler, objdump = tc
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp) / "smoke.bundle"
        hsaco = Path(tmp) / "smoke.hsaco"
        proc = run([clang, "-x", "hip", f"--offload-arch={arch}", "--cuda-device-only", "-nogpulib",
                    "-O3", f"--rocm-path={SHIM}", "-I", str(SHIM / "include"), "-I", str(ROOT),
                    str(ROOT / SMOKE_KERNEL), "-o", str(bundle)], cwd=ROOT)
        if proc.returncode:
            return fail(f"{arch} smoke compile failed:\n" + proc.stderr.strip()[:800])
        proc = run([bundler, "--type=o", f"--targets=hipv4-amdgcn-amd-amdhsa--{arch}",
                    f"--input={bundle}", f"--output={hsaco}", "--unbundle"])
        if proc.returncode:
            return fail(f"{arch} unbundle failed:\n" + proc.stderr.strip()[:400])
        report = Path(tmp) / "audit.json"
        proc = run([sys.executable, str(AUDIT), "--objdump", objdump, "--readobj", objdump.replace(
            "llvm-objdump", "llvm-readobj"), "--arch", arch, "--json", str(report), str(hsaco)])
        if not report.exists():
            return fail(f"{arch} audit produced no JSON:\n" + (proc.stdout + proc.stderr)[:800])
        data = json.loads(report.read_text())
        kernels = [k for c in data["code_objects"] for k in c["kernels"]]
        if not kernels:
            return fail(f"{arch} smoke object has no kernels")
        spilling = [k["name"] for k in kernels if k["private_segment_fixed_size"]]
        if spilling:
            return fail(f"{arch} smoke object spills: " + ", ".join(spilling))
        print(f"PASS: {arch} smoke object, {len(kernels)} kernels, 0 B private segment")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", action="append", choices=("gfx906", "gfx908"), default=None)
    args = parser.parse_args()
    archs = args.arch or ["gfx906", "gfx908"]

    rc = check_audit_cli() | check_blocklist() | check_baseline() | check_ci_blocking()
    tc = toolchain()
    if not tc:
        print("SKIP: no upstream clang with clang-offload-bundler + llvm-objdump installed")
        return rc
    for arch in archs:
        rc |= check_smoke(arch, tc)
    return rc


if __name__ == "__main__":
    sys.exit(main())
