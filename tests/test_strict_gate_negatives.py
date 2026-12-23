#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Negative-control proof that all six crash/safety gates fail closed.

Offline only: no gpuq, no amd-smi, no rocprof, no /dev/kfd. Every synthetic
fixture is created under VJ_GATE_TMP_ROOT (default: checkout build directory)
and removed on exit.

Gates covered (each must exit non-zero with a clear diagnostic):
  (a) s_bfe_i64 in gfx906 ISA / disassembly          (tools/vj_strict_gate.py)
  (b) ELF hidden_block_count_x vs host kernarg_bytes (tools/vj_strict_gate.py)
  (c) dispatches * M >= 2048 AQL ring overflow       (core/vj_preflight_guards.hpp)
  (d) grid_x % wg_x != 0 workitem mismatch           (core/vj_preflight_guards.hpp)
  (e) VA == 0 null device pointer upload/download    (core/vj_preflight_guards.hpp)
  (f) Tampered SHA256SUMS HSACO manifest entry       (tools/hsaco_manifest.py --verify)

Standard library only. The preflight guards are header-only host logic; this
test compiles a tiny probe against core/vj_preflight_guards.hpp with g++ so the
guard's own exit status and diagnostic are what is asserted. Synthetic .hsaco
code objects are compiled offline with hipcc and unbundled with
clang-offload-bundler.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STRICT_GATE = os.path.join(ROOT, "tools", "vj_strict_gate.py")
MANIFEST_TOOL = os.path.join(ROOT, "tools", "hsaco_manifest.py")

# Required by the lane contract: never use /tmp for synthetic inputs.
GATE_TMP_ROOT = os.environ.get("VJ_GATE_TMP_ROOT") or os.path.join(ROOT, "build")

sys.dont_write_bytecode = True

_OPTS = argparse.Namespace(hipcc="", bundler="", cxx="")

PROBE_SOURCE = r"""\
#include "core/vj_preflight_guards.hpp"
#include <cstdio>
#include <string>

using namespace vegajet::preflight_guards;

static int emit(const char* name, const GuardResult& g) {
    if (!g.ok) {
        std::fprintf(stderr, "%s: REJECTED: %s\n", name, g.why.c_str());
        return 1;
    }
    std::printf("%s: PASS\n", name);
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <gate>\\n", argv[0]);
        return 2;
    }
    const std::string mode = argv[1];
    if (mode == "c") return emit("aql_ring_overflow", check_aql_packet_count(64, 64));
    if (mode == "c-ok") return emit("aql_ring_ok", check_aql_packet_count(64, 16));
    if (mode == "d") return emit("grid_workitem_mismatch", check_batch_grid_x(128, 3));
    if (mode == "d-ok") return emit("grid_workitem_ok", check_batch_grid_x(128, 64));
    if (mode == "e-upload") return emit("va_upload", check_kfd_va(0, 4096, "upload"));
    if (mode == "e-download") return emit("va_download", check_kfd_va(0, sizeof(uint64_t), "download"));
    if (mode == "e-ok") return emit("va_ok", check_kfd_va(0x100000ULL, 4096, "upload"));
    std::fprintf(stderr, "unknown gate mode: %s\\n", mode.c_str());
    return 2;
}
"""

S_BFE_I64_HIP = r"""\
#include <hip/hip_runtime.h>
extern "C" __global__ void vj_gate_bad_bfe64(unsigned long long* p, unsigned long long x) {
    asm volatile("s_bfe_i64 s[0:1], s[2:3], 0x20" ::: "memory");
    p[threadIdx.x] = x;
}
"""

HIDDEN_ARGS_HIP = r"""\
#include <hip/hip_runtime.h>
extern "C" __global__ void vj_gate_hidden2(float* p, unsigned n) {
    unsigned bx = blockIdx.x;
    unsigned tx = threadIdx.x;
    if (bx < gridDim.x && tx < n) p[bx * blockDim.x + tx] = (float)gridDim.x;
}
"""


def _write(path, data, binary=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mode = "wb" if binary else "w"
    with open(path, mode) as fh:
        fh.write(data)


def _which(candidates):
    for cand in candidates:
        if not cand:
            continue
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return ""


def _find_hipcc():
    return _which([
        _OPTS.hipcc,
        os.environ.get("VEGAJET_HIPCC", ""),
        os.environ.get("VJ_HIPCC", ""),
        shutil.which("hipcc") or "",
        "/opt/rocm/bin/hipcc",
    ])


def _find_bundler(hipcc):
    cands = [_OPTS.bundler, os.environ.get("VEGAJET_OFFLOAD_BUNDLER", "")]
    if hipcc:
        root = os.path.dirname(os.path.dirname(os.path.realpath(hipcc)))
        cands.extend([
            os.path.join(root, "lib", "llvm", "bin", "clang-offload-bundler"),
            os.path.join(root, "llvm", "bin", "clang-offload-bundler"),
            os.path.join(root, "bin", "clang-offload-bundler"),
        ])
    cands.extend([
        shutil.which("clang-offload-bundler") or "",
        "/opt/rocm/llvm/bin/clang-offload-bundler",
    ])
    return _which(cands)


def _find_cxx():
    return _which([
        _OPTS.cxx,
        os.environ.get("CXX", ""),
        shutil.which("g++") or "",
        shutil.which("c++") or "",
        "/usr/bin/g++",
        "/usr/bin/c++",
    ])


def _run(cmd, env=None, timeout=120):
    return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)


class StrictGateNegatives(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.makedirs(GATE_TMP_ROOT, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="test_strict_gate_negatives_", dir=GATE_TMP_ROOT)
        cls.addClassCleanup(tmp.cleanup)
        cls.tmpdir = tmp.name

        cls.env = os.environ.copy()
        cls.env["TMPDIR"] = cls.tmpdir

        cls.hipcc = _find_hipcc()
        cls.bundler = _find_bundler(cls.hipcc)
        cls.cxx = _find_cxx()
        if not cls.hipcc or not cls.bundler:
            raise unittest.SkipTest(
                "hipcc / clang-offload-bundler not available for synthetic .hsaco generation")
        if not cls.cxx:
            raise unittest.SkipTest("C++ compiler not available for the preflight guard probe")

        cls._compile_probe()
        cls.bad_bfe64_hsaco = cls._compile_hsaco("bad_bfe64", S_BFE_I64_HIP)
        cls.hidden_hsaco = cls._compile_hsaco("hidden_args", HIDDEN_ARGS_HIP)

    @classmethod
    def _compile_probe(cls):
        src = os.path.join(cls.tmpdir, "preflight_probe.cpp")
        exe = os.path.join(cls.tmpdir, "preflight_probe")
        _write(src, PROBE_SOURCE)
        r = _run([cls.cxx, "-std=c++17", "-O2", "-I", ROOT, src, "-o", exe], env=cls.env)
        if r.returncode != 0:
            raise AssertionError(
                "failed to compile preflight guard probe:\n%s\n%s" % (r.stdout, r.stderr))
        cls.probe = exe

    @classmethod
    def _compile_hsaco(cls, stem, source):
        hip = os.path.join(cls.tmpdir, stem + ".hip")
        bundle = os.path.join(cls.tmpdir, stem + ".bundle")
        hsaco = os.path.join(cls.tmpdir, stem + ".hsaco")
        _write(hip, source)
        r = _run([
            cls.hipcc, "--genco", "--offload-arch=gfx906", "-O3", "-fuse-cuid=none",
            "-o", bundle, hip,
        ], env=cls.env, timeout=180)
        if r.returncode != 0:
            raise AssertionError(
                "failed to compile synthetic %s.hip:\n%s\n%s" % (stem, r.stdout, r.stderr))
        r = _run([
            cls.bundler, "--type=o", "--targets=hipv4-amdgcn-amd-amdhsa--gfx906",
            "--input=" + bundle, "--output=" + hsaco, "--unbundle",
        ], env=cls.env, timeout=120)
        if r.returncode != 0:
            raise AssertionError(
                "failed to unbundle synthetic %s.hsaco:\n%s\n%s" % (stem, r.stdout, r.stderr))
        return hsaco

    def _run_probe(self, mode):
        return _run([self.probe, mode], env=self.env, timeout=60)

    def _run_strict_gate(self, extra_args, hsaco):
        cmd = [sys.executable, "-B", STRICT_GATE, "--skip-manifest"] + list(extra_args) + [hsaco]
        return _run(cmd, env=self.env, timeout=120)

    def test_a_s_bfe_i64_gate_exits_nonzero(self):
        r = self._run_strict_gate([], self.bad_bfe64_hsaco)
        out = r.stdout + r.stderr
        self.assertNotEqual(r.returncode, 0, "strict gate accepted s_bfe_i64:\n" + out)
        self.assertIn("s_bfe_i64", out)
        self.assertIn("FAIL", out)

    def test_b_kernarg_abi_mismatch_gate_exits_nonzero(self):
        # Baseline: the synthetic kernel has hidden_block_count_x at offset 16 and passes without a map.
        ok = self._run_strict_gate([], self.hidden_hsaco)
        self.assertEqual(ok.returncode, 0, "synthetic hidden-arg kernel unexpectedly failed:\n" +
                         ok.stdout + ok.stderr)
        self.assertIn("vj_gate_hidden2", ok.stdout)

        # Red control: host kernarg_bytes=24 predicts hidden_block_count_x at align_up(24,8)=24,
        # but the ELF metadata puts it at 16 (explicit args are 12 B -> align_up(12,8)=16).
        kmap = os.path.join(self.tmpdir, "bad_kernarg.txt")
        _write(kmap, "vj_gate_hidden2=24\n")
        r = self._run_strict_gate(["--kernarg-map", kmap], self.hidden_hsaco)
        out = r.stdout + r.stderr
        self.assertNotEqual(r.returncode, 0, "strict gate accepted a kernarg ABI mismatch:\n" + out)
        self.assertIn("hidden_block_count_x offset", out)
        self.assertIn("align_up(kernarg_bytes=24,8)=24", out)
        self.assertIn("FAIL", out)

    def test_c_aql_ring_overflow_guard_exits_nonzero(self):
        r = self._run_probe("c")
        out = r.stdout + r.stderr
        self.assertNotEqual(r.returncode, 0, "AQL guard accepted dispatches*M >= 2048:\n" + out)
        self.assertIn("AQL packet preflight", out)
        self.assertIn("4096", out)
        self.assertIn("2048", out)
        self.assertEqual(self._run_probe("c-ok").returncode, 0)

    def test_d_grid_workitem_mismatch_guard_exits_nonzero(self):
        r = self._run_probe("d")
        out = r.stdout + r.stderr
        self.assertNotEqual(r.returncode, 0, "grid guard accepted grid_x % wg_x != 0:\n" + out)
        self.assertIn("grid preflight", out)
        self.assertIn("grid_x=128", out)
        self.assertIn("wg_x=3", out)
        self.assertIn("not a multiple", out)
        self.assertEqual(self._run_probe("d-ok").returncode, 0)

    def test_e_null_va_guard_exits_nonzero(self):
        for mode, op in (("e-upload", "upload"), ("e-download", "download")):
            with self.subTest(operation=op):
                r = self._run_probe(mode)
                out = r.stdout + r.stderr
                self.assertNotEqual(r.returncode, 0, "KFD VA guard accepted VA == 0:\n" + out)
                self.assertIn("VA == 0", out)
                self.assertIn(op, out)
                self.assertIn("refusing transfer", out)
        self.assertEqual(self._run_probe("e-ok").returncode, 0)

    def test_f_tampered_sha256sums_manifest_exits_nonzero(self):
        hsaco_dir = os.path.join(self.tmpdir, "manifest_fixture")
        os.makedirs(hsaco_dir, exist_ok=True)
        obj = os.path.join(hsaco_dir, "vj_fixture.hsaco")
        _write(obj, b"\x7fELF\x02\x01\x01fixture-code-object-bytes", binary=True)

        # Green: generate and verify the manifest.
        gen = _run([sys.executable, "-B", MANIFEST_TOOL, "--root", hsaco_dir], env=self.env)
        self.assertEqual(gen.returncode, 0, gen.stdout + gen.stderr)
        man = os.path.join(hsaco_dir, "SHA256SUMS")
        self.assertTrue(os.path.isfile(man), "manifest not written")
        verify_ok = _run([
            sys.executable, "-B", MANIFEST_TOOL, "--root", hsaco_dir, "--verify", "--strict-extra",
        ], env=self.env)
        self.assertEqual(verify_ok.returncode, 0, verify_ok.stdout + verify_ok.stderr)
        self.assertIn("OK", verify_ok.stdout)

        # Red: tamper the manifest digest entry so it no longer matches the code object.
        with open(man, "r", encoding="utf-8") as fh:
            line = fh.read().strip()
        fields = line.split()
        self.assertEqual(len(fields), 3, line)
        digest = fields[0]
        tampered = ("1" if digest[0] == "0" else "0") + digest[1:]
        self.assertNotEqual(tampered, digest)
        _write(man, "%s %s %s\n" % (tampered, fields[1], fields[2]))

        r = _run([
            sys.executable, "-B", MANIFEST_TOOL, "--root", hsaco_dir, "--verify",
        ], env=self.env)
        out = r.stdout + r.stderr
        self.assertNotEqual(r.returncode, 0, "manifest verifier accepted a tampered SHA256SUMS:\n" + out)
        self.assertIn("sha256", out)
        self.assertIn("!=", out)
        self.assertIn("vj_fixture.hsaco", out)


def _parse_options(argv):
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--hipcc", default="")
    ap.add_argument("--bundler", default="")
    ap.add_argument("--cxx", default="")
    known, rest = ap.parse_known_args(argv)
    return known, rest


if __name__ == "__main__":
    opts, rest = _parse_options(sys.argv[1:])
    _OPTS.hipcc = opts.hipcc
    _OPTS.bundler = opts.bundler
    _OPTS.cxx = opts.cxx
    unittest.main(argv=[sys.argv[0]] + rest, verbosity=2)
