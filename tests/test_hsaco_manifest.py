#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Checks for the single .hsaco registration manifest (cmake/hsaco_manifest.cmake).

Both code-object paths register their kernels from this one manifest: the native
hipcc path (CMakeLists.txt, gated by vj_hsaco_gate/vj_isa_scan) and the upstream-clang
path (cmake/lanes/vj212.cmake). The manifest is plain CMake, so quoting, comments,
bracket arguments and command case are decided by CMake itself, not by a text scanner.

Fast part (always, no configure): the manifest retains the pinned baseline
(tests/fixtures/hsaco_registrations.golden.json, captured from CMake's own trace of the
pre-manifest tree: 63 names, source, flags, lane) plus lane-counted additions; duplicate and malformed
registrations are hard errors; CMake syntax (quotes, '#', comments, bracket arguments)
is honoured.

Graph part (--graph, or VJ_HSACO_MANIFEST_GRAPH=1): offline configures only. No build, no
compiler or ISA step, no device access: GPU tools are inert stubs that exit 99 if ever run.
Native gfx906/gfx908: all registered hsaco_* targets exist and `vegajet_hsacos` depends on every one
(lane kernels included); every compile command carries the registered source and flags;
the universal.cmake self-check passes and fires on a wrong source; a stray, unregistered
vj_add_hsaco() fails. Upstream gfx906/gfx908 (needs a clang >= 19, else SKIP): all but
the 4 blocked targets built, in manifest order, with the registered flags; a duplicate entry
fails both consumers.

Standard library only. Usage: python3 tests/test_hsaco_manifest.py [--graph]
"""
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = json.loads((ROOT / "tests" / "fixtures" / "hsaco_registrations.golden.json").read_text())
EXPECTED = GOLDEN["entries"]
BLOCKED = GOLDEN["blocked"]
CMAKE = os.environ.get("VJ_CMAKE") or shutil.which("cmake")
NINJA = shutil.which("ninja")
LISTER = ROOT / "cmake" / "hsaco_manifest_list.cmake"
MANIFEST = ROOT / "cmake" / "hsaco_manifest.cmake"
REGISTRY = ROOT / "cmake" / "hsaco_registry.cmake"
GRAPH = "--graph" in sys.argv or os.environ.get("VJ_HSACO_MANIFEST_GRAPH") == "1"
if "--graph" in sys.argv:
    sys.argv.remove("--graph")


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def list_manifest(manifest=MANIFEST, root=ROOT):
    """Run the manifest through real CMake and return (rc, entries, stderr)."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "list.tsv"
        proc = run([CMAKE, f"-DVJ_HSACO_MANIFEST={manifest}", f"-DVJ_HSACO_ROOT={root}",
                    f"-DVJ_HSACO_LIST_OUT={out}", "-P", str(LISTER)])
        entries = []
        if proc.returncode == 0:
            for line in out.read_text().splitlines():
                name, src, lane, flags, when, missing = line.split("\t")
                entries.append({"name": name, "src": src, "lane": lane,
                                "flags": flags.split(";") if flags else [],
                                "when_exists": when.split(";") if when else [],
                                "missing_message": missing})
        return proc.returncode, entries, proc.stderr


def fixture_manifest(tmp, body):
    path = Path(tmp) / "fixture_manifest.cmake"
    path.write_text(f'include("{REGISTRY}")\n{body}\n')
    return path


@unittest.skipUnless(CMAKE, "SKIP: cmake not installed (a missing toolchain is not a pass)")
class ManifestContent(unittest.TestCase):
    def test_matches_pinned_registrations(self):
        rc, entries, err = list_manifest()
        self.assertEqual(rc, 0, err)
        got = [{k: e[k] for k in ("name", "src", "flags", "lane")} for e in entries]
        # the 63 pre-existing registrations stay pinned exactly; the DS41 split objects (lane ds41_step0) and the
        # three DS41 large-M prefill objects are additive and pinned by lane count in test_lane_counts
        by_name = {e["name"]: e for e in got}
        for want in EXPECTED:
            self.assertIn(want["name"], by_name, want["name"])
            self.assertEqual(by_name[want["name"]], want, want["name"])

    def test_lane_counts(self):
        _, entries, _ = list_manifest()
        lanes = {}
        for e in entries:
            lanes[e["lane"]] = lanes.get(e["lane"], 0) + 1
        self.assertEqual(lanes, {"root": 72, "qwen4exp": 2, "sub4_universal": 1,
                                 "vj304": 1, "vj305": 1, "vm_moe_iq": 1, "ds41_step0": 300})

    def test_publish_requires_exact_gate_receipts(self):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry = root / 'registry'
            registry.write_text('foo.hsaco\n')
            (root / 'foo.hsaco').write_bytes(b'good')
            receipt = root / 'foo.txt'
            receipt.write_text(hashlib.sha256(b'good').hexdigest() + ' 4 foo.hsaco\n')
            cmd = [sys.executable, str(ROOT / 'tools/hsaco_manifest.py'), '--root', tmp,
                   '--publish-receipts', tmp, '--registry', str(registry)]
            self.assertEqual(run(cmd).returncode, 0)
            manifest = root / 'SHA256SUMS'
            original = manifest.read_bytes()
            (root / 'foo.hsaco').write_bytes(b'evil')
            self.assertNotEqual(run(cmd).returncode, 0)
            (root / 'foo.hsaco').write_bytes(b'good')
            (root / 'extra.hsaco').write_bytes(b'extra')
            self.assertNotEqual(run(cmd).returncode, 0)
            (root / 'extra.hsaco').unlink()
            receipt.unlink()
            self.assertNotEqual(run(cmd).returncode, 0)
            self.assertEqual(manifest.read_bytes(), original)

    def test_selectable_ds41_objects(self):
        _, entries, _ = list_manifest()
        registered = {e['name']: e for e in entries if all((ROOT / path).exists() for path in e['when_exists'])}
        sources = [ROOT / 'core/vm_engine.cpp', ROOT / 'core/vm_ds41_dispatch.hpp',
                   *(ROOT / 'core').glob('ds41*.hpp'), *(ROOT / 'ops/kernels').glob('vj_ds41*.hpp')]
        selected = {name for p in sources for name in re.findall(
            r'"/?(vj_ds41_\w+)\.hsaco"', p.read_text(encoding='utf-8'))}
        self.assertFalse(selected - registered.keys(), selected - registered.keys())
        for m in (4, 12):
            woa = registered[f'vj_ds41_verify_woa_v2_m{m}']
            self.assertIn(f'-DVJ_WOA_V2_MAXM={m}', woa['flags'])
        for retired in ('vj_ds41_raw_wob_mega_160', 'vj_ds41_sol_dual_chain'):
            self.assertNotIn(retired, selected)
            self.assertNotIn(retired, registered)

    def test_compact_and_q2_objects(self):
        _, entries, _ = list_manifest()
        by_name = {e["name"]: e for e in entries if e["lane"] == "ds41_step0"}
        self.assertIn("-DVJ_Q2_MOE_BUILD=1", by_name["vj_ds41_k7_q2_moe"]["flags"])
        for m in (4, 6):
            gu = by_name[f"vj_ds41_verify_gu_m{m}_compact"]
            down = by_name[f"vj_ds41_verify_down_m{m}_q2"]
            for entry in (gu, down):
                self.assertIn(f"-DVJ_VERIFY_MAXM={m}", entry["flags"])
            self.assertIn("-DVJ_Q2_MOE_BUILD=1", down["flags"])

    def test_conditions_resolve_in_this_tree(self):
        """Every WHEN_EXISTS marker and every source exists, so all 63 build natively today."""
        _, entries, _ = list_manifest()
        for e in entries:
            self.assertTrue((ROOT / e["src"]).is_file(), e["src"])
            for marker in e["when_exists"]:
                self.assertTrue((ROOT / marker).is_file(), marker)
        universal = next(e for e in entries if e["name"] == "vj_universal_vm")
        self.assertIn("vj_universal_vm.hip is missing", universal["missing_message"])

    def test_blocklist_is_registered_names(self):
        names = {e["name"] for e in EXPECTED}
        self.assertEqual(len(BLOCKED), 4)
        self.assertTrue(set(BLOCKED) <= names)


@unittest.skipUnless(CMAKE, "SKIP: cmake not installed (a missing toolchain is not a pass)")
class ManifestErrors(unittest.TestCase):
    def check(self, body, rc_ok, pattern=None):
        with tempfile.TemporaryDirectory() as tmp:
            rc, entries, err = list_manifest(fixture_manifest(tmp, body))
        if rc_ok:
            self.assertEqual(rc, 0, err)
        else:
            self.assertNotEqual(rc, 0, "expected a CMake error")
            self.assertRegex(err, re.compile(pattern, re.S))
            self.assertIn("fixture_manifest.cmake", err, "error must point at the manifest")
        return entries

    def test_duplicate_is_an_explicit_error(self):
        self.check("vj_hsaco_register(NAME real SRC ops/r.hip LANE root)\n"
                   "vj_hsaco_register(NAME real SRC ops/other.hip LANE root)\n",
                   False, r"duplicate.*'real'")

    def test_duplicate_across_lanes_is_an_error(self):
        self.check("vj_hsaco_register(NAME real SRC ops/r.hip LANE root)\n"
                   "vj_hsaco_register(NAME real SRC ops/r.hip LANE vj304)\n",
                   False, r"duplicate.*'real'")

    def test_missing_source(self):
        self.check("vj_hsaco_register(NAME real LANE root)", False, r"malformed.*SRC")

    def test_missing_name(self):
        self.check("vj_hsaco_register(SRC ops/r.hip LANE root)", False, r"malformed.*NAME")

    def test_missing_lane(self):
        self.check("vj_hsaco_register(NAME real SRC ops/r.hip)", False, r"malformed.*LANE")

    def test_keyword_without_value(self):
        self.check("vj_hsaco_register(NAME SRC ops/r.hip LANE root)", False, r"malformed.*NAME")

    def test_positional_arguments_are_rejected(self):
        # The old call form (<name> <src> flags...) must not be accepted by the manifest.
        self.check("vj_hsaco_register(real ops/r.hip -O2)", False, r"malformed.*unexpected")

    def test_unknown_lane(self):
        self.check("vj_hsaco_register(NAME real SRC ops/r.hip LANE no_such_lane)",
                   False, r"unknown lane 'no_such_lane'")

    def test_non_identifier_name(self):
        self.check("vj_hsaco_register(NAME 1bad-name SRC ops/r.hip LANE root)",
                   False, r"not a valid identifier")

    def test_name_from_variable_is_expanded_by_cmake(self):
        # Real CMake semantics: a variable name is evaluated, not rejected as 'not literal'.
        entries = self.check("set(_n real)\nvj_hsaco_register(NAME ${_n} SRC ops/r.hip LANE root)", True)
        self.assertEqual([e["name"] for e in entries], ["real"])

    def test_absolute_or_parent_source(self):
        self.check("vj_hsaco_register(NAME a SRC /etc/passwd LANE root)", False, r"relative")
        self.check("vj_hsaco_register(NAME a SRC ../x.hip LANE root)", False, r"relative")

    def test_empty_manifest_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, _, err = list_manifest(fixture_manifest(tmp, ""))
        self.assertNotEqual(rc, 0)
        self.assertRegex(err, re.compile(r"no .*registered", re.S))

    def test_cmake_syntax_is_honoured(self):
        body = (
            "# vj_hsaco_register(NAME fake SRC ops/f.hip LANE root)\n"
            "#[[ vj_hsaco_register(NAME fake2 SRC ops/f.hip LANE root) ]]\n"
            "VJ_HSACO_REGISTER(NAME real SRC ops/r.hip LANE root   # trailing comment\n"
            "    FLAGS -O2 \"-DVALUE=a # b\" [=[-DBR=x]y]=] -x hip)\n"
            "vj_hsaco_register (NAME spaced SRC ops/s.hip LANE root)\n"
            'message(STATUS "vj_hsaco_register(NAME inert SRC ops/i.hip LANE root)")\n')
        entries = self.check(body, True)
        self.assertEqual([e["name"] for e in entries], ["real", "spaced"])
        self.assertEqual(entries[0]["flags"], ["-O2", "-DVALUE=a # b", "-DBR=x]y", "-x", "hip"])

    def test_registration_order_is_call_order(self):
        entries = self.check("vj_hsaco_register(NAME b SRC ops/b.hip LANE root)\n"
                             "vj_hsaco_register(NAME a SRC ops/a.hip LANE vj304)\n", True)
        self.assertEqual([e["name"] for e in entries], ["b", "a"])


def stub_tools(tmp):
    stub = Path(tmp) / "rocm-stub"
    for rel in ("bin/hipcc", "llvm/bin/clang-offload-bundler", "llvm/bin/llvm-objdump",
                "llvm/bin/llvm-readobj"):
        p = stub / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('#!/bin/sh\necho "inert stub must never run: $0" >&2\nexit 99\n')
        p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return stub


def upstream_clang_dir():
    cand = [os.environ.get("VJ_UPSTREAM_CLANG_DIR")]
    cand += [str(Path(shutil.which(n)).resolve().parent) for n in
             ("clang-22", "clang-21", "clang-20", "clang-19", "clang") if shutil.which(n)]
    for d in filter(None, cand):
        for n in ("clang-22", "clang-21", "clang-20", "clang-19", "clang"):
            exe = Path(d) / n
            if exe.exists():
                m = re.search(r"clang version ([0-9]+)", run([str(exe), "--version"]).stdout)
                if m and int(m[1]) >= 19:
                    return d
    return None


def configure(src, build, *args, env_path=None):
    env = dict(os.environ, CCACHE_DISABLE="1")
    env["PATH"] = "/usr/bin:/bin:" + (env_path or env["PATH"])
    return run([CMAKE, "-S", str(src), "-B", str(build), "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
                *args], env=env)


def ninja(build, *args):
    return run([NINJA, "-C", str(build), *args]).stdout


def compile_segment(commands, marker):
    """Tokens of the one `&&`-joined compile step (the segment containing `marker`) of a ninja command line."""
    import shlex
    segs = []
    for c in commands:
        tokens = shlex.split(c)
        cur = []
        for t in tokens + ["&&"]:
            if t == "&&":
                segs.append(cur)
                cur = []
            else:
                cur.append(t)
    hits = [seg for seg in segs if marker in seg]
    return hits


def copy_tree(tmp):
    dst = Path(tmp) / "tree"
    shutil.copytree(ROOT, dst, ignore=shutil.ignore_patterns("build", ".git", "__pycache__"))
    return dst


@unittest.skipUnless(GRAPH, "SKIP: graph checks run with --graph / VJ_HSACO_MANIFEST_GRAPH=1")
@unittest.skipUnless(CMAKE and NINJA, "SKIP: cmake/ninja not installed")
class NativeGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rc, cls.entries, err = list_manifest()
        if rc:
            raise AssertionError(err)
        cls.tmp = tempfile.mkdtemp(prefix="vj-manifest-native-")
        cls.stub = stub_tools(cls.tmp)
        cls.build = {}
        for arch in ("gfx906", "gfx908"):
            b = Path(cls.tmp) / f"native-{arch}"
            proc = configure(ROOT, b, "-DVEGAJET_CPU_ONLY=OFF", f"-DVEGAJET_GFX_ARCH={arch}",
                             f"-DVEGAJET_ROCM_PATH={cls.stub}")
            assert proc.returncode == 0, proc.stdout + proc.stderr
            cls.build[arch] = (b, proc.stdout + proc.stderr)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_every_registration_has_a_target_and_is_in_the_aggregate(self):
        want = {f"hsaco_{e['name']}" for e in self.entries}
        for arch, (b, _) in self.build.items():
            targets = {l.split(":")[0] for l in ninja(b, "-t", "targets", "all").splitlines()
                       if l.startswith("hsaco_") and l.endswith(": phony")}
            # Explicit copy target, not a second compilation or aggregate member.
            alias = "hsaco_vj_ling_ffn_pre_gu_w4"
            self.assertEqual(targets, want | {alias}, arch)
            self.assertIn("copy_if_different", ninja(b, "-t", "commands", alias), arch)
            q = ninja(b, "-t", "query", "vegajet_hsacos").splitlines()
            direct = {l.strip() for l in q if l.strip().startswith("hsaco_")}
            self.assertEqual(direct, want, f"{arch}: vegajet_hsacos must depend on every registration")

    def test_aggregate_feeds_layer_test_not_host_cli(self):
        # The host CLI was deliberately decoupled from the full HSACO build (1f1c8fd).
        for arch, (b, _) in self.build.items():
            self.assertIn("vegajet_hsacos", ninja(b, "-t", "query", "vegajet_layer_test"), arch)
            self.assertNotIn("vegajet_hsacos", ninja(b, "-t", "query", "vegajet"), arch)

    def test_compile_commands_carry_source_and_flags(self):
        for arch, (b, _) in self.build.items():
            for e in self.entries:
                cmds = ninja(b, "-t", "commands", f"hsaco_{e['name']}").splitlines()
                hip = compile_segment(cmds, "--genco")
                self.assertEqual(len(hip), 1, e["name"])
                tok = hip[0]
                self.assertIn(f"--offload-arch={arch}", tok)
                i = tok.index("-I")
                o = tok.index("-o")
                self.assertEqual(tok[i + 2:o], e["flags"], e["name"])
                self.assertEqual(len(tok), o + 3, e["name"])
                self.assertTrue(tok[o + 2].endswith("/" + e["src"]), e["name"])
                self.assertIn(f"{e['name']}.hsaco", " ".join(cmds))
                gate = [c for c in cmds if "vj_hsaco_gate" in c and "vj_isa_scan" not in c]
                scan = [c for c in cmds if "vj_isa_scan" in c]
                self.assertTrue(gate and scan, f"gate and ISA scan commands present for {e['name']}")

    def test_universal_self_check_passes_and_fires(self):
        for arch, (_, log) in self.build.items():
            self.assertNotIn("does not register target vj_universal_vm", " ".join(log.split()), arch)
        with tempfile.TemporaryDirectory() as tmp:
            tree = copy_tree(tmp)
            man = tree / "cmake" / "hsaco_manifest.cmake"
            text = man.read_text()
            self.assertEqual(len(re.findall(r"SRC ops/kernels/vj_universal_vm\.hip", text)), 2)
            # point the promoted target at another existing source: the self-check must warn
            fixed = re.sub(r"(NAME vj_universal_vm\s+SRC )ops/kernels/vj_universal_vm\.hip",
                           r"\1ops/kernels/vj_vm_gemm.hip", text, count=1)
            self.assertNotEqual(fixed, text, "fixture edit did not apply")
            man.write_text(fixed)
            stub = stub_tools(tmp)
            proc = configure(tree, Path(tmp) / "b", "-DVEGAJET_CPU_ONLY=OFF", f"-DVEGAJET_ROCM_PATH={stub}")
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("does not register target vj_universal_vm", " ".join((proc.stdout + proc.stderr).split()))

    def test_stray_unregistered_call_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree = copy_tree(tmp)
            (tree / "cmake" / "lanes" / "zz_stray.cmake").write_text(
                "if(NOT VEGAJET_CPU_ONLY)\n    vj_add_hsaco(vj_stray ops/kernels/vj_kfd_base.hip)\nendif()\n")
            stub = stub_tools(tmp)
            proc = configure(tree, Path(tmp) / "b", "-DVEGAJET_CPU_ONLY=OFF", f"-DVEGAJET_ROCM_PATH={stub}")
            self.assertNotEqual(proc.returncode, 0)
            self.assertRegex(proc.stdout + proc.stderr, re.compile(r"vj_stray.*not\s+registered\s+in\s+cmake/hsaco_manifest\.cmake", re.S))

    def test_duplicate_manifest_entry_fails_native_configure(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree = copy_tree(tmp)
            with open(tree / "cmake" / "hsaco_manifest.cmake", "a") as f:
                f.write("vj_hsaco_register(NAME vj_kfd_base SRC ops/kernels/vj_kfd_base.hip LANE root)\n")
            stub = stub_tools(tmp)
            proc = configure(tree, Path(tmp) / "b", "-DVEGAJET_CPU_ONLY=OFF", f"-DVEGAJET_ROCM_PATH={stub}")
            self.assertNotEqual(proc.returncode, 0)
            self.assertRegex(proc.stdout + proc.stderr, re.compile(r"duplicate.*'vj_kfd_base'", re.S))


@unittest.skipUnless(GRAPH, "SKIP: graph checks run with --graph / VJ_HSACO_MANIFEST_GRAPH=1")
@unittest.skipUnless(CMAKE and NINJA, "SKIP: cmake/ninja not installed")
class UpstreamGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clang_dir = upstream_clang_dir()
        if not cls.clang_dir:
            raise unittest.SkipTest("SKIP: no upstream clang >= 19 (a missing toolchain is not a pass)")
        cls.tmp = tempfile.mkdtemp(prefix="vj-manifest-upstream-")
        cls.stub = stub_tools(cls.tmp)
        cls.path = f"{cls.clang_dir}:/usr/bin:{cls.stub}/llvm/bin"

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def cfg(self, src, arch):
        b = Path(tempfile.mkdtemp(prefix=f"up-{arch}-", dir=self.tmp))
        proc = configure(src, b, "-DVEGAJET_CPU_ONLY=ON", "-DVEGAJET_HSACO_ONLY=ON",
                         f"-DVEGAJET_GFX_ARCH={arch}", env_path=self.path)
        return b, proc

    def test_built_and_blocked_sets_and_flags(self):
        rc, entries, err = list_manifest()
        self.assertEqual(rc, 0, err)
        built = [e for e in entries if e["name"] not in BLOCKED]
        self.assertEqual(len(built), len(entries) - len(BLOCKED))
        for arch in ("gfx906", "gfx908"):
            b, proc = self.cfg(ROOT, arch)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            lines = (b / "hsaco" / arch / "targets.txt").read_text().splitlines()
            self.assertIn(f"{len(built)} built, {len(BLOCKED)} skipped", lines[0])
            self.assertEqual(lines[1], "# skipped: " + " ".join(BLOCKED))
            self.assertEqual(lines[2:], [e["name"] for e in built], "manifest order")
            targets = {l.split(":")[0] for l in ninja(b, "-t", "targets", "all").splitlines()
                       if l.startswith("upstream_")}
            self.assertEqual(targets, {f"upstream_{e['name']}" for e in built}, arch)
            for e in built:
                cmds = ninja(b, "-t", "commands", f"upstream_{e['name']}").splitlines()
                hip = compile_segment(cmds, "hip")
                hip = [t for t in hip if "--cuda-device-only" in t]
                self.assertEqual(len(hip), 1, e["name"])
                tok = hip[0]
                self.assertIn(f"--offload-arch={arch}", tok)
                o = tok.index("-o")
                self.assertTrue(tok[o + 2].endswith("/" + e["src"]), e["name"])
                self.assertEqual(tok[o + 3:], e["flags"], e["name"])

    def test_duplicate_manifest_entry_fails_upstream_configure(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree = copy_tree(tmp)
            with open(tree / "cmake" / "hsaco_manifest.cmake", "a") as f:
                f.write("vj_hsaco_register(NAME vj_kfd_base SRC ops/kernels/vj_kfd_base.hip LANE root)\n")
            b, proc = self.cfg(tree, "gfx906")
            self.assertNotEqual(proc.returncode, 0)
            self.assertRegex(proc.stdout + proc.stderr, re.compile(r"duplicate.*'vj_kfd_base'", re.S))


if __name__ == "__main__":
    unittest.main(verbosity=2)
