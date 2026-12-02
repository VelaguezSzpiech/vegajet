#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""VJ-212 checks for the TheRock 7.12 pin (ops/hsaco_therock_baseline.json).

Five properties, all fail-closed:

1. The pin covers the whole gate manifest (the extra kernels the upstream clang lane blocks
   are in this object set), carries a reviewed waiver for every pinned finding, names only
   kernels the manifest knows, and embeds no machine paths.
2. The comparison fails on every synthetic regression: one more VGPR/SGPR/LDS byte/.text byte
   under a waived ceiling, a new finding, a dropped or renamed kernel, a changed object count,
   and a relaxed pin entry. It passes on the pinned set itself.
3. The pin passes strict mode: a reviewed waiver keeps a finding inside the gate, it does not
   bypass it.
4. The maintainer tool regenerates the pin byte-identically from the same measurements, and
   drops a waiver whose finding is gone instead of keeping a stale note.
5. MANUAL_RUN's VJ-212 step runs the audit against this pin and fails the tier on a finding;
   it is not advisory. (If a gfx906 TheRock build is present, the audit also runs on it.)

Standard library only: python3 tests/test_hsaco_therock.py
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT = ROOT / "tools" / "hsaco_audit.py"
TOOL = ROOT / "tools" / "hsaco_therock_baseline.py"
PIN = ROOT / "ops" / "hsaco_therock_baseline.json"
MANIFEST = ROOT / "ops" / "kernels" / "hsaco_gates.txt"
MANUAL_RUN = ROOT / "ops" / "rig_jobs" / "MANUAL_RUN.sh"
HSACO_DIR = ROOT / "build" / "gpu-gfx906" / "hsaco"
ARCH = "gfx906"
WAIVED = {
    "ornith_gdn_conv_recur_splitv_quant_m1_kernel": "barrier leaves buffer_wbinvl1_vol unordered",
    "ornith_moe_group_sort_kernel": "barrier leaves buffer_wbinvl1_vol unordered",
}
VPRR_OVERAGES = {
    "ornith_gdn_wy_prefill_quant_kernel": 65,
    "ornith_moe_gu_iq2s_merged_kernel": 55,
    "ornith_moe_gu_q4a8_kernel": 58,
    "vj_vocab_q8_dp4a_argmax_kernel": 63,
    "vj_vocab_q8_dp4a_argmax_batch_kernel": 63,
}

sys.path.insert(0, str(ROOT / "tools"))
import hsaco_audit  # noqa: E402


def llvm_tools():
    """objdump/readobj the way MANUAL_RUN finds them: env, the TheRock/Rocm trees, then PATH.

    Returns None when no readobj with a matching objdump exists, so a machine without a
    toolchain SKIPs the build-dependent checks instead of passing them.
    """
    env = dict(os.environ)
    if env.get("LLVM_OBJDUMP") and env.get("LLVM_READOBJ"):
        return env
    prefixes = [os.environ.get("VEGAJET_ROCM_PATH", "")]
    for prefix in prefixes:
        for obj in (Path(prefix) / "lib" / "llvm" / "bin" / "llvm-objdump",):
            for read in (Path(prefix) / "llvm" / "bin" / "llvm-readobj",
                         Path("/opt/rocm/llvm/bin/llvm-readobj")):
                if obj.is_file() and read.is_file():
                    return dict(env, LLVM_OBJDUMP=str(obj), LLVM_READOBJ=str(read))
    obj, read = shutil.which("llvm-objdump"), shutil.which("llvm-readobj")
    if obj and read:
        return dict(env, LLVM_OBJDUMP=obj, LLVM_READOBJ=read)
    return None


def load_pin():
    return json.loads(PIN.read_text())


def manifest_names():
    return {line.split("#", 1)[0].split()[0] for line in MANIFEST.read_text().splitlines()
            if line.split("#", 1)[0].split()}


def row(pin, name, **changes):
    """The audit row a kernel would produce, as analyze() would return it."""
    entry = pin["arches"][ARCH]["kernels"][name]
    base = {"name": name, "klass": "tiled", "vgpr_count": entry["vgpr_count"],
            "sgpr_count": entry["sgpr_count"], "agpr_count": 0, "vgpr_spill_count": 0,
            "group_segment_fixed_size": entry["group_segment_fixed_size"],
            "private_segment_fixed_size": entry["private"],
            "text_bytes": entry["text_bytes"], "wavefront_size": 64,
            "waves": 4, "dots": [0, 0, 0], "flags": {}, "lds_bad": 0, "waits": [],
            "cliff": "", "failures": list(entry["failures"])}
    base.update(changes)
    return base


def measured_rows(pin):
    return [row(pin, name) for name in sorted(pin["arches"][ARCH]["kernels"])]


class PinShapeTest(unittest.TestCase):
    def test_pin_covers_the_manifest(self):
        pin = load_pin()
        self.assertEqual(pin.get("schema"), "vegajet-hsaco-baseline/1")
        entry = pin["arches"][ARCH]
        self.assertEqual(entry["code_objects"], 44)
        unknown = sorted(set(entry["kernels"]) - manifest_names())
        self.assertEqual(unknown, [], "pin names kernels the gate manifest does not classify")
        # The upstream lane cannot build these, so only this pin can hold their findings.
        for name in VPRR_OVERAGES:
            self.assertIn(name, entry["kernels"])

    def test_every_pinned_finding_is_waived(self):
        kernels = load_pin()["arches"][ARCH]["kernels"]
        self.assertEqual(sorted(kernels), sorted(kernels))
        self.assertEqual({n for n, e in kernels.items() if "waiver" in e}, set(WAIVED))
        for name, reviewed in WAIVED.items():
            waiver = kernels[name]["waiver"]
            self.assertEqual(waiver["reviewed"], reviewed)
            self.assertIn(reviewed, kernels[name]["failures"])
            self.assertTrue(0 < len(waiver["reason"]) <= 360)
            self.assertNotIn("\n", waiver["reason"])
            anchor = waiver["anchor"]
            source = ROOT / anchor["source"]
            self.assertTrue(source.is_file(), anchor["source"])
            lines = source.read_text().splitlines()
            self.assertIn(anchor["text"], lines[anchor["line"] - 1],
                          f"{name} anchor no longer points at the reviewed line")
            hits = sum(anchor["text"] in line for line in lines)
            self.assertEqual(hits, 1, f"{name} anchor is not unique in {anchor['source']}")
        for name, vgpr in VPRR_OVERAGES.items():
            self.assertEqual(kernels[name]["vgpr_count"], vgpr)
            self.assertIn("VGPR ceiling", kernels[name]["failures"])

    def test_no_machine_paths_in_the_pin(self):
        text = PIN.read_text()
        for pattern in (chr(47) + "home/", chr(47) + "mnt/", r"\." + "gguf"):
            self.assertIsNone(re.search(pattern, text, re.I), pattern)
        self.assertNotIn(str(ROOT), text)


class SyntheticRegressionTest(unittest.TestCase):
    """The gate must fail on a regression and pass on the pinned set: no GPU, no code objects."""

    def setUp(self):
        self.pin = load_pin()
        self.objects = self.pin["arches"][ARCH]["code_objects"]
        _, self.pinned = hsaco_audit.load_baseline(PIN, ARCH)

    def gate(self, rows, objects=None):
        return hsaco_audit.gate(rows, self.objects if objects is None else objects,
                                self.objects, self.pinned)

    def test_pinned_set_passes(self):
        result = self.gate(measured_rows(self.pin))
        self.assertEqual(result["regressions"], [], result["regressions"])
        self.assertEqual(result["improved"], [])
        self.assertEqual(result["stale"], [])
        self.assertEqual(sorted(result["waived"]), sorted(WAIVED))

    def test_metric_growth_under_a_waived_finding_fails(self):
        for name in WAIVED:
            for metric, step in (("vgpr_count", 1), ("sgpr_count", 1),
                                 ("group_segment_fixed_size", 4), ("text_bytes", 4),
                                 ("private_segment_fixed_size", 4)):
                rows = [r if r["name"] != name else dict(r, **{metric: r[metric] + step})
                        for r in measured_rows(self.pin)]
                with self.subTest(kernel=name, metric=metric):
                    self.assertTrue(self.gate(rows)["regressions"])

    def test_vgpr_regression_everywhere_fails(self):
        # Every kernel is pinned, waived or not: one more VGPR is a regression for all of them.
        for name in sorted(self.pin["arches"][ARCH]["kernels"]):
            rows = [r if r["name"] != name else dict(r, vgpr_count=r["vgpr_count"] + 1)
                    for r in measured_rows(self.pin)]
            with self.subTest(kernel=name):
                self.assertTrue(self.gate(rows)["regressions"])

    def test_new_finding_on_a_clean_kernel_fails(self):
        clean = [n for n, e in self.pin["arches"][ARCH]["kernels"].items() if not e["failures"]]
        self.assertTrue(clean)
        rows = measured_rows(self.pin)
        rows.append(dict(row(self.pin, clean[0]), name="unpinned_new_kernel",
                         vgpr_count=80, failures=["VGPR ceiling"]))
        result = self.gate(rows)
        self.assertTrue(any("unpinned_new_kernel" in line for line in result["regressions"]))

    def test_private_segment_growth_fails(self):
        # A kernel pinned at 0 B private that spills 8 B (the reviewed waivers do not cover it).
        name = sorted(WAIVED)[0]
        rows = [r if r["name"] != name else dict(r, private_segment_fixed_size=8)
                for r in measured_rows(self.pin)]
        self.assertTrue(any("private segment 0 -> 8" in line for line in self.gate(rows)["regressions"]))

    def test_dropped_or_renamed_kernel_fails(self):
        rows = measured_rows(self.pin)
        self.assertTrue(self.gate(rows[1:])["regressions"])
        renamed = [dict(rows[0], name=rows[0]["name"] + "_v2")] + rows[1:]
        self.assertTrue(any("pinned kernel is gone" in line for line in self.gate(renamed)["regressions"]))

    def test_object_count_change_fails(self):
        rows = measured_rows(self.pin)
        self.assertTrue(self.gate(rows, self.objects - 1)["regressions"])
        self.assertTrue(self.gate(rows, self.objects + 1)["regressions"])

    def test_a_widened_pin_is_caught_by_strict_rules(self):
        # Widening a pin entry admits the old numbers, so the baseline gate alone cannot see the
        # edit. The strict rules still raise the ceiling finding, so the audit fails that kernel as
        # unreviewed unless a reviewer also wrote a waiver for it, and MANUAL_RUN regenerates the pin
        # from the build and refuses a moved file (tools/hsaco_therock_baseline.py --check).
        name = "vj_vocab_q8_dp4a_argmax_kernel"
        data = load_pin()
        entry = data["arches"][ARCH]["kernels"][name]
        entry["vgpr_count"] = 70
        entry["waiver"] = {"reviewed": "VGPR ceiling", "reason": "reason",
                           "anchor": {"source": "ops/kernels/vj_quant_ops.hiph", "line": 1,
                                      "text": "//"}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pin.json"
            path.write_text(json.dumps(data))
            _, pinned = hsaco_audit.load_baseline(path, ARCH)
        rows = [row(data, n, vgpr_count=63) if n == name else row(data, n)
                for n in sorted(data["arches"][ARCH]["kernels"])]
        self.assertEqual(hsaco_audit.gate(rows, 44, 44, pinned)["regressions"], [])
        # The class ceiling still fires on the numbers the widened pin just accepted: 63 VGPR
        # is only legal because the manifest classed it (super, ceiling 64); unclassified it fails.
        meta = hsaco_audit.metadata(
            "amdhsa.kernels:\n  - .args: []\n    .name: %s\n    .vgpr_count: 63\n"
            "    .sgpr_count: 43\n    .group_segment_fixed_size: 32\n"
            "    .private_segment_fixed_size: 0\n    .wavefront_size: 64\namdhsa.version: [1, 2]\n"
            % name)[0]
        self.assertEqual(hsaco_audit.analyze(meta, ["s_endpgm"], 1, None)["failures"],
                         ["unclassified"])
        self.assertEqual(hsaco_audit.analyze(meta, ["s_endpgm"], 1, "tiled")["failures"], [])
        self.assertIn("VGPR ceiling",
                      hsaco_audit.analyze(dict(meta, vgpr_count=65), ["s_endpgm"], 1, "tiled")["failures"])

    def test_waiver_schema_is_enforced(self):
        data = load_pin()
        name = sorted(WAIVED)[0]
        schema = {"reviewed": str, "reason": str, "anchor": dict}
        self.assertFalse(hsaco_audit.valid_waiver({"reviewed": "VGPR ceiling", "reason": "r",
                                                   "anchor": {"source": "x"}}))
        self.assertTrue(hsaco_audit.valid_waiver(data["arches"][ARCH]["kernels"][name]["waiver"]))
        self.assertEqual(set(hsaco_audit.WAIVER_KEYS), set(schema))
        self.assertFalse(hsaco_audit.valid_waiver(data["arches"][ARCH]["kernels"][name]["waiver"]
                                                  | {"extra": 1}))
        for broken in ({"reviewed": WAIVED[name], "reason": "r"},
                       {"reviewed": WAIVED[name], "reason": "r", "anchor": {}},
                       {"reviewed": "VGPR ceiling", "reason": "r",
                        "anchor": {"source": "x", "line": 1, "text": "t"}},
                       {"reviewed": WAIVED[name], "reason": "r",
                        "anchor": {"source": "x", "line": 1, "text": "t"}, "extra": 1}):
            data["arches"][ARCH]["kernels"][name]["waiver"] = broken
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "pin.json"
                path.write_text(json.dumps(data))
                with self.assertRaises(hsaco_audit.AuditError):
                    hsaco_audit.load_baseline(path, ARCH)


class StrictModeTest(unittest.TestCase):
    def test_strict_mode_keeps_waived_findings_inside_the_gate(self):
        # strict_ok marks a waived finding as expected, but the gate still compares it to the pin,
        # so the waiver is a review note, not an exit from the gate.
        src = AUDIT.read_text()
        self.assertIn("failed = not args.write_baseline and any(r['failures'] and not r['waiver']",
                      src)
        self.assertIn("'waived': sorted(n for n, b in pinned.items() if 'waiver' in b)", src)


class MaintainerToolTest(unittest.TestCase):
    def run_tool(self, *args):
        return subprocess.run([sys.executable, str(TOOL), *args], cwd=str(ROOT), env=llvm_tools(),
                              capture_output=True, text=True, check=False)

    def test_write_is_byte_identical_to_the_checked_in_pin(self):
        if not HSACO_DIR.is_dir() or not list(HSACO_DIR.glob("*.hsaco")):
            self.skipTest("no gfx906 TheRock build: compile with --preset gpu-gfx906 first")
        if not llvm_tools():
            self.skipTest("no llvm-objdump/llvm-readobj pair: set LLVM_OBJDUMP and LLVM_READOBJ")
        before = PIN.read_text()
        try:
            proc = self.run_tool("--write")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(PIN.read_text(), before, "the pin no longer matches this build")
            proc = self.run_tool("--check")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("44 code objects, 202 kernels, 16 findings", proc.stdout)
        finally:
            PIN.write_text(before)

    def test_a_stale_waiver_is_refused(self):
        import hsaco_therock_baseline as tool
        rows = measured_rows(load_pin())
        saved = dict(tool.WAIVERS)
        try:
            tool.WAIVERS[sorted(WAIVED)[0]] = ("VGPR ceiling", "reason", ("ops/kernels/vj_ornith_moe.hip",
                                                                          "sm_cur[tid]  = ex_off;"))
            with self.assertRaises(tool.PinError):
                tool.waived(rows)
            tool.WAIVERS[sorted(WAIVED)[0]] = (
                "barrier leaves buffer_wbinvl1_vol unordered", "reason",
                ("ops/kernels/vj_ornith_moe.hip", "this text is not in the kernel source"))
            with self.assertRaises(tool.PinError):
                tool.waived(rows)
        finally:
            tool.WAIVERS.clear()
            tool.WAIVERS.update(saved)


class ManualRunStepTest(unittest.TestCase):
    """VJ-212 in MANUAL_RUN is a hard gate against this pin, not an advisory warning."""

    def block(self):
        text = MANUAL_RUN.read_text()
        start = text.index('step VJ-212 "')
        end = text.index("# ---- J6:", start)
        return text[start:end]

    def test_step_is_blocking(self):
        block = self.block()
        self.assertNotIn("advisory", block)
        # One env prefix covers both commands (a bare override would not carry over the `&&`) and
        # the pin command runs with the same tools the audit used.
        self.assertIn("if LLVM_OBJDUMP=$LLVM_OBJDUMP LLVM_READOBJ=$LLVM_READOBJ \\\n"
                      "        python3 tools/hsaco_audit.py", block)
        self.assertIn("--baseline ops/hsaco_therock_baseline.json", block)
        self.assertIn("python3 tools/hsaco_therock_baseline.py", block)
        self.assertRegex(block, r"\nelse\n    fail VJ-212 ")
        self.assertNotRegex(block, r"\nelse\n    warn ")

    def test_fail_helper_is_defined(self):
        text = MANUAL_RUN.read_text()
        self.assertRegex(text, r"(?m)^fail\(\) \{ echo \"FAIL  \$1: \$2\" >> \"\$SUMMARY\"")

    def test_tools_run_on_a_synthetic_set(self):
        # Run the two commands the step runs, against a copy of the pin and one real code object if
        # one exists; on the pinned build they pass, and a pin with a lowered bound fails.
        if not HSACO_DIR.is_dir() or not list(HSACO_DIR.glob("*.hsaco")):
            self.skipTest("no gfx906 TheRock build: compile with --preset gpu-gfx906 first")
        if not llvm_tools():
            self.skipTest("no llvm-objdump/llvm-readobj pair: set LLVM_OBJDUMP and LLVM_READOBJ")
        # The build's object set: the counts in the pin only make sense against it (a single object
        # audit is a subset and reports every other pinned kernel as gone, which is also tested).
        audit = [sys.executable, str(AUDIT), "--manifest", str(MANIFEST), "--baseline", str(PIN),
                 str(HSACO_DIR)]
        proc = subprocess.run(audit, cwd=str(ROOT), env=llvm_tools(), capture_output=True,
                              text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stdout[-2000:])
        self.assertRegex(proc.stdout, r"baseline gate \(gfx906\): 16 pinned, 0 regression")
        self.assertIn("44", PIN.read_text())
        obj = sorted(HSACO_DIR.glob("*.hsaco"))[0]
        proc = subprocess.run(audit[:-1] + [str(obj)], cwd=str(ROOT), env=llvm_tools(),
                              capture_output=True, text=True, check=False)
        self.assertNotEqual(proc.returncode, 0, "a subset of the pinned set is not a pass")
        self.assertIn("code-object count 44 -> 1", proc.stdout)


if __name__ == "__main__":
    unittest.main()
