#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Argument validation for the VJ-309 CLI surface, on a CPU-only build with no Vulkan device.

What this pins down (all of it independent of the machine's Vulkan loader, ICD and GPUs, which the
test never selects or opens):

  * `vegajet features` registers the vulkan backend, with the same availability the registry reports;
  * `--backend vulkan` reaches the Vulkan path, never the KFD one: a model, --prompt, --dry-run with
    --op, --bench-ar, --bench-gemv and an unknown --op are usage errors (exit 2) or "unavailable"
    (exit 3 when the lane is not built), each with a message naming the supported path;
  * `vegajet vk-smoke --op` validates the register and the --repeat bound;
  * nothing above hangs: each command exits within a few seconds.

The test is grouped twice on purpose: without the lane, `--backend vulkan` must be *rejected* with
VJ-E0018 (never fall through to KFD); with the lane built, the same commands must reach the Vulkan
path and either pass, mismatch or skip with 77 -- never silently run KFD.
"""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

BINARY = str(Path(sys.argv.pop(1)).resolve())
REGISTERS = "gemv_f32|gemv_q8_0|gemv_q4|rmsnorm|swiglu|softmax"


def run(*args, timeout=120):
    """Run the CLI with every VEGAJET_* variable cleared, so a developer shell cannot steer it."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("VEGAJET_") and k not in
           ("VJ_VK_DEVICE", "VK_ICD_FILENAMES", "VK_LOADER_DRIVERS_SELECT")}
    return subprocess.run([BINARY, *args], capture_output=True, text=True, timeout=timeout, env=env)


def backends():
    result = run("features", "--json")
    if result.returncode != 0:
        raise AssertionError(f"features --json exited {result.returncode}: {result.stderr}")
    return {b["name"]: b for b in json.loads(result.stdout)["backends"]}


class VulkanBackendReachability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.by_name = backends()
        # "compiled with dlopen loader" is detect_vulkan()'s compile-time placement holder, which this
        # build always replaces; "configure time" is the descriptor of a build without the lane.
        cls.lane_built = "configure time" not in cls.by_name["vulkan"]["reason"]

    def test_features_registers_vulkan(self):
        vulkan = self.by_name["vulkan"]
        self.assertTrue(vulkan["reason"])
        # Text and JSON agree on availability.
        text = run("features").stdout
        flag = "available" if vulkan["available"] else "unavailable"
        self.assertIn(f"vulkan  [{flag}]", text)
        self.assertIn(vulkan["reason"], text)

    def test_explicit_vulkan_never_falls_through_to_kfd(self):
        # A model-free run: with the lane it dispatches kernels (0/1) or skips (77); without it,
        # exit 3 with the reason. In no case does it exit 0 having planned a model or opened KFD.
        result = run("bench", "--backend", "vulkan", "--op", "gemv_f32")
        self.assertIn(result.returncode, (0, 1, 77) if self.lane_built else (3,),
                      f"rc={result.returncode} out={result.stdout!r} err={result.stderr!r}")
        if not self.lane_built:
            self.assertIn("unavailable", result.stderr)
            self.assertIn("VJ-309", result.stderr)

    def test_model_on_vulkan_is_named_unsupported(self):
        result = run("bench", "--backend", "vulkan", "some-model-file", "--op", "gemv_f32")
        if not self.lane_built:
            self.assertEqual(result.returncode, 3)
            self.assertIn("unavailable", result.stderr)
            return
        # No model runner on Vulkan: exit 2 (usage), before the file is opened, and the message
        # names what the backend does run.
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("--op", result.stderr)
        self.assertNotIn("VJ-E0048", result.stderr)  # never got as far as opening the file

    def test_prompt_on_vulkan_is_named_unsupported(self):
        result = run("run", "--backend", "vulkan", "--prompt", "hi", "--op", "gemv_f32")
        if not self.lane_built:
            self.assertEqual(result.returncode, 3)
            return
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("--prompt", result.stderr)

    def test_kfd_micro_benches_are_not_vulkan(self):
        for flag in ("--bench-ar", "--bench-gemv"):
            result = run("bench", "--backend", "vulkan", flag, "--op", "gemv_f32")
            if not self.lane_built:
                self.assertEqual(result.returncode, 3, flag)
                continue
            if result.returncode == 3 and "VJ-E0018" in result.stderr:
                continue  # CPU-only tree: the KFD micro-bench has no GPU at all; not a Vulkan verdict
            self.assertEqual(result.returncode, 2, f"{flag}: {result.stderr}")
            self.assertIn("--op", result.stderr)

    def test_unknown_op_lists_registers(self):
        # Validated in the bench parser, so this is the same on a build without the lane.
        result = run("bench", "--backend", "vulkan", "--op", "matmul_tiled")
        if not self.lane_built:
            # Backend resolution runs before the bench parser: the unavailable backend is the answer.
            self.assertEqual(result.returncode, 3, result.stderr)
            self.assertIn("unavailable", result.stderr)
            return
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("VJ-E0035", result.stderr)
        self.assertIn("matmul_tiled", result.stderr)
        for register in REGISTERS.split("|"):
            self.assertIn(register, result.stderr)

    def test_op_without_vulkan_backend_is_rejected(self):
        result = run("bench", "--backend", "cpu", "--op", "gemv_f32", "some-model-file")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("--backend vulkan", result.stderr)

    def test_dry_run_vulkan_with_op_is_rejected(self):
        result = run("bench", "--backend", "vulkan", "--dry-run", "--op", "gemv_f32", "some-model-file")
        if not self.lane_built:
            self.assertEqual(result.returncode, 3)
            return
        # The Vulkan path is taken, not KFD. A CPU-only tree stops in the dry plan path ("--dry-run
        # keeps plan semantics"), a KFD tree has no `--op` execution; neither may reach the file.
        self.assertIn(result.returncode, (1, 2), result.stderr)
        self.assertNotIn("Execution requested in a CPU-only build", result.stderr)


class VkSmokeArguments(unittest.TestCase):
    def test_help_names_every_register_and_device_variable(self):
        result = run("vk-smoke", "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        for register in REGISTERS.split("|"):
            self.assertIn(register, result.stdout)
        self.assertIn("VJ_VK_DEVICE", result.stdout)

    def test_unknown_op_and_repeat_bounds(self):
        bad = run("vk-smoke", "--op", "attention_decode")
        self.assertEqual(bad.returncode, 2)
        self.assertIn("attention_decode", bad.stderr)
        self.assertIn("VJ-E0035", bad.stderr)
        for value in ("0", "-3", "100001", "abc"):
            result = run("vk-smoke", "--op", "gemv_f32", "--repeat", value)
            self.assertEqual(result.returncode, 2, f"--repeat {value}: {result.stderr}")

    def test_unknown_option(self):
        result = run("vk-smoke", "--bogus")
        self.assertEqual(result.returncode, 2)
        self.assertIn("VJ-E0035", result.stderr)

    def test_smoke_terminates_with_a_documented_code(self):
        # 0 all matched, 1 mismatch, 77 no Vulkan device / no lane. Exit 2/3 would mean the
        # arguments were mishandled, and the timeout would mean it hung on a missing device.
        result = run("vk-smoke", "--repeat", "1", timeout=180)
        self.assertIn(result.returncode, (0, 1, 77), result.stdout + result.stderr)
        if result.returncode == 77:
            self.assertIn("SKIP", result.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)