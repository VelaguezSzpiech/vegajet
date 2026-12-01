#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Unit tests for tools/campaign_preflight.py covering all 12 defect classes and valid campaigns."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOL_PATH = REPO_ROOT / "tools" / "campaign_preflight.py"
SLICE_TOOL_PATH = REPO_ROOT / "tools" / "gguf_slice.py"


def _load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


MOD = _load_mod(TOOL_PATH, "campaign_preflight")
SLICE_MOD = _load_mod(SLICE_TOOL_PATH, "gguf_slice")


def _make_exec(path: Path, content: str = "#!/bin/sh\nexit 0\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)
    return path


class TestCampaignPreflight(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.vj = _make_exec(self.root / "build" / "vegajet")
        self.rq = _make_exec(self.root / "tools" / "rig_queue.sh")
        self.cmp_tool = _make_exec(self.root / "tools" / "bench_compare.py", "#!/usr/bin/env python3\n")
        self.hsaco_tool = _make_exec(self.root / "tools" / "hsaco_audit.py", "#!/usr/bin/env python3\n")
        self.llvm_dir = self.root / "llvm-bin"
        for tool in ("clang", "ld.lld", "llvm-objdump"):
            _make_exec(self.llvm_dir / tool)
        self.model = self.root / "weights" / "micro.bin"
        self.model.parent.mkdir(parents=True, exist_ok=True)
        self.model.write_bytes(b"\x00" * 64)
        self.hw_prof = self.root / "hw_profile.json"
        self.hw_prof.write_text("{}\n", encoding="utf-8")
        self.sha_sums = self.root / "SHA256SUMS"
        self.sha_sums.write_text("", encoding="utf-8")

    def tearDown(self):
        self._td.cleanup()

    def _codes(self, report):
        return {f["code"] for f in report["findings"]}

    def test_valid_multi_step_campaign_passes_fast(self):
        steps = [
            {
                "id": "J1",
                "cmd": "tools/rig_queue.sh --cards 0 --priority 2 --timeout 120 -- "
                       "build/vegajet doctor --json --hw-profile hw_profile.json --json-out out/doctor.json",
            },
            {
                "id": "J2",
                "cmd": "tools/rig_queue.sh --cards 0,1 --priority 2 --timeout 600 -- "
                       "build/vegajet bench weights/micro.bin --tp 2 --ctx 2048 --json-out out/base.json",
            },
            {
                "id": "J3",
                "cmd": "tools/rig_queue.sh --cards 0,1 --priority 2 --timeout 600 -- "
                       "build/vegajet bench weights/micro.bin --tp 2 --ctx 4096 --json-out out/cand.json",
            },
            {
                "id": "J4",
                "cmd": "python3 tools/bench_compare.py --baseline out/base.json --candidate out/cand.json --json-out out/diff.json",
            },
            {
                "id": "J5",
                "cmd": "python3 tools/hsaco_audit.py --json-out out/audit.json",
            },
        ]
        rep = MOD.validate_campaign(steps, repo_root=self.root, llvm_bin_dir=str(self.llvm_dir))
        self.assertTrue(rep["ok"], rep["findings"])
        self.assertEqual(rep["error_count"], 0)
        self.assertLess(rep["elapsed_ms"], 2000.0)

    def test_defect_01_malformed_command(self):
        rep = MOD.validate_campaign(
            [{"id": "S1", "cmd": 'build/vegajet bench "unclosed'}, {"id": "S2", "cmd": "   "}],
            repo_root=self.root,
        )
        self.assertFalse(rep["ok"])
        self.assertIn(MOD.D_MALFORMED_COMMAND, self._codes(rep))
        self.assertEqual(len([f for f in rep["findings"] if f["code"] == MOD.D_MALFORMED_COMMAND]), 2)

    def test_defect_02_binary_missing_and_relaxed_mode(self):
        steps = [{"id": "S1", "cmd": "build/nonexistent_bin bench weights/micro.bin --tp 1"}]
        rep_strict = MOD.validate_campaign(steps, repo_root=self.root, relaxed=False)
        self.assertFalse(rep_strict["ok"])
        self.assertIn(MOD.D_BINARY_MISSING, self._codes(rep_strict))

        rep_relaxed = MOD.validate_campaign(steps, repo_root=self.root, relaxed=True)
        self.assertTrue(rep_relaxed["ok"], rep_relaxed["findings"])
        self.assertEqual(rep_relaxed["warning_count"], 1)

    def test_defect_03_invalid_queue_args(self):
        steps = [
            {"id": "Q1", "cmd": "tools/rig_queue.sh --cards 0 build/vegajet doctor"},
            {"id": "Q2", "cmd": "tools/rig_queue.sh --cards 0,0 --priority 9 --timeout 0 -- build/vegajet doctor"},
            {"id": "Q3", "cmd": "tools/rig_queue.sh --cards 5 -- build/vegajet doctor"},
        ]
        rep = MOD.validate_campaign(steps, repo_root=self.root, rig_cards=3)
        self.assertFalse(rep["ok"])
        self.assertIn(MOD.D_INVALID_QUEUE_ARGS, self._codes(rep))

    def test_defect_04_cards_tp_mismatch(self):
        steps = [
            {"id": "M1", "cmd": "tools/rig_queue.sh --cards 0 -- build/vegajet bench weights/micro.bin --tp 2 --ctx 2048"},
            {"id": "M2", "cmd": "tools/rig_queue.sh --cards 0,1,2 -- build/vegajet bench weights/micro.bin --tp 2 --ctx 2048"},
        ]
        rep = MOD.validate_campaign(steps, repo_root=self.root)
        self.assertFalse(rep["ok"])
        self.assertIn(MOD.D_CARDS_TP_MISMATCH, self._codes(rep))
        self.assertEqual(len([f for f in rep["findings"] if f["code"] == MOD.D_CARDS_TP_MISMATCH]), 2)

    def test_shell_lines_validate_the_primary_command(self):
        # gpuq --file steps are shell lines: `cd`, redirections and `|| echo` fallbacks must not hide or fake errors.
        ok = [{"id": "S1", "cmd": "cd . && build/vegajet bench weights/micro.bin --tp 2 --gpu 0,2 --ctx 2048 "
                                   "> out/s1.log 2>&1 || echo \"s1 rc=$?\""},
              {"id": "S2", "cmd": "mkdir -p out/g"}]
        rep = MOD.validate_campaign(ok, repo_root=self.root)
        self.assertTrue(rep["ok"], rep["findings"])
        bad = [{"id": "S3", "cmd": "cd . && build/vegajet bench weights/micro.bin --tp 1 --gpu 0,1 > out/s3.log 2>&1 "
                                    "|| echo \"s3 rc=$?\""}]
        rep = MOD.validate_campaign(bad, repo_root=self.root)
        self.assertIn(MOD.D_TP1_MULTICARD_MODEL, self._codes(rep))

    def test_engine_gpu_selection_counts_for_tp(self):
        # The engine's own selection (--gpu, VJ_GPU_DEVICES) decides the TP group, not rig_queue --cards.
        steps = [{"id": "G1", "cmd": "build/vegajet bench weights/micro.bin --tp 2 --gpu 0,1,2 --ctx 2048"},
                 {"id": "G2", "cmd": "VJ_GPU_DEVICES=0,1,2 build/vegajet bench weights/micro.bin --tp 2 --ctx 2048"},
                 {"id": "G3", "cmd": "VJ_GPU_DEVICES=0,2 build/vegajet bench weights/micro.bin --tp 2 --ctx 2048"}]
        rep = MOD.validate_campaign(steps, repo_root=self.root)
        bad = {f["step"] for f in rep["findings"] if f["code"] == MOD.D_CARDS_TP_MISMATCH}
        self.assertEqual(bad, {"G1", "G2"})

    def test_defect_05_tp1_multicard_model(self):
        steps = [
            {
                "id": "T1",
                "cmd": "tools/rig_queue.sh --cards 0 -- build/vegajet bench weights/micro.bin --tp 1 --ctx 2048",
                "model_vram_gib": 47.6,
            }
        ]
        rep = MOD.validate_campaign(steps, repo_root=self.root)
        self.assertFalse(rep["ok"])
        self.assertIn(MOD.D_TP1_MULTICARD_MODEL, self._codes(rep))
        self.assertIn(MOD.D_VRAM_OOM_RISK, self._codes(rep))

    def test_defect_06_unknown_flag(self):
        steps = [
            {"id": "U1", "cmd": "build/vegajet doctor --tp 2"},
            {"id": "U2", "cmd": "build/vegajet bench weights/micro.bin --tp 2 --nonexistent-flag 42"},
        ]
        rep = MOD.validate_campaign(steps, repo_root=self.root)
        self.assertFalse(rep["ok"])
        self.assertIn(MOD.D_UNKNOWN_FLAG, self._codes(rep))
        self.assertEqual(len([f for f in rep["findings"] if f["code"] == MOD.D_UNKNOWN_FLAG]), 2)

    def test_defect_07_positional_arg_error(self):
        steps = [
            {"id": "P1", "cmd": "build/vegajet bench --tp 2"},
            {"id": "P2", "cmd": "build/vegajet bench weights/micro.bin extra_pos --tp 2"},
            {"id": "P3", "cmd": "build/vegajet bench weights/micro.bin --tp"},
        ]
        rep = MOD.validate_campaign(steps, repo_root=self.root)
        self.assertFalse(rep["ok"])
        self.assertIn(MOD.D_POSITIONAL_ARG_ERROR, self._codes(rep))
        self.assertEqual(len([f for f in rep["findings"] if f["code"] == MOD.D_POSITIONAL_ARG_ERROR]), 3)

    def test_defect_08_missing_companion_file(self):
        steps = [
            {
                "id": "C1",
                "cmd": "build/vegajet doctor --hw-profile missing_hw_profile.json",
            },
            {
                "id": "C2",
                "cmd": "python3 tools/hsaco_audit.py --manifest missing_manifest.json",
            },
        ]
        rep = MOD.validate_campaign(steps, repo_root=self.root, llvm_bin_dir=str(self.llvm_dir))
        self.assertFalse(rep["ok"])
        self.assertIn(MOD.D_MISSING_COMPANION_FILE, self._codes(rep))
        self.assertEqual(len([f for f in rep["findings"] if f["code"] == MOD.D_MISSING_COMPANION_FILE]), 2)

    def test_defect_09_missing_llvm_tool(self):
        empty_bin = self.root / "empty-llvm"
        empty_bin.mkdir()
        steps = [{"id": "L1", "cmd": "python3 tools/hsaco_audit.py --json-out out/audit.json"}]
        rep = MOD.validate_campaign(steps, repo_root=self.root, llvm_bin_dir=str(empty_bin))
        self.assertFalse(rep["ok"])
        self.assertIn(MOD.D_MISSING_LLVM_TOOL, self._codes(rep))
        self.assertEqual(len([f for f in rep["findings"] if f["code"] == MOD.D_MISSING_LLVM_TOOL]), 3)

    def test_defect_10_vram_oom_ctx_8192_and_tiny_gguf_passes(self):
        # Conservative default catches ctx 8192 OOM up front
        steps_oom = [
            {
                "id": "V1",
                "cmd": "tools/rig_queue.sh --cards 0,1 -- build/vegajet bench weights/micro.bin --tp 2 --ctx 8192",
            }
        ]
        rep_oom = MOD.validate_campaign(steps_oom, repo_root=self.root)
        self.assertFalse(rep_oom["ok"])
        self.assertIn(MOD.D_VRAM_OOM_RISK, self._codes(rep_oom))

        # A real tiny 2-layer synthetic GGUF passes ctx 8192 easily because header is inspected
        ext = "." + "gg" + "uf"
        tiny_model = self.root / "weights" / ("tiny_2L" + ext)
        SLICE_MOD.create_synthetic_gguf(str(tiny_model), layers=2)
        steps_tiny = [
            {
                "id": "V2",
                "cmd": "tools/rig_queue.sh --cards 0,1 -- build/vegajet bench %s --tp 2 --ctx 8192" % tiny_model,
            }
        ]
        rep_tiny = MOD.validate_campaign(steps_tiny, repo_root=self.root)
        self.assertTrue(rep_tiny["ok"], rep_tiny["findings"])

    def test_defect_11_duplicate_output_path(self):
        steps = [
            {"id": "O1", "cmd": "build/vegajet bench weights/micro.bin --tp 2 --ctx 2048 --json-out out/perf.json"},
            {"id": "O2", "cmd": "build/vegajet bench weights/micro.bin --tp 2 --ctx 2048 --json-out out/perf.json"},
        ]
        rep = MOD.validate_campaign(steps, repo_root=self.root)
        self.assertFalse(rep["ok"])
        self.assertIn(MOD.D_DUPLICATE_OUTPUT_PATH, self._codes(rep))

    def test_bench_flags_come_from_the_parser_source(self):
        # A real bench flag missing from the hand-written table (--spec-force-reject) must pass once the repo's
        # cli/bench.cpp accepts it; an invented flag must still fail; a source value flag must take its value.
        cli = self.root / "cli"
        cli.mkdir(exist_ok=True)
        (cli / "bench.cpp").write_text(
            '        else if (a == "--spec-force-reject") force_reject = true;\n'
            '        else if (a == "--vram-gib") vram_gib = std::atof(next().c_str());\n')
        ok = [{"id": "F1", "cmd": "build/vegajet bench weights/micro.bin --tp 2 --spec-force-reject --vram-gib 30"}]
        rep = MOD.validate_campaign(ok, repo_root=self.root)
        self.assertNotIn(MOD.D_UNKNOWN_FLAG, self._codes(rep))
        bad = [{"id": "F2", "cmd": "build/vegajet bench weights/micro.bin --tp 2 --spec-force-rejekt"}]
        self.assertIn(MOD.D_UNKNOWN_FLAG, self._codes(MOD.validate_campaign(bad, repo_root=self.root)))

    def test_defect_12_broken_artifact_dependency_order_and_missing(self):
        # Consumer J3 runs BEFORE producer J4 -> ordering violation
        steps_order = [
            {"id": "J3", "cmd": "python3 tools/bench_compare.py --baseline out/j4.json --candidate out/j4.json"},
            {"id": "J4", "cmd": "build/vegajet bench weights/micro.bin --tp 2 --ctx 2048 --json-out out/j4.json"},
        ]
        rep_order = MOD.validate_campaign(steps_order, repo_root=self.root)
        self.assertFalse(rep_order["ok"])
        self.assertIn(MOD.D_BROKEN_ARTIFACT_DEPENDENCY, self._codes(rep_order))

        # Consumer references unproduced artifact via positional .json
        steps_missing = [
            {"id": "J4", "cmd": "python3 tools/bench_compare.py out/never_produced.json"},
        ]
        rep_missing = MOD.validate_campaign(steps_missing, repo_root=self.root)
        self.assertFalse(rep_missing["ok"])
        self.assertIn(MOD.D_BROKEN_ARTIFACT_DEPENDENCY, self._codes(rep_missing))

    def test_cli_steps_file_json_and_text_and_self_test(self):
        # Newline-delimited text file with comments and line continuation
        txt_file = self.root / "campaign.txt"
        txt_file.write_text(
            "# Campaign steps\n"
            "J1: tools/rig_queue.sh --cards 0,1 -- \\\n"
            "    build/vegajet bench weights/micro.bin --tp 2 --ctx 2048 --json-out out/p1.json\n",
            encoding="utf-8",
        )
        json_out = self.root / "report.json"
        r_txt = subprocess.run(
            [
                sys.executable, str(TOOL_PATH), str(txt_file),
                "--repo-root", str(self.root),
                "--json-out", str(json_out),
            ],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_txt.returncode, 0, r_txt.stdout + r_txt.stderr)
        self.assertIn("PASS", r_txt.stdout)
        self.assertTrue(json.loads(json_out.read_text(encoding="utf-8"))["ok"])

        # JSON steps file with a defect returns exit code 1
        json_file = self.root / "campaign.json"
        json_file.write_text(
            json.dumps({"steps": [{"name": "BAD", "cmd": "build/vegajet doctor --tp 2"}]}),
            encoding="utf-8",
        )
        r_bad = subprocess.run(
            [sys.executable, str(TOOL_PATH), str(json_file), "--repo-root", str(self.root), "--json"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_bad.returncode, 1)
        payload = json.loads(r_bad.stdout)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["findings"][0]["code"], MOD.D_UNKNOWN_FLAG)

        # --self-test
        r_self = subprocess.run(
            [sys.executable, str(TOOL_PATH), "--self-test"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_self.returncode, 0, r_self.stderr)
        self.assertIn("PASS", r_self.stdout)


if __name__ == "__main__":
    unittest.main()
