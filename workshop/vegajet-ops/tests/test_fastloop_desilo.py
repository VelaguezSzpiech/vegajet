#!/usr/bin/env python3
"""Tests for Track A1+A2: strict pre-queue validator, fast_lab de-silo, warm_arms, dispatch/quality gate.
All tests are CPU-only: fake llvm tools, fake gpuq and temporary directories; no GPU commands.
"""
import ast
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import check  # noqa: E402
import dispatch_gate  # noqa: E402
import warm_arms  # noqa: E402

FAST_LAB = Path("/srv/dev-bulk/vj-ds41-swarm/fast_lab")
FASTLAB_FILES = (
    "autotune_hsaco.py", "evald.py", "eval_submit.py", "fast_compile_gate.py",
    "resident_benchd.py", "vj_evo_search.py", "compile_hsaco.sh",
)


def _write_fake_llvm_tools(bindir: Path, ctl: Path):
    readelf = bindir / "llvm-readelf"
    readelf.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "c = json.load(open(os.environ['FAKE_LLVM_CTL']))\n"
        "if '--notes' in sys.argv: print(c.get('notes', ''))\n"
        "elif '--symbols' in sys.argv: print(c.get('symbols', ''))\n"
        "else: print('')\n"
    )
    objdump = bindir / "llvm-objdump"
    objdump.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os\n"
        "c = json.load(open(os.environ['FAKE_LLVM_CTL']))\n"
        "print(c.get('disasm', ''))\n"
    )
    for p in (readelf, objdump):
        p.chmod(p.stat().st_mode | stat.S_IXUSR)


def _metadata_notes(vgpr=32, scratch=0, vgpr_spill=0, sgpr_spill=0, wavefront=64, name="test_kernel"):
    return (
        "AMDGPU Metadata:\n---\namdhsa.kernels:\n"
        "  - .args:\n      - .offset: 0\n        .size: 8\n        .value_kind: global_buffer\n"
        f"    .group_segment_fixed_size: 1024\n"
        f"    .kernarg_segment_size: 64\n"
        f"    .name: {name}\n"
        f"    .private_segment_fixed_size: {scratch}\n"
        f"    .sgpr_count: 24\n"
        f"    .sgpr_spill_count: {sgpr_spill}\n"
        f"    .vgpr_count: {vgpr}\n"
        f"    .vgpr_spill_count: {vgpr_spill}\n"
        f"    .wavefront_size: {wavefront}\n"
        "amdhsa.target: amdgcn-amd-amdhsa--gfx906\n"
    )


def _symbols(name="test_kernel", size=4096):
    return (
        "Symbol table '.dynsym' contains 2 entries:\n"
        "   Num: Value Size Type Bind Vis Ndx Name\n"
        f"     1: 0000000000001600 {size} FUNC GLOBAL PROTECTED 7 {name}\n"
    )


class StrictGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.T = Path(self.tmp.name)
        self.bindir = self.T / "bin"
        self.bindir.mkdir()
        self.ctl = self.T / "ctl.json"
        self.hsaco = self.T / "kernel.hsaco"
        self.hsaco.write_bytes(b"\x7fELF" + b"\0" * 64)
        _write_fake_llvm_tools(self.bindir, self.ctl)
        self.env = mock.patch.dict(os.environ, {
            "VJ_LLVM_BIN": str(self.bindir),
            "FAKE_LLVM_CTL": str(self.ctl),
            "VJ_CHECK_STRICT_GATE": "0",
        })
        self.env.start()
        os.environ.pop("GPUQ_CARDS", None)

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def _ctl(self, **kw):
        self.ctl.write_text(json.dumps(kw))

    def test_strict_gate_pass_and_vgpr_warning(self):
        self._ctl(notes=_metadata_notes(vgpr=42),
                  symbols=_symbols(size=8192),
                  disasm="0000000000001600 <test_kernel>:\n  s_nop 0\n  s_endpgm\n")
        errs, notes = check.strict_gate_hsaco(self.hsaco)
        self.assertEqual(errs, [])
        self.assertTrue(any("warn_vgpr" in n for n in notes))

    def test_strict_gate_rejects_each_rule(self):
        notes = _metadata_notes(vgpr=60, scratch=16, vgpr_spill=2, sgpr_spill=1, wavefront=32)
        self._ctl(notes=notes, symbols=_symbols(size=30000),
                  disasm="0000000000001600 <test_kernel>:\n  s_bfe_i64 s0, s1, 1\n  s_endpgm\n")
        errs, _ = check.strict_gate_hsaco(self.hsaco, max_vgpr=48, max_code_bytes=24576)
        joined = "\n".join(errs)
        for needle in ("private_segment_fixed_size", "vgpr_spill_count", "sgpr_spill_count",
                       "vgpr_count=60", "wavefront_size=32", ".text=30000", "s_bfe_i64"):
            self.assertIn(needle, joined)

    def test_strict_gate_non_elf_and_missing(self):
        bad = self.T / "notelf.hsaco"
        bad.write_bytes(b"kernel")
        errs, _ = check.strict_gate_hsaco(bad)
        self.assertTrue(errs and "ELF" in errs[0])
        errs, _ = check.strict_gate_hsaco(self.T / "missing.hsaco")
        self.assertTrue(errs and "does not exist" in errs[0])

    def test_command_keeps_non_elf_dummy_and_gates_real_elf(self):
        good_dir = self.T / "mods"
        good_dir.mkdir()
        (good_dir / "dummy.hsaco").write_bytes(b"kernel")
        bad, _ = check.command(["/bin/true", f"VJ_X_MODS={good_dir}"])
        self.assertEqual(bad, [])

        self._ctl(notes=_metadata_notes(vgpr=48, scratch=8),
                  symbols=_symbols(size=4096),
                  disasm="0000000000001600 <test_kernel>:\n  s_endpgm\n")
        bad, _ = check.command(["/bin/true", str(self.hsaco)])
        self.assertTrue(any("private_segment_fixed_size" in b for b in bad), bad)

        # VJ_CHECK_STRICT_GATE=1 also gates real ELF .hsaco files inside a folder variable.
        self._ctl(notes=_metadata_notes(vgpr=32), symbols=_symbols(size=4096),
                  disasm="0000000000001600 <test_kernel>:\n  s_endpgm\n")
        folder = self.T / "goodmods"
        folder.mkdir()
        (folder / "real.hsaco").write_bytes(b"\x7fELF" + b"\0" * 64)
        with mock.patch.dict(os.environ, {"VJ_CHECK_STRICT_GATE": "1"}):
            bad, _ = check.command(["/bin/true", f"VJ_X_MODS={folder}"])
        self.assertEqual(bad, [])

    def test_check_hold_stop(self):
        fakebin = self.T / "fakebin"
        fakebin.mkdir()
        g = fakebin / "gpuq"
        g.write_text(
            "#!/bin/bash\n"
            "if [ \"$1\" = explain ]; then\n"
            "  case \"$FAKE_HOLD\" in\n"
            "    json) echo '{\"result\":\"admission_closed\",\"mode\":\"closed: HOLD: safety latch\"}'; exit 2;;\n"
            "    text) echo 'gpuq: closed: HOLD' >&2; exit 1;;\n"
            "    *) echo '{\"result\":\"preflight_passed\"}'; exit 0;;\n"
            "  esac\n"
            "fi\n"
        )
        g.chmod(0o755)
        with mock.patch.dict(os.environ, {"PATH": f"{fakebin}:{os.environ['PATH']}"}):
            for mode in ("json", "text"):
                os.environ["FAKE_HOLD"] = mode
                held, why = check.check_hold_stop("0,1,2")
                self.assertTrue(held)
                self.assertIn("HOLD", why.upper())
            os.environ["FAKE_HOLD"] = ""
            held, why = check.check_hold_stop("0,1,2")
            self.assertFalse(held)
            self.assertEqual(why, "")


class FastLabDeSiloTests(unittest.TestCase):
    def test_files_have_env_overrides_and_valid_syntax(self):
        self.assertTrue(FAST_LAB.is_dir(), "fast_lab directory missing")
        for name in FASTLAB_FILES:
            p = FAST_LAB / name
            self.assertTrue(p.is_file(), f"missing {p}")
            text = p.read_text()
            if name.endswith(".sh"):
                self.assertIn("VJ_REPO", text)
                self.assertIn("VJ_FAST_LAB", text)
                r = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)
            else:
                ast.parse(text, filename=str(p))
                self.assertTrue("VJ_REPO" in text or "VJ_FAST_LAB" in text)
                # No unguarded hardcoded path (only allowed inside os.environ.get default).
                for line in text.splitlines():
                    if "/srv/dev-bulk/vj-ds41-swarm/fast_lab" in line:
                        self.assertRegex(line, r'VJ_FAST_LAB|Path\(__file__\)\.resolve\(\)\.parent')
                    if '"/srv/dev-bulk/vj-ds41-swarm/repo"' in line:
                        self.assertIn("os.environ.get(\"VJ_REPO\"", line)

    def test_eval_submit_reads_fast_lab_env(self):
        with tempfile.TemporaryDirectory() as t:
            r = subprocess.run(
                [sys.executable, "-c",
                 "import sys; sys.path.insert(0, sys.argv[1]); import os; os.environ['VJ_FAST_LAB']=sys.argv[2]; "
                 "import eval_submit; print(eval_submit.DEFAULT_SOCK)", str(FAST_LAB), t],
                capture_output=True, text=True,
                env={**os.environ, "VJ_FAST_LAB": t},
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(r.stdout.strip(), str(Path(t) / "evald.sock"))


class WarmArmsTests(unittest.TestCase):
    def test_parse_arms_and_sequence(self):
        arms = warm_arms.parse_arms("base:VAR=0;cand1:VAR=1;cand2:VAR=2")
        self.assertEqual([a["name"] for a in arms], ["base", "cand1", "cand2"])
        self.assertEqual(arms[1]["env"], {"VAR": "1"})
        seq = warm_arms.build_sequence(arms)
        self.assertEqual([a["name"] for a in seq], ["base", "cand1", "base", "cand2", "base"])
        with self.assertRaises(ValueError):
            warm_arms.parse_arms("bad:NOEQUALS")
        with self.assertRaises(ValueError):
            warm_arms.parse_arms("base:A=1;base:A=2")

    def test_dry_run_plan_no_gpu_and_cpu_validation(self):
        with tempfile.TemporaryDirectory() as t:
            fakebin = Path(t) / "bin"
            fakebin.mkdir()
            marker = Path(t) / "gpuq-called"
            g = fakebin / "gpuq"
            g.write_text(f"#!/bin/bash\necho called >> {marker}\nexit 99\n")
            g.chmod(0o755)
            env = {**os.environ, "PATH": f"{fakebin}:{os.environ['PATH']}"}
            env.pop("GPUQ_CARDS", None)
            env.pop("VJ_CHECK_STRICT_GATE", None)
            r = subprocess.run(
                [sys.executable, str(ROOT / "warm_arms.py"), "--engine", "ds41", "--fast-lab",
                 "--dry-run", "--arms", "base:VAR=0;cand1:VAR=1;cand2:VAR=2",
                 "--cmd", "/bin/echo", "ok"],
                capture_output=True, text=True, env=env, cwd=t,
            )
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertFalse(marker.exists(), "dry-run must not invoke gpuq/GPU")
            out = r.stdout
            self.assertIn("VJ_REPO=/srv/dev-bulk/vj-ds41-swarm/repo", out)
            self.assertIn("VJ_FAST_LAB=/srv/dev-bulk/vj-ds41-swarm/fast_lab", out)
            self.assertIn("base -> cand1 -> base -> cand2 -> base", out)
            self.assertIn("--warm-arms base,cand1,base,cand2,base", out)
            self.assertIn("Env sweep: VAR=0 -> VAR=1 -> VAR=0 -> VAR=2 -> VAR=0", out)
            self.assertIn("env VAR=1 /bin/echo ok", out)

            # Missing program is refused on the CPU with exit 6, still without gpuq.
            r2 = subprocess.run(
                [sys.executable, str(ROOT / "warm_arms.py"), "--engine", "hy41", "--dry-run",
                 "--arms", "base:VAR=0;cand1:VAR=1", "--cmd", "/no/such/program"],
                capture_output=True, text=True, env=env, cwd=t,
            )
            self.assertEqual(r2.returncode, 6, r2.stdout + r2.stderr)
            self.assertIn("REFUSED", r2.stderr)
            self.assertFalse(marker.exists())

    def test_fast_lab_export_hy41(self):
        env = {k: v for k, v in os.environ.items() if k not in ("VJ_REPO", "VJ_FAST_LAB")}
        r = subprocess.run(
            [sys.executable, str(ROOT / "warm_arms.py"), "--engine", "hy41", "--fast-lab"],
            capture_output=True, text=True, env=env,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("VJ_REPO=/srv/dev/projects/hy41-flash", r.stdout)
        self.assertIn("VJ_FAST_LAB=/srv/dev-bulk/vj-ds41-swarm/fast_lab", r.stdout)

    def test_validate_arms_uses_check_command(self):
        arms = warm_arms.parse_arms("base:X=0;cand:X=1")
        bad, notes = warm_arms.validate_arms(arms, ["/bin/true"])
        self.assertEqual(bad, [])
        bad, _ = warm_arms.validate_arms(arms, ["/no/prog"])
        self.assertTrue(bad)

    def test_parse_paired_timing_output(self):
        out = (
            "[warm-arms] arm 0 label=base\nus=100.5\n"
            "[warm-arms] arm 1 label=cand1\nus=90.2\n"
            "[warm-arms] arm 2 label=base\nus=101.0\n"
            "[warm-arms] arm 3 label=cand2\n0.105 ms\n"
            "[warm-arms] arm 4 label=base\nus=100.0\n"
        )
        res = warm_arms.parse_timing_output(out, arms="base:VAR=0;cand1:VAR=1;cand2:VAR=2")
        self.assertTrue(res["parsed"])
        self.assertEqual(len(res["pairs"]), 2)
        p1, p2 = res["pairs"]
        self.assertEqual(p1["label"], "cand1")
        self.assertAlmostEqual(p1["base_mean_us"], 100.75)
        self.assertAlmostEqual(p1["speedup"], 100.75 / 90.2)
        self.assertEqual(p1["verdict"], "faster")
        self.assertEqual(p2["label"], "cand2")
        self.assertAlmostEqual(p2["cand_us"], 105.0)
        self.assertEqual(p2["verdict"], "slower")
        self.assertIn("| Arm | Base before (us) |", res["markdown"])
        self.assertIn("cand1", res["markdown"])
        json.loads(res["json"])

        # Plain label timing output without markers also parses in sequence.
        plain = "base 50us cand1 45us base 51us\n"
        res2 = warm_arms.parse_timing_output(plain, arms="base:VAR=0;cand1:VAR=1")
        self.assertEqual(len(res2["pairs"]), 1)
        self.assertEqual(res2["pairs"][0]["verdict"], "faster")


class DispatchQualityTests(unittest.TestCase):
    def test_per_shape_m_dispatch_table_and_exports(self):
        rows = [
            ("decode", 1, "splitk", 5.0),
            ("decode", 1, "base", 7.0),
            ("decode", 64, "wave_split_m", 10.0),
            ("decode", 64, "splitk", 14.0),
            ("prefill", 1, "base", 8.0),
            ("prefill", 1, "splitk", 6.0),
            ("prefill", 64, "base", 9.0),
        ]
        table = dispatch_gate.build_dispatch_table(rows)
        self.assertEqual(table[("decode", 1)], "splitk")
        self.assertEqual(table[("decode", 64)], "wave_split_m")
        self.assertEqual(table.select("prefill", 1), "splitk")
        self.assertEqual(table.select("prefill", 64), "base")
        self.assertEqual(table["lookup"]["decode:64"], "wave_split_m")
        self.assertEqual(len(table["entries"]), 4)
        self.assertEqual(table["buckets"]["decode"][1]["kernel"], "splitk")
        self.assertEqual(table["buckets"]["decode"]["64"]["kernel"], "wave_split_m")

        with tempfile.TemporaryDirectory() as t:
            jp = Path(t) / "dispatch.json"
            hp = Path(t) / "dispatch.hpp"
            jtxt = dispatch_gate.export_json(table, jp)
            self.assertTrue(jp.is_file())
            jd = json.loads(jtxt)
            self.assertEqual(jd["buckets"]["decode"]["1"]["kernel"], "splitk")
            htxt = dispatch_gate.export_cpp_header(table, hp)
            self.assertTrue(hp.is_file())
            self.assertIn("constexpr", htxt)
            self.assertIn("VjDispatchEntry", htxt)
            self.assertIn("splitk", htxt)
            self.assertIn("wave_split_m", htxt)
            self.assertIn("vj_dispatch_lookup", htxt)
            # If a C++ compiler is present, make sure the generated header compiles.
            if subprocess.run(["which", "g++"], capture_output=True).returncode == 0:
                cpp = Path(t) / "check.cpp"
                cpp.write_text('#include "dispatch.hpp"\nint main(){return vj_dispatch_lookup("decode",64)?0:1;}\n')
                r = subprocess.run(["g++", "-std=c++17", "-I", t, "-fsyntax-only", str(cpp)],
                                   capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)

    def test_quality_parity_checks(self):
        base = [100 + i for i in range(640)]
        cand = list(base)
        ok = dispatch_gate.check_quality_parity(base, cand)
        self.assertTrue(ok)
        self.assertTrue(bool(ok))
        self.assertEqual(ok["token_match"], 640)

        # 630/640 passes; 629/640 fails.
        cand630 = list(base)
        for i in range(10):
            cand630[i] = -i
        r630 = dispatch_gate.check_quality_parity(base, cand630)
        self.assertTrue(r630["ok"])
        self.assertEqual(r630["token_match"], 630)
        cand629 = list(cand630)
        cand629[10] = -99
        r629 = dispatch_gate.check_quality_parity(base, cand629)
        self.assertFalse(r629["ok"])
        self.assertFalse(r629["match_ok"])

        # KL threshold (< 0.002): small perturbation passes, large fails.
        r_small = dispatch_gate.check_quality_parity(
            base, cand, base_logits=[[0.0, 0.0]] * 4,
            cand_logits=[[0.05, 0.0]] * 4)
        self.assertTrue(r_small["ok"], r_small)
        self.assertLess(r_small["kl"], 0.002)
        r_big = dispatch_gate.check_quality_parity(
            base, cand, base_logits=[[0.0, 0.0]],
            cand_logits=[[10.0, 0.0]])
        self.assertFalse(r_big["ok"])
        self.assertFalse(r_big["kl_ok"])
        self.assertGreater(r_big["kl"], 0.002)

        # 3/3 recall; 2/3 fails.
        self.assertTrue(dispatch_gate.check_quality_parity(base, cand, recall_hits=3, recall_total=3)["ok"])
        r_rec = dispatch_gate.check_quality_parity(base, cand, recall_hits=2, recall_total=3)
        self.assertFalse(r_rec["ok"])
        self.assertFalse(r_rec["recall_ok"])

        # Mismatched logits shapes fail closed.
        r_bad = dispatch_gate.check_quality_parity(base, cand, base_logits=[[0.0, 0.0]],
                                                   cand_logits=[[0.0, 0.0, 0.0]])
        self.assertFalse(r_bad["ok"])


if __name__ == "__main__":
    unittest.main()
