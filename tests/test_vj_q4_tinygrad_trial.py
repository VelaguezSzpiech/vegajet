# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only: exercise fixed synthetic native records and reject deceptively fast results."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[1] / "tools/q4/live/tinygrad_trial.py"
sys.path.insert(0, str(SCRIPT.parent))
import tinygrad_trial as trial


def ident():
    return {
        "weights": [s["sha256"] for s in trial.weight_specs()],
        "executable": "f" * 64,
        "modules": {"fixture.co": "a" * 64},
    }


def records(arm):
    marker = {"arm": arm, "ctx": 1024, "samples": 6}
    h, p, c = trial.ARMS[arm]
    rows = [
        dict(arm=arm, ctx=1024, rep=i, prompt_tokens=1024, generated_tokens=48,
             prompt_sha256="b" * 64, output_sha256="c" * 64,
             prefill_ms=100, decode_ms=200, wall_ms=320, head_calls=4 * h, pair_calls=8 * p,
             conv_calls=16 * c, cache_hits=0, draft_tokens=0, chats=1, raw=1)
        for i in range(6)
    ]
    return [("BEGIN", marker), *[("SAMPLE", row) for row in rows], ("DONE", marker)]


def wire(recs):
    return "\n".join(["startup diagnostic (discarded)", *[
        f"VJ_TG_{tag} {json.dumps(row)}" for tag, row in recs
    ], "teardown diagnostic (discarded)", ""])


class Trial(unittest.TestCase):
    @staticmethod
    def rig():
        return [[24 << 30, 60.0, 70.0] for _ in range(3)]

    def doc(self, arm="base"):
        rows = [trial.parse_sample(row, 1024, arm, i) for i, (_, row) in enumerate(records(arm)[1:-1])]
        return {
            "schema": trial.SCHEMA, "arm": arm, "identity": ident(), "contexts": [1024], "rows": rows,
            "rig": {"cap_w": 175, "boundary_samples": 9, "max_vram_bytes_hbm_c_junction_c": self.rig()},
        }

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, "-B", str(SCRIPT), *map(str, args)],
            capture_output=True, check=False, text=True,
        )

    def capture(self, text, arm="head"):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            pin = tmp / "pin.json"
            pin.write_text(json.dumps(ident()))
            args = type("Args", (), {"identity": pin, "arm": arm, "context": 1024})()
            with mock.patch.object(trial, "rig_sample", side_effect=self.rig):
                return trial.capture(args, io.StringIO(text))

    def test_from_native_stream_to_comparison(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            pin = tmp / "pin.json"
            pin.write_text(json.dumps(ident()))
            for arm in ("base", "head", "restore"):
                argv = [str(SCRIPT), "capture", "--identity", str(pin), "--arm", arm,
                        "--context", "1024", "--out", str(tmp / arm)]
                with (mock.patch.object(trial, "rig_sample", side_effect=self.rig),
                      mock.patch.object(sys, "argv", argv),
                      mock.patch.object(sys, "stdin", io.StringIO(wire(records(arm))))):
                    trial.main()
            r = self.cli("compare", tmp / "base", tmp / "head", tmp / "restore")
            self.assertEqual(r.returncode, 0, r.stderr)
            res = json.loads(r.stdout)["results"]
            self.assertEqual(len(res), 3)
            self.assertEqual((res[0]["dispatch"], res[1]["candidate_p50"]), ("observed", 235.0))
            self.assertNotIn("diagnostic", (tmp / "head").read_text())

    def test_no_dispatch_does_not_count_as_evidence(self):
        b, c, r = [self.doc(arm) for arm in ("base", "both", "restore")]
        c["rows"][3]["hits"][1] = 0
        self.assertTrue(all(x["dispatch"] == "not_observed_for_all_runs" for x in trial.compare(b, c, r)["results"]))

    def test_three_way_interaction_requires_all_actual_dispatches(self):
        b, c, r = [self.doc(arm) for arm in ("base", "all", "restore")]
        self.assertTrue(all(x["dispatch"] == "observed" for x in trial.compare(b, c, r)["results"]))
        c["rows"][-1]["hits"][2] = 0
        self.assertTrue(all(x["dispatch"] == "not_observed_for_all_runs" for x in trial.compare(b, c, r)["results"]))

    def test_ignore_warmup_and_show_restore_drift(self):
        b, c, r = [self.doc(arm) for arm in ("base", "head", "restore")]
        for x in r["rows"]:
            x["prefill_tok_s"] = 11264
        c["rows"][0]["prefill_tok_s"] = 10**10
        row = trial.compare(b, c, r)["results"][0]
        self.assertEqual(row["candidate_p50"], 10240)
        self.assertAlmostEqual(row["base_restore_drift_pct"], 10)

    def test_reject_bad_evidence(self):
        for mutate in [
            lambda d: d["identity"].update(executable="1" * 64),
            lambda d: d["rows"][3].update(output_sha="f" * 64),
            lambda d: d["rows"][3].update(prompt_sha="f" * 64),
            lambda d: d["rows"][3].update(rep=0),
            lambda d: d["rows"].pop(),
            lambda d: d["rows"][3].update(output=1),
            lambda d: d["rows"][2].update(hits=[1, 1]),
            lambda d: d["rows"][1].update(decode_tok_s=float("nan")),
        ]:
            b, c, r = [self.doc(arm) for arm in ("base", "head", "restore")]
            mutate(c)
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                trial.compare(b, c, r)

    def test_stream_rejects_spurious_data_and_wrong_execution(self):
        for mutate in [
            lambda r: r.pop(),  # no validated teardown
            lambda r: r.pop(2),
            lambda r: r.insert(0, r[0]),  # duplicate begin
            lambda r: r.append(r[-1]),  # duplicate done
            lambda r: r[1][1].update(draft_tokens=1),
            lambda r: r[1][1].update(cache_hits=1),
            lambda r: r[1][1].update(raw=0),
            lambda r: r[1][1].update(chats=2),
            lambda r: r[1][1].update(pair_calls=1),
            lambda r: r[1][1].update(generated_tokens=47),
            lambda r: r[1][1].update(ctx=4096),
            lambda r: r[1][1].update(extra_text="must not be persisted"),
            lambda r: r[1][1].update(output_sha256="f" * 64),
        ]:
            recs = records("head")
            mutate(recs)
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                self.capture(wire(recs))
        for text in [wire(records("head")) + "VJ_TG_X {}\n", "VJ_TG_SAMPLE {not-json}\n",
                     "x" * 4097 + "\n", wire(records("head")) + "partial"]:
            with self.assertRaises(ValueError):
                self.capture(text)

    def test_real_sensor_file_shapes_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            cards = [Path(d) / str(i) for i in range(3)]
            for card in cards:
                h = card / "hwmon/hwmon0"
                h.mkdir(parents=True)
                (h / "name").write_text("amdgpu")
                (h / "power1_cap").write_text("175000000")
                (h / "temp2_input").write_text("70000")
                (h / "temp3_input").write_text("60000")
                (card / "mem_info_vram_used").write_text(str(24 << 30))
                (card / "ras").mkdir()
                (card / "ras/umc_err_count").write_text("ue: 0\nde: 0\n")
            self.assertEqual(trial.rig_sample(cards), self.rig())
            for rel, value in [
                ("mem_info_vram_used", str(trial.MAX_VRAM + 1)),
                ("hwmon/hwmon0/power1_cap", "200000000"),
                ("ras/umc_err_count", "ue: 0\n"),
            ]:
                f = cards[-1] / rel
                original = f.read_text()
                f.write_text(value)
                with self.subTest(rel=rel), self.assertRaises(ValueError):
                    trial.rig_sample(cards)
                f.write_text(original)

    def test_wrong_gguf_rejected_before_hash_or_build(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            p = tmp / "model"
            p.write_bytes(b"wrong format")
            r = self.cli("identify", "--gguf", p, "--ple", p, "--build", tmp, "--out", tmp / "pin")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("do not load", r.stderr)
            self.assertFalse((tmp / "pin").exists())


if __name__ == "__main__":
    unittest.main()
