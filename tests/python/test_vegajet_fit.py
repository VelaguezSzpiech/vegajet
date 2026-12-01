#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU tests for `vegajet fit` (VJ-214) and the error catalogue (VJ-219, CPU part).

Run from the repository root:
  python3 -m unittest discover -s tests/python -p 'test_vegajet_fit*.py'
"""
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOLS = os.path.join(ROOT, "tools")
FIXTURES = os.path.join(ROOT, "tests", "fixtures", "fit")
PROFILE = os.path.join(FIXTURES, "hw_profile.mi50x3.json")
CATALOG = os.path.join(FIXTURES, "catalog.sample.json")
MANIFEST = CATALOG + ".sha256"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load %s" % path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fit = _load("vegajet_fit_under_test", os.path.join(TOOLS, "vegajet_fit.py"))


def run_cli(args):
    proc = subprocess.run(
        [sys.executable, os.path.join(TOOLS, "vegajet_fit.py")] + args,
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return proc.returncode, proc.stdout, proc.stderr


def run_json(args):
    rc, out, err = run_cli(args + ["--json"])
    if rc != 0:
        raise AssertionError("fit failed rc=%d: %s" % (rc, err))
    return json.loads(out)


class PlannerImportTest(unittest.TestCase):
    def test_solver_is_imported_not_copied(self):
        self.assertEqual(os.path.realpath(fit.plan_mod.__file__),
                         os.path.realpath(os.path.join(TOOLS, "vegajet_plan.py")))
        self.assertIs(fit.plan, fit.plan_mod.plan)


class ProfileTest(unittest.TestCase):
    def test_profile_maps_to_planner_cards(self):
        with open(PROFILE, "r", encoding="utf-8") as f:
            doc = json.load(f)
        self.assertEqual(fit.cards_from_profile(doc), ["mi50-32", "mi50-32", "mi50-32"])

    def test_unsupported_card_has_a_catalogue_code(self):
        doc = {"schema": 1, "gpus": [{"cu": 16, "vram_bytes": 1 << 30}]}
        with self.assertRaises(fit.FitError) as ctx:
            fit.cards_from_profile(doc)
        self.assertEqual(ctx.exception.code, "VJ-E0036")

    def test_bad_profile_schema_has_a_catalogue_code(self):
        with self.assertRaises(fit.FitError) as ctx:
            fit.cards_from_profile({"schema": 99, "gpus": []})
        self.assertEqual(ctx.exception.code, "VJ-E0026")

    def test_profile_host_ram_auto_detection_and_override(self):
        with open(PROFILE, "r", encoding="utf-8") as f:
            base = json.load(f)
        # Profile without host RAM fields falls back to existing defaults (128 GB, 40 GB/s).
        doc_default = run_json(["--profile", PROFILE, "--catalog", CATALOG])
        self.assertEqual(doc_default["rig"]["ram_gb"], 128.0)
        self.assertEqual(doc_default["rig"]["ram_bw_gbs"], 40.0)

        with tempfile.TemporaryDirectory() as tmp:
            prof_path = os.path.join(tmp, "hw_profile.json")
            with_ram = dict(base)
            with_ram["host_ram_gb"] = 256.0
            with_ram["host_ram_bw_gbs"] = 85.0
            with open(prof_path, "w", encoding="utf-8") as f:
                json.dump(with_ram, f)

            # Auto-consumed when --ram-gb / --ram-bw are omitted.
            doc_auto = run_json(["--profile", prof_path, "--catalog", CATALOG])
            self.assertEqual(doc_auto["rig"]["ram_gb"], 256.0)
            self.assertEqual(doc_auto["rig"]["ram_bw_gbs"], 85.0)

            # Explicit CLI flags override profile values.
            doc_override = run_json(["--profile", prof_path, "--ram-gb", "64", "--ram-bw", "30",
                                     "--catalog", CATALOG])
            self.assertEqual(doc_override["rig"]["ram_gb"], 64.0)
            self.assertEqual(doc_override["rig"]["ram_bw_gbs"], 30.0)


class CatalogVerifyTest(unittest.TestCase):
    def test_detached_manifest_verifies(self):
        info = fit.verify_catalog(CATALOG, required=True)
        self.assertTrue(info["verified"])
        with open(CATALOG, "rb") as f:
            self.assertEqual(info["sha256"], hashlib.sha256(f.read()).hexdigest())

    def test_json_manifest_form(self):
        with tempfile.TemporaryDirectory() as tmp:
            mpath = os.path.join(tmp, "manifest.json")
            with open(CATALOG, "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()
            with open(mpath, "w", encoding="utf-8") as f:
                json.dump({"schema": "vegajet-catalog-sha256/1",
                           "files": {os.path.basename(CATALOG): digest}}, f)
            info = fit.verify_catalog(CATALOG, manifest_path=mpath, required=True)
            self.assertTrue(info["verified"])

    def test_mismatch_is_rejected(self):
        rc, _, err = run_cli(["--cards", "mi50-32:3", "--catalog", CATALOG,
                              "--sha256", "0" * 64])
        self.assertEqual(rc, 2)
        self.assertIn("VJ-E0038", err)

    def test_required_signature_without_manifest_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = os.path.join(tmp, "catalog.sample.json")
            shutil.copyfile(CATALOG, copy)
            rc, _, err = run_cli(["--cards", "mi50-32:3", "--catalog", copy,
                                  "--require-signature"])
            self.assertEqual(rc, 2)
            self.assertIn("VJ-E0039", err)

    def test_invalid_catalog_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = os.path.join(tmp, "catalog.json")
            with open(bad, "w", encoding="utf-8") as f:
                f.write("{not json")
            rc, _, err = run_cli(["--cards", "mi50-32:3", "--catalog", bad])
            self.assertEqual(rc, 2)
            self.assertIn("VJ-E0037", err)


class FitOutputTest(unittest.TestCase):
    def test_profile_and_shorthand_agree(self):
        by_cards = run_json(["--cards", "mi50-32:3", "--ram-gb", "128",
                             "--ram-bw", "40", "--catalog", CATALOG])
        by_profile = run_json(["--profile", PROFILE, "--ram-gb", "128",
                               "--ram-bw", "40", "--catalog", CATALOG])
        a = {m["id"]: m for m in by_cards["models"]}
        b = {m["id"]: m for m in by_profile["models"]}
        self.assertEqual(set(a), set(b))
        for mid in a:
            self.assertEqual(a[mid]["fits"], b[mid]["fits"])
            if a[mid]["fits"]:
                self.assertAlmostEqual(a[mid]["plan"]["tok_s"], b[mid]["plan"]["tok_s"], places=6)

    def test_json_schema_and_verification(self):
        doc = run_json(["--cards", "mi50-32:3", "--catalog", CATALOG,
                        "--goal", "coding", "--require-signature"])
        self.assertEqual(doc["schema"], "vegajet-fit/1")
        self.assertEqual(doc["goal"], "coding")
        self.assertTrue(doc["catalog"]["verified"])
        self.assertEqual(doc["rig"]["n_cards"], 3)
        self.assertEqual(doc["rig"]["card_summary"], "3× Instinct MI50 32GB (gfx906)")
        ids = [m["id"] for m in doc["models"]]
        self.assertIn("qwen3-235b-a22b", ids)
        self.assertIn("deepseek-v3-671b", ids)

    def test_ranks_by_goal_and_explains_non_fits(self):
        doc = run_json(["--cards", "mi50-32:3", "--ram-gb", "128", "--ram-bw", "40",
                        "--catalog", CATALOG, "--goal", "coding"])
        models = {m["id"]: m for m in doc["models"]}
        fits = [m for m in doc["models"] if m["fits"]]
        self.assertTrue(fits)
        self.assertEqual(fits[0]["id"], "qwen3-235b-a22b",
                         "highest coding score that clears 20 tok/s should rank first")
        self.assertEqual([m["rank"] for m in fits], list(range(1, len(fits) + 1)))
        deepseek = models["deepseek-v3-671b"]
        self.assertFalse(deepseek["fits"])
        self.assertIsNone(deepseek["rank"])
        self.assertIn("GB", deepseek["reason"])
        for m in fits:
            self.assertGreaterEqual(m["plan"]["tok_s"], 0.0)
            self.assertGreater(m["plan"]["quality_retention"], 0.0)
            self.assertIn("quant", m["plan"])

    def test_measured_score_is_labelled(self):
        doc = run_json(["--cards", "mi50-32:3", "--catalog", CATALOG, "--goal", "coding"])
        ornith = [m for m in doc["models"] if m["id"] == "ornith-122b"][0]
        self.assertEqual(ornith["score_meta"].get("kind"), "measured")

    def test_speed_floor_filters_and_flags(self):
        doc = run_json(["--cards", "mi50-32:3", "--ram-gb", "128", "--ram-bw", "40",
                        "--catalog", CATALOG, "--speed-floor", "200"])
        fits = [m for m in doc["models"] if m["fits"]]
        self.assertEqual(fits[0]["id"], "gpt-oss-120b")
        self.assertTrue(fits[0]["meets_speed_floor"])
        self.assertTrue(any(not m["meets_speed_floor"] for m in fits))

    def test_long_context_uses_a_larger_default_context(self):
        doc = run_json(["--cards", "mi50-32:3", "--catalog", CATALOG, "--goal", "long-context"])
        self.assertEqual(doc["context_tokens"], 131072)

    def test_new_catalog_model_is_registered_from_its_dimensions(self):
        entry = {
            "id": "unit-test-new-model",
            "display_name": "Unit Test Model",
            "params_total_b": 20, "params_active_b": 20.0, "layers": 32,
            "experts": 0, "top_k": 0, "routed_expert_fraction": 0.0,
            "kv_kib_per_token_q8": 64,
        }
        key = fit.register_model(entry)
        self.assertEqual(key, "unit-test-new-model")
        self.assertIn(key, fit.plan_mod.MODELS)
        self.assertEqual(fit.plan_mod.MODELS[key][0], "Unit Test Model")
        del fit.plan_mod.MODELS[key]

    def test_text_table_has_a_detected_line(self):
        rc, out, err = run_cli(["--cards", "mi50-32:3", "--catalog", CATALOG])
        self.assertEqual(rc, 0, err)
        self.assertIn("Detected: 3× Instinct MI50 32GB (gfx906)", out)
        self.assertIn("Does not fit:", out)


class ErrorCatalogueTest(unittest.TestCase):
    def setUp(self):
        self.json_path = os.path.join(ROOT, "docs", "errors.json")
        self.md_path = os.path.join(ROOT, "docs", "ERRORS.md")
        with open(self.json_path, "r", encoding="utf-8") as f:
            self.doc = json.load(f)

    def test_schema_and_code_range(self):
        self.assertEqual(self.doc["schema"], "vegajet-errors/1")
        codes = self.doc["codes"]
        self.assertGreaterEqual(len(codes), 20)
        self.assertLessEqual(len(codes), 9999)  # four-digit VJ-Exxxx space
        wanted = ["VJ-E%04d" % i for i in range(1, len(codes) + 1)]
        self.assertEqual([e["code"] for e in codes], wanted)

    def test_every_entry_is_actionable(self):
        for e in self.doc["codes"]:
            for key in ("code", "title", "message", "cause", "fix", "source"):
                self.assertTrue(str(e.get(key, "")).strip(), "%s has empty %s" % (e.get("code"), key))
            self.assertTrue(len(e["fix"]) >= 20, "%s fix is too terse" % e["code"])

    def test_markdown_matches_json(self):
        with open(self.md_path, "r", encoding="utf-8") as f:
            md = f.read()
        for e in self.doc["codes"]:
            self.assertIn("`%s`" % e["code"], md)
            self.assertIn(e["title"], md)


if __name__ == "__main__":
    unittest.main()
