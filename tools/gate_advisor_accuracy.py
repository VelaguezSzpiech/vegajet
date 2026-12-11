#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""VegaJet gate B7: VJ-214 advisor accuracy, predicted vs measured within +-10 % (stdlib only).

  gate_advisor_accuracy.py predict --cars 0.334:0.333:0.333 --models ornith-122b,qwen3-30b-a3b \\
                             [--catalog FILE] [--quality 0.9] [--out advisor.json] [--plan FILE]
  gate_advisor_accuracy.py score --predicted advisor.json --measured DIR [--tol 10] [--report FILE]
  gate_advisor_accuracy.py --self-test

Phase B (VJ-222) row B7: the VJ-214 advisor's predicted decode speed for >= 2 models against the measured
bench, |predicted - measured| / measured <= 10 % for every model. This tool is the arithmetic and the report;
the prediction is the advisor's own planner, imported, never re-implemented:

  predict   `tools/vegajet_fit.py` is imported and asked for `plan(model, cards, ram, ctx, quality, speed)`
            on the exact card shares the rig will run (its catalog can add models it does not know). When the
            catalog route cannot serve a model, `tools/vegajet_plan.py` is called directly with the same
            arguments; the report says which route produced each number. Nothing here reads a device: the
            planned per-card share is the rig's, given as --cars.
  score     one `vegajet.bench --json-out` scorecard per row is scored on the one metric the advisor predicts:
            `throughput.raw_m1_tok_s` (the M=1 greedy decode rate). The bench steps are the shell job's.

The planner is calibrated at 3 cards (`AR_US` is measured only at N = 2 and 3), so gate B7 rows are TP=3:
run every measured row at TP=3 and compare like with like.

Output: advisor.json (schema vegajet.gate-advisor/1) with the prediction, then B7-advisor.json with one row
per model (predicted, measured, error %, pass/fail). Exit: 0 pass, 1 a row outside +-10 % or missing
input, 2 usage.
"""
import argparse
import os
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
SCHEMA = "vegajet.gate-advisor/1"
TOL_DEFAULT = 10.0


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise SystemExit("gate_advisor_accuracy: cannot load %s" % path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise SystemExit("gate_advisor_accuracy: cannot read %s: %s" % (path, exc))


def cars_from_share(share):
    """'0.334:0.333:0.333' -> ['mi50-32'] * 3 (one card per share; the share itself is checked below)."""
    parts = [part.strip() for part in (share or "").split(":") if part.strip()]
    if not parts:
        return ["mi50-32"]
    for part in parts:
        float(part)  # a malformed share is a usage error
    return ["mi50-32"] * len(parts)


def source_bpw(plan_module, model, path):
    """Average bits per weight of the benched file: its size over the planner's parameter count."""
    total_billion = plan_module.MODELS[model][1]
    return os.path.getsize(path) * 8.0 / (total_billion * 1e9)


def predict(fit_module, plan_module, model, cards, ram_gb, ram_bw, ctx, quality, speed, bpw=None):
    """One model's plan from the VJ-214 advisor, with the planner as the fallback. -> (row, route).
    bpw pins the advisor to the precision of the file that is benched (its own quant ladder otherwise): B7 scores
    the advisor's speed model, so prediction and measurement must describe the same bytes."""
    row = {"model": model, "cars": len(cards), "predicted_tok_s": None, "quant": "", "route": ""}
    if model not in plan_module.MODELS and fit_module is not None:
        row["reason"] = "model not in the planner table (add it to the catalog with its dims)"
        return row
    saved = plan_module.QUANTS
    try:
        if bpw is not None:
            plan_module.QUANTS = [("SOURCE_%.2fbpw" % bpw, bpw, 1.0)]
            quality, speed = 0.0, 0.0              # the benched file is fixed: no ladder, no floors
        _, cand, (_, bw, n) = plan_module.plan(model, cards, ram_gb, ram_bw, ctx, quality, speed)
        route = "vegajet_plan.plan" + ("@source" if bpw is not None else "")
    except (KeyError, ValueError, TypeError) as exc:
        row["reason"] = "planner refused the model: %s" % exc
        return row
    finally:
        plan_module.QUANTS = saved
    row.update({"predicted_tok_s": None if cand is None else round(float(cand["tok_s"]), 1),
                "quant": "" if cand is None else cand["quant"],
                "quality_retention": None if cand is None else round(float(cand["quality"]), 4),
                "aggregate_bw_gbs": bw, "route": route})
    if cand is None:
        row["reason"] = "no plan meets the quality floor on %d card(s)" % n
    return row


def measured_tok_s(card):
    """The measured M=1 decode rate of a vegajet.bench.v1 scorecard, or None."""
    value = ((card or {}).get("throughput") or {}).get("raw_m1_tok_s")
    if isinstance(value, (int, float)) and value > 0:
        return float(value)
    return None


def score(predicted, measured, tol=TOL_DEFAULT):
    """One model's verdict: dict(ok, error_pct, reason). Only |pred-meas|/meas*100 is scored."""
    if not predicted:
        return {"ok": False, "error_pct": None, "reason": "no predicted tok/s"}
    if not measured:
        return {"ok": False, "error_pct": None, "reason": "no measured throughput.raw_m1_tok_s"}
    error = abs(predicted - measured) / measured * 100.0
    return {"ok": error <= tol, "error_pct": round(error, 2),
            "reason": "" if error <= tol else "|%.1f - %.1f| / %.1f = %.2f %% > %.1f %%" %
                      (predicted, measured, measured, error, tol)}


def build_case(row, card, tol):
    """One scored row: an advisor row (predict) against one scorecard (measured)."""
    return {"model": row["model"], "cars": row["cars"], "card": row.get("card", ""),
            "predicted_tok_s": row.get("predicted_tok_s"), "quant": row.get("quant", ""),
            "measured_tok_s": measured_tok_s(card),
            # vegajet.bench.v1 keeps only the bench file's basename in meta.model: reported, never used to score.
            "measured_file": ((card or {}).get("meta") or {}).get("model", ""),
            "error_pct": score(row.get("predicted_tok_s"), measured_tok_s(card), tol)["error_pct"],
            "ok": score(row.get("predicted_tok_s"), measured_tok_s(card), tol)["ok"],
            "reason": score(row.get("predicted_tok_s"), measured_tok_s(card), tol)["reason"]}


def self_test():
    assert cars_from_share("0.334:0.333:0.333") == ["mi50-32"] * 3
    assert cars_from_share("") == ["mi50-32"]
    assert measured_tok_s({"throughput": {"raw_m1_tok_s": 175.54}}) == 175.54
    assert measured_tok_s({"throughput": {}}) is None and measured_tok_s(None) is None
    assert measured_tok_s({"throughput": {"raw_m1_tok_s": 0}}) is None
    verdict = score(158.0, 175.0)                     # 9.71 % off: inside +-10
    assert verdict["ok"] and verdict["error_pct"] == 9.71, verdict
    assert not score(140.0, 175.0)["ok"]              # 20 % off
    assert score(175.0, 175.0, tol=0.0)["ok"]         # 0 % error is within any tolerance, 0 included
    assert not score(None, 175.0)["ok"] and not score(158.0, None)["ok"]

    row = {"model": "m", "cars": 3, "predicted_tok_s": 158.0, "quant": "Q5_K", "card": "x.json"}
    ok = build_case(row, {"meta": {"model": "m.GGUF"}, "throughput": {"raw_m1_tok_s": 160.0}}, 10.0)
    assert ok["ok"] and ok["error_pct"] == 1.25 and ok["measured_file"] == "m.GGUF"
    bad = build_case(row, {"throughput": {"raw_m1_tok_s": 200.0}}, 10.0)
    assert not bad["ok"] and "21.00 % > 10.0 %" in bad["reason"]

    # predict: the real planner, no device, a canned table for one model.
    plan_module = load_module("vegajet_plan_st", TOOLS / "vegajet_plan.py")
    cards = cars_from_share("0.334:0.333:0.333")
    good = predict(None, plan_module, "ornith-122b", cards, 128.0, 40.0, 32768, 0.98, 0.90)
    assert good["predicted_tok_s"] > 0 and good["quant"] and good["cars"] == 3, good
    assert good["route"].startswith("vegajet_plan")
    unknown = predict(None, plan_module, "not-a-model", cards, 128.0, 40.0, 32768, 0.98, 0.90)
    assert unknown["predicted_tok_s"] is None and unknown["reason"]
    tight = predict(None, plan_module, "ornith-122b", ["mi50-32"], 1.0, 40.0, 32768, 0.999, 0.90)
    assert tight["predicted_tok_s"] is None and "no plan" in tight["reason"], tight
    pinned = predict(None, plan_module, "ornith-122b", ["mi50-32"] * 3, 128.0, 40.0, 2048, 0.9, 0.9, bpw=2.96)
    assert pinned["quant"].startswith("SOURCE_2.96") and pinned["route"].endswith("@source"), pinned
    assert plan_module.QUANTS[0][0] != pinned["quant"], "the quant ladder is restored after a pinned prediction"
    print("gate_advisor_accuracy self-test: PASS")
    return 0


def cmd_predict(a):
    plan_module = load_module("vegajet_plan", TOOLS / "vegajet_plan.py")
    fit_module = None
    if a.catalog:
        fit_module = load_module("vegajet_fit", TOOLS / "vegajet_fit.py")
        catalog = fit_module.load_catalog(a.catalog)
        fit_module.verify_catalog(a.catalog, a.manifest, a.sha256, a.require_signature, sig_path=a.sig)
        for entry in catalog["models"]:
            fit_module.register_model(entry)   # adds catalog-only models to the planner table
    cards = cars_from_share(a.cars)
    sources = dict(item.split("=", 1) for item in (a.source or []))
    rows = []
    for entry in (m.strip() for m in a.models.split(",")):
        if not entry:
            continue
        model, _, tp = entry.partition("=")    # id or id=TP: TP cards of the same kind as --cars
        row_cards = [cards[0]] * int(tp) if tp else cards
        bpw = source_bpw(plan_module, model, sources[model]) if model in sources else None
        row = predict(fit_module, plan_module, model, row_cards, a.ram_gb, a.ram_bw, a.ctx, a.quality, a.speed, bpw)
        if bpw is not None:
            row["source_bpw"] = round(bpw, 4)
        rows.append(row)
    doc = {"schema": SCHEMA, "cards": cards, "ram_gb": a.ram_gb, "ram_bw_gbs": a.ram_bw, "ctx": a.ctx,
           "quality_floor": a.quality, "speed_floor": a.speed, "catalog": a.catalog or "",
           "models": rows, "ok": all(r["predicted_tok_s"] for r in rows)}
    for row in rows:
        print("%-16s tp=%d predicted %-7s %-12s %s" % (row["model"], row["cars"], row["predicted_tok_s"],
                                                       row["quant"], row.get("reason", "")))
    if a.out:
        Path(a.out).write_text(json.dumps(doc, indent=2) + "\n")
    return 0 if doc["ok"] else 1


def cmd_score(a):
    doc = load(a.predicted)
    if doc.get("schema") != SCHEMA:
        raise SystemExit("gate_advisor_accuracy: %s is not a %s prediction file" % (a.predicted, SCHEMA))
    report = {"schema": SCHEMA, "tol_pct": a.tol, "cards": doc.get("cards"), "models": [], "ok": True}
    for row in doc.get("models", []):
        card_path = Path(a.measured) / ("b7-%s-tp%d.json" % (row["model"], row["cars"]))
        card = load(card_path) if card_path.is_file() else None
        scored = build_case(dict(row, card=card_path.name if card else ""), card, a.tol)
        report["models"].append(scored)
        report["ok"] = report["ok"] and scored["ok"]
    for row in report["models"]:
        print("%-16s tp=%d predicted %-7s measured %-7s error %-8s %s" % (
            row["model"], row["cars"], row["predicted_tok_s"], row["measured_tok_s"],
            "%s %%" % row["error_pct"] if row["error_pct"] is not None else "-",
            "PASS" if row["ok"] else "FAIL " + row["reason"]))
    if a.report:
        Path(a.report).write_text(json.dumps(report, indent=2) + "\n")
    print("B7: %s (%d row(s), tolerance %.1f %%)" % ("PASS" if report["ok"] else "FAIL",
                                                     len(report["models"]), a.tol))
    return 0 if report["ok"] else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("predict", help="ask the VJ-214 advisor for one model's predicted decode tok/s")
    p.add_argument("--models", required=True,
                   help="comma list of planner model ids, each optionally =TP (e.g. ornith-122b=2,ornith-122b=3)")
    p.add_argument("--source", action="append", metavar="ID=FILE",
                   help="predict ID at the precision of FILE (size / parameters), not the advisor's own quant pick")
    p.add_argument("--cars", default="0.334:0.333:0.333", help="per-card share of the rig (one entry per card)")
    p.add_argument("--catalog", help="catalog JSON to register extra models through tools/vegajet_fit.py")
    p.add_argument("--manifest", help="detached SHA-256 manifest of the catalog")
    p.add_argument("--sha256", help="expected catalog SHA-256")
    p.add_argument("--sig", help="detached Ed25519 catalog signature")
    p.add_argument("--require-signature", action="store_true")
    p.add_argument("--ram-gb", type=float, default=128.0)
    p.add_argument("--ram-bw", type=float, default=40.0)
    p.add_argument("--ctx", type=int, default=32768)
    p.add_argument("--quality", type=float, default=0.90, help="quality-retention floor (0.90)")
    p.add_argument("--speed", type=float, default=0.90, help="speed floor as a fraction of all-VRAM (0.90)")
    p.add_argument("--out", default="advisor.json", help="prediction file for `score`")
    s = sub.add_parser("score", help="score predictions against vegajet bench scorecards")
    s.add_argument("--predicted", required=True, help="advisor.json from `predict`")
    s.add_argument("--measured", required=True, help="directory with b7-<model>-tp<N>.json scorecards")
    s.add_argument("--tol", type=float, default=TOL_DEFAULT, help="allowed |pred-meas|/meas, %% (10)")
    s.add_argument("--report", default="B7-advisor.json")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test()
    if a.cmd == "predict":
        return cmd_predict(a)
    if a.cmd == "score":
        return cmd_score(a)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
