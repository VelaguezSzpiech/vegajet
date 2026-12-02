#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""VegaJet gate B6: GPU matrix TP 1,2,3 with the TP=1 preflight refusal (stdlib only).

  gate_gpu_matrix.py --vegajet BIN --model FILE [--tp 1,2,3] [--baseline-dir DIR] [--max-drop 2]
                     [--cards 0,2] [--out-dir DIR] [--runner CMD] [--bench-arg ARG ...] [--dry-run]
  gate_gpu_matrix.py --self-test

Phase B (VJ-222) row B6 is a TP matrix 1,2,3 on the reference model. The reference model (Ornith-122B,
42.8 GiB per GPU at TP=1) does not fit one 32 GiB MI50, so its TP=1 arm is evidence of a *refusal*, not of a
benchmark: the engine must say why, exit non-zero, and allocate no GPU memory.

  refusal arm (TP=1)
      `vegajet bench MODEL --tp 1 --gpu <first card> --json-out WORK/tp1.json` must
        * exit non-zero,
        * print a line naming the shortfall (a `VJ-E` code, `needs <x> per GPU`, or `VJ_GPU_DEVICES`),
        * write its scorecard (bench writes one on every exit path) with `plan_status` other than "fits"
          and `executed: false`.
      An accepted TP=1 (exit 0) is a WARN, not a pass: the refusal this model is documented to produce
      did not happen, and the report says so.

  matrix arm (the other sizes)
      per TP: `vegajet bench MODEL --tp N --gpu <N cards> --json-out WORK/tpN.json`, then
      `tools/ci_regression.py --gpu-matrix N --from-json WORK` gates that scorecard: 0 B spill, 0 UE/DE,
      one complete 32/32 and one complete 129/129 parity, and every throughput / KLD / TMem metric within
      --max-drop % of --baseline-dir/tpN.json (one-sided). TP=2 must run on the even-split pair: pass
      --cards 0,2,3 so TP=2 uses 0,2 and TP=3 uses all three (ci_regression takes the first N).
      Each bench goes through --runner, or through `tools/rig_queue.sh --cards <the N cards of that TP>`
      so the locks match the devices the engine is given.

Output: --out-dir/B6-gate.json (schema vegajet.gate-gpu-matrix/1), one entry per TP plus `ok` for the row,
the bench logs and the gate logs. Exit: 0 pass, 1 a TP failed, 2 usage or precondition.

Nothing here opens /dev/kfd: every GPU command is a subprocess (`vegajet` under the rig queue, and
`ci_regression.py` for the gates).
"""
import argparse
import json
import os
import shutil
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = "vegajet.gate-gpu-matrix/1"
# core/portability.cpp check_fit() phrases a shortfall as "<model> needs <x> per GPU ... GPU <i> has <y>.",
# bench.cpp prints it as "[vegajet] <message>". A usage error names VJ_GPU_DEVICES. A crash names neither.
REFUSAL_MARKERS = (" needs ", "per GPU", "VJ-E", "VJ_GPU_DEVICES", "does not fit")


def load_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def classify_refusal(rc, output, card):
    """Verdict of the TP=1 arm -> dict(ok, problems, message). Never trusts the exit code alone."""
    problems = []
    lines = [line for line in (output or "").splitlines() if line.strip()]
    named = [line for line in lines if any(marker in line for marker in REFUSAL_MARKERS)]
    if rc == 0:
        problems.append("exit 0: the engine accepted a plan that does not fit one card")
    elif not named:
        problems.append("non-zero exit without a message naming the shortfall (crash or usage error?)")
    meta = (card or {}).get("meta") or {}
    if not card:
        problems.append("no scorecard (bench --json-out must write one on every exit path)")
    else:
        if meta.get("plan_status") == "fits":
            problems.append("scorecard plan_status is \"fits\"")
        if meta.get("executed") is True:
            problems.append("scorecard says executed: true (GPU memory was allocated)")
        if meta.get("tp") not in (None, 1):
            problems.append("scorecard records tp=%s, not 1" % meta.get("tp"))
    return {"ok": not problems, "problems": problems, "message": named[-2:]}


def plan_rows(sizes):
    """[1,2,3] -> [(1, 'refuse'), (2, 'bench'), (3, 'bench')] in the caller's order."""
    return [(n, "refuse" if n == 1 else "bench") for n in sizes]


def validate(sizes, baseline_dir, model, refuse_tp1):
    """Preconditions -> list of problems (empty when the run may start)."""
    bad = []
    if not sizes:
        return ["--tp needs TP sizes (e.g. --tp 1,2,3)"]
    out_of_range = [n for n in sizes if n < 1 or n > 8]
    repeated = len(set(sizes)) != len(sizes)
    if out_of_range:
        bad.append("--tp takes TP sizes 1..8 (e.g. --tp 1,2,3)")
    if repeated:
        bad.append("--tp repeats a size")
    if not out_of_range and not repeated:
        if 1 in sizes and len(sizes) == 1 and not refuse_tp1:
            bad.append("--tp 1 with --allow-tp1-fit is a single bench row; add the sizes that fit (e.g. 1,2,3)")
        elif 1 in sizes and len(sizes) == 1:
            bad.append("--tp 1 alone has no matrix arm: B6 needs the TP=1 refusal and the sizes that fit "
                       "(e.g. --tp 1,2,3)")
    if baseline_dir:
        missing = ["tp%d.json" % n for n in sizes
                   if n != 1 and not (Path(baseline_dir) / ("tp%d.json" % n)).is_file()]
        if missing:
            bad.append("--baseline-dir lacks %s" % ", ".join(missing))
        if 1 in sizes:
            bad.append("--baseline-dir cannot hold a tp1.json for a model that does not fit one card; "
                       "run the scored matrix as --tp 2,3 (or leave --baseline-dir out)")
    if model and not Path(model).is_file():
        bad.append("model file not found: %s" % model)
    return bad


def devices_for(cards, env_devices, n):
    """The N device indices TP=n uses: the first N of --cards / VJ_GPU_DEVICES, else 0-(N-1) (ci_regression's rule)."""
    sel = cards or env_devices or ""
    ids = [part.strip() for part in sel.split(",") if part.strip()]
    if ids and all(part.isdigit() for part in ids):
        return ids[:n]
    return [str(i) for i in range(n)]


def lock_refusal(devices, rig_cards):
    """rig_queue.sh refuses any card index >= RIG_N_CARDS: say so here instead of running a job that cannot start."""
    if not rig_cards or not rig_cards.isdigit():
        return None
    over = [index for index in devices if index.isdigit() and int(index) >= int(rig_cards)]
    if over:
        return ("card %s is not on this rig (RIG_N_CARDS=%s): pass --cards with the rig's own indices"
                % (",".join(over), rig_cards))
    return None


def run_cmd(cmd, env, dry):
    if dry:
        print("  $ " + " ".join(shlex.quote(str(c)) for c in cmd))
        return 0, ""
    proc = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, env=env)
    return proc.returncode, proc.stdout + proc.stderr


def bench_cmd(vegajet, model, n, card_path, bench_args, runner, devices):
    cmd = [vegajet, "bench", model, "--tp", str(n), "--gpu", ",".join(devices), "--json-out", str(card_path)]
    cmd += list(bench_args)
    if runner:
        return shlex.split(runner) + cmd
    # bash, not sys.executable: the queue is a shell script (and its result depends on bash, flock and fuser).
    return ["bash", str(ROOT / "tools" / "rig_queue.sh"), "--cards", ",".join(devices), "--"] + cmd


def gate_cmd(work, n, max_drop, baseline_dir):
    cmd = [sys.executable, str(ROOT / "tools" / "ci_regression.py"), "--gpu-matrix", str(n),
           "--from-json", str(work), "--max-drop", str(max_drop), "--report", str(work / ("ci-tp%d.json" % n))]
    if baseline_dir:
        cmd += ["--baseline-dir", baseline_dir]
    return cmd


def run_gate(vegajet, model, sizes, out_dir, cards, runner, baseline_dir, max_drop, bench_args, dry):
    out_dir = Path(out_dir)
    if not dry:
        out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    if cards:
        env["VJ_GPU_DEVICES"] = cards
    work = out_dir if dry else Path(tempfile.mkdtemp(prefix="vj-b6-"))
    doc = {"schema": SCHEMA, "model": Path(model).name, "sizes": sizes, "max_drop": max_drop,
           "baseline_dir": baseline_dir or "", "cards": cards or os.environ.get("VJ_GPU_DEVICES", ""),
           "runner": runner or "", "rows": [], "ok": True,
           "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for n, kind in plan_rows(sizes):
        devices = devices_for(cards, os.environ.get("VJ_GPU_DEVICES"), n)
        card = work / ("tp%d.json" % n)
        if not dry and card.exists():
            card.unlink()  # a stale scorecard must never vouch for this run
        log = out_dir / ("tp%d.log" % n)
        blocking = lock_refusal(devices, os.environ.get("RIG_N_CARDS", ""))
        if blocking and not runner:
            # The queue would refuse before starting: report it as this row's problem, not as a missing refusal.
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / ("tp%d.log" % n)).write_text("gate_gpu_matrix: %s\n" % blocking)
            doc["rows"].append({"tp": n, "kind": kind, "devices": devices, "gates": [],
                                "ok": False, "problems": [blocking], "message": []})
            print("TP=%d: %s" % (n, blocking))
            doc["ok"] = False
            continue
        if kind == "refuse":
            print("TP=1: preflight refusal on %s" % ",".join(devices))
            rc, out = run_cmd(bench_cmd(vegajet, model, n, card, bench_args, runner, devices), env, dry)
            if dry:
                continue
            log.write_text(out)
            verdict = classify_refusal(rc, out, load_json(card))
            row = {"tp": n, "kind": "refuse", "devices": devices, "exit": rc, "gates": [],
                   "ok": verdict["ok"], "problems": verdict["problems"], "message": verdict["message"]}
            if rc == 0:
                row["warning"] = "TP=1 was accepted: this model fits one card, so there is no refusal to record"
            doc["rows"].append(row)
            print("  %s" % (" / ".join(row["message"])[:200] or "(no message)"))
            doc["ok"] = doc["ok"] and row["ok"]
            continue
        print("TP=%d: bench on %s, then spill/UE/DE/parity/throughput gates" % (n, ",".join(devices)))
        rc, out = run_cmd(bench_cmd(vegajet, model, n, card, bench_args, runner, devices), env, dry)
        if dry:
            continue
        log.write_text(out)
        row = {"tp": n, "kind": "bench", "devices": devices, "exit": rc, "ok": False, "problems": [], "gates": []}
        if rc != 0:
            row["problems"].append("bench exit %d (see %s)" % (rc, log.name))
        else:
            grc, gout = run_cmd(gate_cmd(work, n, max_drop, baseline_dir), env, dry)
            (out_dir / ("tp%d-gates.log" % n)).write_text(gout)
            report = load_json(work / ("ci-tp%d.json" % n)) or {}
            row["gates"] = [{"name": s.get("name"), "ok": s.get("ok"), "detail": s.get("detail", "")}
                            for s in report.get("stages", [])]
            row["ok"] = grc == 0 and bool(row["gates"])
            if grc != 0:
                row["problems"].append("gate exit %d (see tp%d-gates.log)" % (grc, n))
        doc["rows"].append(row)
        doc["ok"] = doc["ok"] and row["ok"]
    if not dry:
        report_path = out_dir / "B6-gate.json"
        report_path.write_text(json.dumps(doc, indent=2) + "\n")
        if work != out_dir:
            for path in sorted(work.iterdir()):
                if path.is_file():
                    shutil.copyfile(path, out_dir / path.name)
            shutil.rmtree(work, ignore_errors=True)
        print("report: %s" % report_path)
    return doc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vegajet", default=str(ROOT / "build" / "gpu-gfx906" / "vegajet"))
    parser.add_argument("--model", help="reference model file (required unless --self-test)")
    parser.add_argument("--tp", default="1,2,3", help="TP sizes; 1 is the refusal arm (default 1,2,3)")
    parser.add_argument("--refuse-tp1", action="store_true", default=True,
                        help="TP=1 asserts a refusal (Gate B default); an accepted TP=1 is a WARN")
    parser.add_argument("--allow-tp1-fit", dest="refuse_tp1", action="store_false",
                        help="bench TP=1 as a normal row (only for a model that fits one card)")
    parser.add_argument("--baseline-dir", help="tpN.json scorecards for the throughput / KLD / TMem gate")
    parser.add_argument("--max-drop", type=float, default=2.0, help="allowed throughput drop vs baseline, %% (2)")
    parser.add_argument("--cards", help="VJ_GPU_DEVICES for the matrix (default: the environment)")
    parser.add_argument("--runner", help="command prefix for the bench (default: rig_queue.sh --cards <TP cards>)")
    parser.add_argument("--out-dir", default="rig-results/gate-b6", help="logs and B6-gate.json")
    parser.add_argument("--bench-arg", action="append", default=[], help="extra vegajet bench argument (repeatable)")
    parser.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.model:
        parser.error("--model is required")
    try:
        sizes = [int(part) for part in args.tp.split(",") if part.strip()]
    except ValueError:
        sizes = []
    problems = validate(sizes, args.baseline_dir, args.model, args.refuse_tp1)
    if problems:
        for problem in problems:
            print("gate_gpu_matrix: %s" % problem, file=sys.stderr)
        return 2
    doc = run_gate(args.vegajet, args.model, sizes, args.out_dir, args.cards, args.runner, args.baseline_dir,
                   args.max_drop, args.bench_arg, args.dry_run)
    if args.dry_run:
        return 0
    for row in doc["rows"]:
        gates = ", ".join("%s=%s" % (g["name"], "ok" if g["ok"] else "FAIL") for g in row["gates"])
        print("%-4s %-6s %-4s %s %s" % ("TP=%d" % row["tp"], row["kind"], "PASS" if row["ok"] else "FAIL",
                                        "; ".join(row["problems"]), gates[:160]))
    print("B6: %s" % ("PASS" if doc["ok"] else "FAIL"))
    return 0 if doc["ok"] else 1


def self_test():
    refused = ("[vegajet] ornith-122B.GGUF needs 42.8 GiB per GPU (planned weights + KV + state 42.8 GiB) on "
               "1 GPUs; GPU 0 has 31.9 GiB. Use GPUs with more VRAM, or a smaller / more quantized model.")
    fits = "== bench plan: plugin=ornith arch=qwen35moe TP=1 ctx=8192 reuse=1.0 -> fits"
    card_refused = {"meta": {"tp": 1, "plan_status": "ornith-122B.GGUF needs 42.8 GiB per GPU", "executed": False}}
    card_fits = {"meta": {"tp": 1, "plan_status": "fits", "executed": True}}

    verdict = classify_refusal(1, refused, card_refused)
    assert verdict["ok"] and not verdict["problems"], verdict              # the documented refusal
    assert not classify_refusal(0, fits + "\n" + refused, card_fits)["ok"]  # exit 0 is never a refusal
    assert not classify_refusal(0, fits, card_refused)["ok"]

    crash = classify_refusal(-11, "Segmentation fault\n", card_refused)     # a crash does not name a shortfall
    assert not crash["ok"] and "without a message" in crash["problems"][0]

    assert not classify_refusal(1, refused, None)["ok"]                     # no scorecard to check
    assert not classify_refusal(1, refused, {"meta": {"plan_status": "fits"}})["ok"]
    assert not classify_refusal(1, refused, {"meta": {"plan_status": "x", "executed": True}})["ok"]
    wrong_tp = classify_refusal(1, refused, {"meta": {"tp": 2, "plan_status": "x", "executed": False}})
    assert not wrong_tp["ok"] and "tp=2" in wrong_tp["problems"][0]

    usage = classify_refusal(2, "[vegajet] invalid --gpu 4: VJ_GPU_DEVICES=4 is out of range", None)
    assert not usage["ok"]   # a usage error names VJ_GPU_DEVICES but writes no scorecard: not a fit refusal

    assert plan_rows([1, 2, 3]) == [(1, "refuse"), (2, "bench"), (3, "bench")]
    assert plan_rows([2, 1, 3]) == [(2, "bench"), (1, "refuse"), (3, "bench")]

    assert devices_for(None, None, 1) == ["0"] and devices_for(None, None, 2) == ["0", "1"]
    assert devices_for("0,2,3", "", 1) == ["0"] and devices_for("0,2,3", "", 2) == ["0", "2"]
    assert devices_for(None, "1,0,2", 3) == ["1", "0", "2"]
    assert lock_refusal(["0", "2"], "3") is None and lock_refusal(["0", "3"], "3")
    assert lock_refusal(["0", "2"], "") is None and lock_refusal(["0", "x"], "3") is None

    assert validate([1], None, None, True)                                   # TP=1 alone: no matrix arm
    assert validate([1], None, None, False)
    assert validate([1, 2], None, None, True) == []
    assert validate([1, 2], None, None, False) == []
    assert validate([2, 3], None, None, True) == []
    assert validate([], None, None, True) and validate([0], None, None, True) and validate([9], None, None, True)
    assert validate([2, 2], None, None, True)
    assert validate([1, 2, 3], None, str(Path(__file__)), True) == []
    assert validate([1, 2], None, "/nonexistent/model.file", True)

    with tempfile.TemporaryDirectory() as tmp:
        assert validate([1, 2, 3], tmp, None, True)                          # no tp2.json / tp3.json
        (Path(tmp) / "tp2.json").write_text("{}\n")
        assert validate([1, 2, 3], tmp, None, True)                          # tp3.json still missing
        (Path(tmp) / "tp3.json").write_text("{}\n")
        assert validate([2, 3], tmp, None, True) == []
        assert validate([1, 2, 3], tmp, None, True)  # a TP=1 score cannot be scored against a baseline
    print("gate_gpu_matrix self-test: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
