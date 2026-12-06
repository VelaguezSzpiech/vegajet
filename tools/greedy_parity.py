#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Greedy token parity of a universal-engine run against a llama.cpp golden, with the owner's rule (2026-12-06).

  tools/greedy_parity.py --golden G.json --engine-log run.log [--margin-log M.log] [--rule strict|margin]
                         [--max-gap 0.50] [--json]

Inputs
  --golden      golden_gen JSON: prompt_ids, generated_ids (llama.cpp greedy, temp 0 / top-k 1).
  --engine-log  stderr of `vegajet run --universal` with VJ_TOPK_DUMP=1: one "[vegajet] TOPK id:logit ..." line per
                fed position. The line for prompt position n_prompt-1+k carries the engine's greedy pick for
                generated step k (its top-1), so the engine's generated ids are read from the same lines that log
                its top-5.
  --margin-log  golden_margin stderr: "MARGIN step k: id:logit ..." = llama.cpp's own top-5 at generated step k.

Rules
  strict  every generated token equals the golden (N/N, first_diff = -1). Qwen4-35B-A3B, Flint, Qwen3.8-Flash-Next
          and every fibonacci prompt are gated strict.
  margin  (Hy4-flash only) tokens equal up to the first divergence; that divergence is accepted only when it is a
          near-tie in llama.cpp's own logits: the engine's pick is llama.cpp's runner-up and llama.cpp's top-1 minus
          runner-up gap is <= --max-gap (default 0.50 logit). Tokens after an accepted divergence are not compared
          (the two continuations condition on different text). Both top-5 lists are reported.

Exit codes: 0 pass, 1 parity failed, 2 unusable input.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

SCHEMA = "vegajet.greedy_parity.v1"
RE_TOPK = re.compile(r"\[vegajet\] TOPK((?: -?\d+:-?[\d.eE+-]+)+)")
RE_MARGIN = re.compile(r"MARGIN step (\d+):((?: -?\d+:-?[\d.eE+-]+)+)")


def parse_pairs(s):
    return [(int(a), float(b)) for a, b in (t.split(":") for t in s.split())]


def read_engine(path):
    return [parse_pairs(m.group(1)) for m in RE_TOPK.finditer(Path(path).read_text(errors="replace"))]


def read_margin(path):
    out = {}
    for m in RE_MARGIN.finditer(Path(path).read_text(errors="replace")):
        out.setdefault(int(m.group(1)), parse_pairs(m.group(2)))
    return out


def compare(golden, engine_topk, margin, rule, max_gap):
    want = list(golden["generated_ids"])
    n_prompt = len(golden["prompt_ids"])
    steps = engine_topk[n_prompt - 1:n_prompt - 1 + len(want)]
    if len(steps) < len(want):
        raise ValueError("engine log has %d TOPK lines for %d prompt + %d generated tokens"
                         % (len(engine_topk), n_prompt, len(want)))
    got = [s[0][0] for s in steps]
    first = next((k for k, (a, b) in enumerate(zip(want, got)) if a != b), -1)
    res = {"schema": SCHEMA, "rule": rule, "total": len(want), "first_diff": first,
           "matched": len(want) if first < 0 else first, "want": want, "got": got}
    if first < 0:
        res.update(ok=True, verdict="exact %d/%d" % (len(want), len(want)))
        return res
    res["engine_top5"] = steps[first][:5]
    ref = margin.get(first)
    res["reference_top5"] = ref[:5] if ref else None
    if rule == "strict":
        res.update(ok=False, verdict="diverged at step %d (strict rule needs %d/%d)" % (first, len(want), len(want)))
        return res
    if not ref or len(ref) < 2:
        res.update(ok=False, verdict="diverged at step %d and the margin log has no top-2 for it" % first)
        return res
    if ref[0][0] != want[first]:
        res.update(ok=False, verdict="margin log step %d top-1 %d is not the golden token %d (different run)"
                   % (first, ref[0][0], want[first]))
        return res
    gap = ref[0][1] - ref[1][1]
    res["reference_gap"] = round(gap, 6)
    runner_up = ref[1][0] == got[first]
    ok = runner_up and gap <= max_gap
    res.update(ok=ok, verdict="%s at step %d: engine pick %d is %sllama.cpp's runner-up, llama.cpp gap %.4f %s %.2f"
               % ("near-tie accepted" if ok else "divergence rejected", first, got[first],
                  "" if runner_up else "not ", gap, "<=" if gap <= max_gap else ">", max_gap))
    return res


def selftest():
    golden = {"prompt_ids": [1, 2, 3], "generated_ids": [10, 11, 12, 13]}
    line = lambda *p: "[vegajet] TOPK " + " ".join("%d:%.4f" % x for x in p)
    prompt = [line((2, 9.0), (5, 1.0)), line((3, 9.0), (5, 1.0))]
    exact = prompt + [line((10, 5.0), (7, 4.0)), line((11, 5.0)), line((12, 5.0)), line((13, 5.0)), line((99, 1.0))]
    tie = prompt + [line((10, 5.0)), line((11, 5.0)), line((40, 5.2), (12, 5.1)), line((41, 5.0)), line((42, 5.0))]
    margin_ok = "MARGIN step 2: 12:7.30 40:7.00 3:1.0\n"
    margin_wide = "MARGIN step 2: 12:7.90 40:7.00 3:1.0\n"
    margin_third = "MARGIN step 2: 12:7.30 3:7.20 40:7.00\n"
    fails = []

    def expect(cond, what):
        if not cond:
            fails.append(what)

    with tempfile.TemporaryDirectory() as d:
        def run(lines, mtext, rule):
            e, m = Path(d, "e.log"), Path(d, "m.log")
            e.write_text("\n".join(lines) + "\n")
            m.write_text(mtext)
            return compare(golden, read_engine(e), read_margin(m), rule, 0.50)

        r = run(exact, "", "strict")
        expect(r["ok"] and r["first_diff"] == -1 and r["matched"] == 4, "exact run passes strict 4/4")
        r = run(tie, margin_ok, "strict")
        expect(not r["ok"] and r["first_diff"] == 2, "strict rejects any divergence")
        r = run(tie, margin_ok, "margin")
        expect(r["ok"] and abs(r["reference_gap"] - 0.30) < 1e-9, "margin accepts a 0.30 runner-up tie")
        expect(r["engine_top5"][0][0] == 40 and r["reference_top5"][0][0] == 12, "both top-5 lists are reported")
        r = run(tie, margin_wide, "margin")
        expect(not r["ok"], "margin rejects a 0.90 gap")
        r = run(tie, margin_third, "margin")
        expect(not r["ok"], "margin rejects a pick that is not llama.cpp's runner-up")
        r = run(tie, "", "margin")
        expect(not r["ok"], "margin without a margin log fails")
        try:
            run(prompt, "", "strict")
            expect(False, "a short engine log is unusable input")
        except ValueError:
            pass
    for f in fails:
        print("FAIL " + f)
    print("greedy_parity selftest: %s" % ("all checks passed" if not fails else "%d FAILED" % len(fails)))
    return 1 if fails else 0


def main(argv):
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--golden")
    ap.add_argument("--engine-log")
    ap.add_argument("--margin-log")
    ap.add_argument("--rule", choices=("strict", "margin"), default="strict")
    ap.add_argument("--max-gap", type=float, default=0.50)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not a.golden or not a.engine_log:
        ap.error("--golden and --engine-log are required")
    try:
        golden = json.loads(Path(a.golden).read_text())
        margin = read_margin(a.margin_log) if a.margin_log else {}
        res = compare(golden, read_engine(a.engine_log), margin, a.rule, a.max_gap)
    except (OSError, ValueError, KeyError) as exc:
        print("greedy_parity: %s" % exc, file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps(res))
    else:
        print("%s %s: %s | matched %d/%d first_diff=%d" % ("PASS" if res["ok"] else "FAIL", res["rule"],
              res["verdict"], res["matched"], res["total"], res["first_diff"]))
        if res["first_diff"] >= 0:
            print("  engine top-5    %s" % res["engine_top5"])
            print("  llama.cpp top-5 %s" % res["reference_top5"])
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
