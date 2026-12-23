#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Requests for --lanes, and the check of its output against the same requests one chat at a time.

  lane_requests.py make OUT.jsonl [vocab]           24 random prompts: 1 to 2040 tokens, around the sparse thresholds 64 and 2048
  lane_requests.py from IN.jsonl OUT.jsonl MAX_NEW  the prompts of another request file, each once, without its settings
  lane_requests.py eos RAW.log                      prints a token id that ends some of these requests early (for --eos)
  lane_requests.py check RAW.log LANES.log [ID,..]  RAW.log: the engine without --lanes, same prompts, same --dsa-topk;
                                                    ID,..: the --eos ids of the lanes run"""
import json, random, sys

def results(path):
    out, summary = {}, None
    for line in open(path, errors="replace"):
        if line.startswith("VJ_M5N_RESULT "):
            d = json.loads(line.split(" ", 1)[1])
            if d["id"] in out: sys.exit("%s: %s twice" % (path, d["id"]))
            out[d["id"]] = d
        elif line.startswith("VJ_M5N_LANES "): summary = json.loads(line.split(" ", 1)[1])
    return out, summary

if sys.argv[1] == "make":
    rng = random.Random(5)
    vocab = int(sys.argv[3]) if len(sys.argv) > 3 else 100000
    lengths = [2040, 1, 60, 33, 63, 2, 500, 5, 64, 31, 2047, 3, 100, 32, 37, 62, 4, 300, 65, 2020, 48, 7, 129, 40]
    news = [96, 40, 64, 17, 80, 1, 50, 96, 2, 70, 33, 90, 25, 64, 3, 96, 75, 40, 64, 96, 12, 88, 50, 64]
    with open(sys.argv[2], "w") as f:
        for i, (n, m) in enumerate(zip(lengths, news)):
            f.write(json.dumps({"id": "q%02d-p%d" % (i, n), "ids": [rng.randrange(1000, vocab) for _ in range(n)], "max_new": m, "chunk": "32"}) + "\n")
elif sys.argv[1] == "from":
    seen = set()
    with open(sys.argv[3], "w") as f:
        for line in open(sys.argv[2]):
            if not line.strip(): continue
            q = json.loads(line)
            if tuple(q["ids"]) in seen: continue
            seen.add(tuple(q["ids"]))
            f.write(json.dumps({"id": q["id"].split("/")[0], "ids": q["ids"], "max_new": int(sys.argv[4]), "chunk": "32"}) + "\n")
elif sys.argv[1] == "eos":
    raw, _ = results(sys.argv[2])
    ends = {}
    for d in raw.values():
        for t in set(d["ids"][1:-1]): ends[t] = ends.get(t, 0) + 1
    if not ends: sys.exit("no token to end with")
    some = {t: n for t, n in ends.items() if n < len(raw)}  # not all of them
    print(max(some or ends, key=lambda t: (ends[t], -t)))
else:
    raw, _ = results(sys.argv[2])
    got, s = results(sys.argv[3])
    eos = {int(x) for x in sys.argv[4].split(",")} if len(sys.argv) > 4 else set()
    bad = 0
    def fail(text):
        global bad
        bad += 1
        print("FAIL " + text)
    if not s: sys.exit("FAIL no summary line: the run did not end")
    if not got: sys.exit("FAIL no results")
    if set(raw) != set(got): fail("requests differ: %s" % sorted(set(raw) ^ set(got)))
    if s["requests"] != len(got) or s["tokens"] != sum(len(d["ids"]) - 1 for d in got.values()): fail("the summary counts other requests or tokens than the results")
    lanes, lane_steps, fed, early = s["lanes"], [0] * 8, 0, 0
    for name in sorted(set(raw) & set(got)):
        want, d = raw[name]["ids"], got[name]
        at = next((i for i, t in enumerate(want) if t in eos), None)
        if at is not None: want = want[:at + 1]
        have = d["ids"]
        diff = next((i for i, (x, y) in enumerate(zip(want, have)) if x != y), None if len(want) == len(have) else min(len(want), len(have)))
        if diff is not None: fail("%s: differs from the chat alone at token %d" % (name, diff))
        if (d["ended"] == "eos") != (at is not None): fail("%s: ended by %s" % (name, d["ended"]))
        early += d["ended"] == "eos"
        if d["lanes"] != lanes or d["lane"] >= lanes: fail("%s: lane %s of %s" % (name, d["lane"], d["lanes"]))
        steps = sum(d["steps_by_rows"])
        if steps + d["accepted"] != len(have) - 1: fail("%s: %d steps and %d accepted drafts for %d tokens" % (name, steps, d["accepted"], len(have)))
        lane_steps = [a + b for a, b in zip(lane_steps, d["steps_by_rows"])]
        fed += steps + d["drafted"]
        print("%-12s lane %d %5d prompt tokens %4d ids, steps by rows %s %s" % (name, d["lane"], d["prompt_tokens"], len(have), d["steps_by_rows"],
              "same as alone" if diff is None else "DIFFERS"))
    # The engine counts steps by rows where it submits their packets; every row is the next token or a draft of one request.
    on_card = sum(n * steps for n, steps in enumerate(s["steps_by_rows"], 1))
    if on_card != fed: fail("the steps had %d rows, the requests fed %d" % (on_card, fed))
    for n, steps in enumerate(s["steps_by_rows"], 1):
        low = 1 if s.get("drafted") else n  # without drafts a step of n rows serves n requests
        if not low * steps <= lane_steps[n - 1] <= min(n, lanes) * steps: fail("%d steps of %d rows, but the requests count %d" % (steps, n, lane_steps[n - 1]))
    if not sum(s["steps_by_rows"][lanes - 1:]): fail("no step with %d rows or more" % lanes)
    if s.get("spec") == "mtp":
        if not s["drafts"]: fail("no draft was made")
        if s["drafted"] == 0 and not s.get("draft_check"): fail("no draft was verified")
        if s.get("draft_check") and not s["draft_checked"]: fail("--draft-check compared nothing")
        if s.get("draft_test") and not 0 < s["accepted"] < s["drafted"]: fail("--draft-test: needs accepted and rejected drafts")
        if s["draft_differ"]: fail("%d of %d drafts differ from the same draft made alone" % (s["draft_differ"], s["draft_checked"]))
        print("drafts: %d in %d launches, %.3f ms each launch; %d verified, %d accepted; one more row costs %.3f ms; %d compared with a draft alone" %
              (s["drafts"], s["draft_runs"], s["draft_ms"] / max(1, s["draft_runs"]), s["drafted"], s["accepted"], s["row_ms"], s["draft_checked"]))
    for key in ("drafted", "accepted"):
        if s.get(key, 0) != sum(d[key] for d in got.values()): fail("%s: the summary says %d, the requests say otherwise" % (key, s[key]))
    if not s["moved_steps"]: fail("no step with lanes at different positions")
    longest = max(d["prompt_tokens"] + len(d["ids"]) for d in got.values())
    if not s["sparse_mixed_steps"] and longest <= 2048: print("note: all requests stay below the default sparse threshold, so no step mixed sparse and dense lanes")
    elif not s["sparse_mixed_steps"]: fail("no step with one lane beyond the sparse threshold and another before it")
    if not s["steps_ahead"] and s.get("spec") != "mtp": print("note: no step was recorded ahead (--no-ahead or --profile)")
    if eos and not early: fail("no request ended with an EOS")
    print("%d lanes: %.1f tok/s in total, %.1f per lane; median ms by rows %s; %d steps beside a sparse lane, %d recorded ahead, %d dropped; heat pauses %.1f s, peak %.0f C" %
          (lanes, s["tok_s"], s["tok_s_per_lane"], s["median_ms_by_rows"], s["sparse_mixed_steps"], s["steps_ahead"], s["steps_dropped"], s.get("heat_pause_ms", 0) / 1000, s.get("peak_junction_c", 0)))
    print("%d requests, %d failures" % (len(got), bad))
    sys.exit(bad != 0 or not got)
