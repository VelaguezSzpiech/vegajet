#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Score ten independent 256-token Nano replies from an engine or Pi log.

Select a single cohort by its one-based first result. For Pi, use --metrics.
The first prediction is part of prefill. Visible tokens use the full decode
interval, including any thinking. This checks throughput, not model quality.
"""
import argparse
import json
import math
from statistics import median


def cohort(lines, first, metrics):
    """Keep the original request order and never splice marked batches."""
    tag = "NANO_METRICS " if metrics else "VJ_M5N_RESULT "
    boundaries = ("BEGIN ", "END ", "ARMGO ", "ROUND ", "RECALL", "Q8RECALL",
                  "TEACH ", "CLOCKS ", "FINISH ")
    rows = []
    seen = 0
    for line in lines:
        if line.startswith(tag):
            seen += 1
            if seen >= first:
                rows.append(json.loads(line[len(tag):]))
                if len(rows) == 10:
                    return rows
        elif rows and line.startswith(boundaries):
            raise ValueError("selection crosses a cohort boundary")
    raise ValueError("incomplete cohort")


def visible(ids, tok):
    from nano import answer_parts
    return len(answer_parts(tok, ids)[1])


def score(rows, min_prompt=250000, tok=None):
    if len(rows) != 10 or len({r["id"] for r in rows}) != 10:
        raise ValueError("expected ten different requests")
    engine = tok is not None
    # Older Pi logs lack lane IDs and pipe timing. Never infer concurrency
    # from those logs or silently combine the old and new formats.
    lanes = engine or any("lane" in r or "lanes" in r for r in rows)
    if lanes and {r.get("lane") for r in rows} != set(range(10)):
        raise ValueError("expected ten independent lanes")
    overlap = None
    if any("sent_ns" in r or "done_ns" in r for r in rows):
        if not lanes or not all(isinstance(r.get(k), int) and r[k] > 0
                                for r in rows for k in ("sent_ns", "done_ns")):
            raise ValueError("missing request timing or lane")
        overlap = min(r["done_ns"] for r in rows) - max(r["sent_ns"] for r in rows)
        if overlap <= 0:
            raise ValueError("requests did not overlap")
    rates, prose, prefill, cached = [], [], [], []
    for r in rows:
        n = len(r["ids"]) if engine else r["generated"]
        prompt = r["prompt_tokens" if engine else "prompt"]
        if n != 256 or prompt < min_prompt or prompt + n > 250880:
            raise ValueError(f"unscorable length for request {r['id']}")
        if lanes and (r.get("chunk") != 32 or r.get("lanes") != 10):
            raise ValueError("wrong chunk or lane count")
        t = r["decode_ms"]
        read = r["prefill_ms"]
        hit = r["cached_tokens" if engine else "cached"]
        v = visible(r["ids"], tok) if engine else r["visible"]
        if not (math.isfinite(t) and t > 0 and math.isfinite(read) and read >= 0
                and 0 <= hit <= prompt and 0 <= v <= n):
            raise ValueError("invalid counters")
        rates.append((n - 1) * 1000 / t)
        prose.append(v * 1000 / t)
        prefill.append(read)
        cached.append(hit)
    result = dict(median=median(rates), slowest=min(rates), visible=median(prose),
                  visible_min=min(prose), cached_min=min(cached), read_ms=median(prefill))
    if overlap is not None:
        result["request_overlap_ms"] = overlap / 1e6
    if any("k_hist" in r for r in rows):
        rounds = 0
        for r in rows:
            hist = r.get("k_hist")
            if (not isinstance(hist, list) or len(hist) != 4 or
                    any(type(x) is not int or x < 0 for x in hist) or hist[3] or
                    not 1 <= sum(hist) <= 255 or
                    sum(hist) + r.get("accepted", -1) != 255):
                raise ValueError("inconsistent K<=2 round counts")
            if "steps_by_rows" in r:
                counts = r["steps_by_rows"]
                if (not isinstance(counts, list) or len(counts) != 30 or
                        any(type(x) is not int or x < 0 for x in counts) or
                        sum(counts) != sum(hist)):
                    raise ValueError("physical step count differs from the round count")
            rounds += sum(hist)
        result["tokens_per_round"] = 2550 / rounds
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=argparse.FileType("r"))
    parser.add_argument("--metrics", action="store_true")
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--min-prompt", type=int, default=250000)
    args = parser.parse_args()
    if args.first < 1 or args.min_prompt < 1:
        parser.error("first and min-prompt must be positive")
    tok = None
    if not args.metrics:
        from nano import TOKENIZER, Tekken
        tok = Tekken(TOKENIZER)
    group = cohort(args.log, args.first, args.metrics)
    print(json.dumps(score(group, args.min_prompt, tok), allow_nan=False))


if __name__ == "__main__":
    main()
