#!/usr/bin/env python3
"""Summarize a rocprof kernel CSV within an explicitly identified decode window.

Times are absolute trace nanoseconds. Caller must identify request boundaries and
actual emitted tokens independently; no last-N-seconds or token-count guesses.
Kernel duration sums include concurrency and are not critical-path latency.
"""
import argparse
import collections
import csv
import gzip
import json


def union_ns(intervals):
    end = None
    total = 0
    for lo, hi in sorted(intervals):
        total += max(0, hi - max(lo, end if end is not None else lo))
        end = max(hi, end if end is not None else hi)
    return total


def summarize(rows, start, end, emitted):
    if start < 0 or end <= start or emitted <= 0:
        raise ValueError("require ordered nonnegative timestamps and positive emitted tokens")
    intervals = []
    groups = collections.defaultdict(list)
    clipped = 0
    for row in rows:
        if row.get("Kind") != "KERNEL_DISPATCH":
            continue
        lo, hi = int(row["Start_Timestamp"]), int(row["End_Timestamp"])
        if hi < lo:
            raise ValueError("negative kernel duration")
        if hi <= start or lo >= end:
            continue
        clipped += lo < start or hi > end
        interval = max(lo, start), min(hi, end)
        intervals.append(interval)
        groups[row["Kernel_Name"]].append(interval)
    if not intervals:
        raise ValueError("no dispatches in supplied window; no bottleneck verdict possible")
    wall = end - start
    active = union_ns(intervals)
    kernels = []
    for name, spans in groups.items():
        duration = sum(hi - lo for lo, hi in spans)
        kernels.append(dict(name=name, dispatches=len(spans),
                            summed_ms=duration / 1e6,
                            union_ms=union_ns(spans) / 1e6))
    return dict(start_ns=start, end_ns=end, emitted_tokens=emitted,
                wall_ms=wall / 1e6, wall_ms_per_emitted_token=wall / 1e6 / emitted,
                dispatches=len(intervals), boundary_clipped_dispatches=clipped,
                kernel_union_ms=active / 1e6,
                no_traced_kernel_ms=(wall - active) / 1e6,
                summed_kernel_ms=sum(hi - lo for lo, hi in intervals) / 1e6,
                kernels=sorted(kernels, key=lambda k: k['summed_ms'], reverse=True),
                caveat="Union is traced kernel coverage, including waits. Gaps may include copies, CPU work or missing trace data. Sums overlap; neither is removable latency or proof of a bottleneck.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace")
    p.add_argument("--start-ns", type=int, required=True)
    p.add_argument("--end-ns", type=int, required=True)
    p.add_argument("--emitted-tokens", type=int, required=True)
    p.add_argument("--window-evidence", required=True, help="request log/marker identifying these boundaries and token count")
    a = p.parse_args()
    try:
        opener = gzip.open if a.trace.endswith('.gz') else open
        with opener(a.trace, 'rt', newline='') as f:
            result = summarize(csv.DictReader(f), a.start_ns, a.end_ns, a.emitted_tokens)
        result.update(trace=a.trace, window_evidence=a.window_evidence)
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, KeyError) as exc:
        p.exit(2, f"REFUSED: {exc}\n")


if __name__ == '__main__':
    main()
