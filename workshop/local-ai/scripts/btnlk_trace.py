"""Bottleneck-table test 4: dispatches per decode token from a rocprofv3 kernel trace.

Reads the kernel-trace CSV, bins dispatches per second to show the phases (load, prefill, decode),
then reports, for the steady decode window, the dispatches per token, the top kernels by count and
their mean duration.

Usage: btnlk_trace.py <trace_kernel_trace.csv> [tokens_generated] [window_s]
"""
import collections
import csv
import statistics
import sys


def main(path, tokens=256, window_s=16.0):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("Kind") != "KERNEL_DISPATCH":
                continue
            try:
                rows.append((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Kernel_Name"]))
            except (KeyError, ValueError):
                continue
    if not rows:
        print("no dispatch rows")
        return
    t0 = min(r[0] for r in rows)
    t1 = max(r[1] for r in rows)
    span_s = (t1 - t0) / 1e9
    print(f"# {len(rows)} dispatches over {span_s:.1f} s")

    bins = collections.Counter()
    for s, _, _ in rows:
        bins[int((s - t0) / 1e9)] += 1
    print("\n## dispatches per second")
    for s in sorted(bins):
        print(f"| {s} s | {bins[s]} |")

    cut = t1 - int(window_s * 1e9)
    sel = [r for r in rows if r[0] >= cut]
    per_token = len(sel) / tokens
    dur = [ (e - s) / 1e3 for s, e, _ in sel ]              # ns -> us
    print(f"\n## steady decode window (last {window_s:.0f} s, {len(sel)} dispatches, {tokens} tokens assumed)")
    print(f"| metric | value |\n|---|---:|\n| dispatches per token | {per_token:.1f} |")
    print(f"| dispatch rate | {len(sel) / window_s:,.0f} /s |")
    print(f"| mean kernel duration | {statistics.mean(dur):.2f} us |")
    print(f"| median kernel duration | {statistics.median(dur):.2f} us |")
    print(f"| p95 kernel duration | {sorted(dur)[int(0.95 * (len(dur) - 1))]:.2f} us |")
    print(f"| total kernel time / window | {sum(dur) / 1e6:.2f} s of {window_s:.0f} s = {sum(dur) / (window_s * 1e6) * 100:.1f} % |")
    print(f"| wall time per token in this window | {window_s * 1e3 / tokens:.1f} ms |")
    print(f"| kernel time per token | {sum(dur) / tokens:.1f} us |")
    by = collections.Counter(r[2] for r in sel)
    print("\n## top kernels by count in the decode window")
    print("| kernel | dispatches | dispatches/token | mean us |\n|---|---:|---:|---:|")
    durs = collections.defaultdict(list)
    for s, e, n in sel:
        durs[n].append((e - s) / 1e3)
    for name, c in by.most_common(15):
        print(f"| {name[:70]} | {c} | {c / tokens:.2f} | {statistics.mean(durs[name]):.2f} |")
    print(f"\n# distinct kernels in window: {len(by)}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], int(a[1]) if len(a) > 1 else 256, float(a[2]) if len(a) > 2 else 16.0)
