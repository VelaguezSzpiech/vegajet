---
name: rocprof-decode-only-attribution
description: "Attribute GPU time to decode-only kernels when one rocprof trace also contains a long prefill, using per-launch timestamps instead of aggregated per-kernel totals"
---

# Decode-only kernel attribution from a rocprofv3 trace

Use when profiling an inference engine whose run contains both a long prefill and a short decode: `--stats` per-kernel totals are dominated by prefill (a 22K-token prompt can be 98% of GPU time), so they cannot tell you what decode costs. Verified on Ornith q36 / 2x MI50, 2026-11-15.

## Procedure

1. Run the profile with per-launch tracing:
   ```
   rocprofv3 --kernel-trace --stats -d "$OUT/prof" -o prof -- <engine> ... > "$OUT/prof.log" 2>&1
   ```
2. Read the decode wall time from the engine's own log line, e.g. `64 generated in 1947.2 ms (32.9 tok/s)` -> `DECODE_MS=1947.2`, tokens=64.
3. Parse `prof/prof_kernel_trace.csv`. There is **no duration column**; compute it:
   ```python
   d = float(r['End_Timestamp']) - float(r['Start_Timestamp'])   # ns
   ```
4. Isolate the decode window by timestamp, not by kernel name:
   ```python
   end = max(float(r['End_Timestamp']) for r in rows)
   cut = end - DECODE_MS * 1e6          # ns
   decode = [r for r in rows if float(r['Start_Timestamp']) >= cut]
   ```
5. Aggregate by `Kernel_Name`, divide by the token count, and report ms/token plus share.

## Pitfalls

- **Grid_Size_X is work-items, not blocks.** Divide by `Workgroup_Size_X` to get the real block count (e.g. 32768 work-items / 256 threads = 128 blocks).
- A kernel that runs only in the small-row (decode) path is a free cross-check: its launch count should equal `tokens x layers`.
- Compare GPU busy (sum of decode durations) against the decode wall time. The difference is launch gaps + inter-stage sync; if it is small (a few percent) do not chase host overhead. Measured example: 29.71 ms busy vs 30.43 ms wall = 0.715 ms/token (2.4%).
- Duration distributions can be bimodal: report p50/p90/p99/max and the share held by the top 1%, not just the mean. A mean far above the median means two different products share one kernel, not jitter.
- Do not compare a profile taken at one occupied context against a speed measured at another. A 22K profile vs a 23.8K measurement looked like 3.16 ms/token of "missing time" that was purely the depth difference.
- Prefer an exact file path over `glob.glob('**/...')` in the analysis script; recursive globs over large trees can trip content-scrubbing guards.
