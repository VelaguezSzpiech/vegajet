# Session C, 2026-12-27 14:45 UTC — KEEP paired reader for integration, not installed

**Cherry-pick `6eb7c7fb f0de45c8 32c04771` only** (C-01+C-04+C-06), not the full branch. Recompile both host objects, pmod rows128, regenerate pmod/SHA256SUMS + module index, enable `--prompt-way 31 --prompt-rows 128` in service and replay. See sprint-1227b/requests/C-pair.md. Rollback 26/64. Patch set in sprint-1227b/patches. No GPU from C.

D P-A1/P-B1/P-A2 single matched 7702-token fresh service screen. `python3 -B spc/work/pair_result.py` from project root, original logs in spd/work/cards. Uninstrumented. Identical 1546 generated IDs and three best hashes per D, 6/6 recall. P-B1 peak 26020 MiB vs baseline 26014, memory/junction <=65/76 C. No claim for deep, stock or merged builds.

|arm|batches|file/read/back/other ms|request ms|read-only tok/s|fresh wall tok/s|
|---|---:|---|---:|---:|---:|
|A1|121|196.5/18885.1/320/116.4|19518|407.84|394.61|
|B1|61|196.8/16763.0/339.3/114.9|17414|459.46|442.29|
|A2|121|194.8/19032.2/440/107.0|19774|404.68|389.50|

2.232 s less than mean A prompt time, throughput +12.82%. Reader saved 2195.65 ms (36.59 ms per full pair over 60 + tail vs conservative gate 10 ms). Compatible with 35.1 ms historical 64/128 whole-step difference; no per-kernel attribution from wall. 64 and 128 CPU plans, exact routing class checks, independent 64 sparse searches, paired list exchange and bounded aliases: C-04.md. M256 deferred over headroom (same compact plan projected 324.81 vs 185.04 MiB/card). No safety change to 64; paired segments shorter with twice the per-batch break debt and extra hard checks.

Baseline 980144 read 4415.2025s (222.0 tok/s); ordinary last 11072: 215.83 tok/s; rested 64 sample with breathe skipped on MRI only: 361.02 tok/s. Historical 119.26 ms residual includes unlogged breaks, device and host deltas, cannot split retroactively. See ACCOUNTING.md and intervals.py for C-01. Never enable interval diagnostics for timing pairs.

C-02+03 coalesced IDs and scale prefetch: exact D C-scales-01, no paired screen. C-07 pick pipelining: offline oracle and simulator only. C-09 tests. Do not mix the unpaired changes into certification. No production, installed asset or guard modifications.
