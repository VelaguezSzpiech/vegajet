---
name: gemv-projection-bandwidth-audit
description: "Derive per-projection identity and effective GB/s from a rocprof trace's launch geometry, to decide whether a quantized GEMV path is bandwidth-bound or latency-bound before optimizing it"
---

# Per-projection bandwidth audit of a quantized GEMV path

Use when a decode profile shows hundreds of small GEMV launches and you need to know whether to attack
memory traffic (repacking, lower-bit weights) or latency/occupancy (row blocking, more waves) — instead of
guessing from kernel duration alone.

## Why duration alone misleads

A 1106 us launch and a 7 us launch can both be "slow". Only bytes/time separates them. Compute effective
GB/s per projection and the decision makes itself:
- at/above the memory roofline -> only FEWER BYTES help; repacking and geometry changes cannot.
- far below the roofline -> latency/occupancy; row blocking and more concurrent work help.

## Recovering the projection identity from the trace

A rocprofv3 `*kernel_trace.csv` has no n_in and no duration column. It does have `Start_Timestamp`,
`End_Timestamp`, `Grid_Size_X` and `Workgroup_Size_X`.

1. `Grid_Size_X` is WORK-ITEMS, not blocks: `blocks = Grid_Size_X / Workgroup_Size_X`.
2. If the kernel assigns R output rows per wavefront and 4 wavefronts per 256-thread block, then
   `n_out = blocks * 4 * R`. For llama.cpp/strata-style `native_mmvq_wave_kernel` with the historical
   `R = 1`, that is `n_out = (Grid_Size_X / 256) * 4`.
3. Group launches by recovered `n_out`; the distinct values identify the model's matrices (e.g. an
   `n_out` equal to the vocabulary is the LM head; `n_out` equal to the expert FFN width is the shared
   expert's gate/up).
4. `n_in` is NOT in the trace. Infer it from model geometry and SAY SO — where two matrices share an
   `n_out`, report both candidate `n_in` values rather than picking one silently.

## Computing effective bandwidth

```python
B = 1.0625   # Q8_0 bytes per weight (34 bytes / 32 weights); use the real block ratio for other types
mb   = n_in * n_out * B / 1e6
mean_us = total_us / launches
gbs  = mb / 1e3 / (mean_us / 1e6)
```

Classify: `> ~600 GB/s` bandwidth-bound; `< ~500 GB/s` latency-bound; between = mixed. Compare against the
card's real peak (MI50 HBM2 ~1024 GB/s, realistic sustained 700-800) and treat anything above peak as a
sign your inferred `n_in` is too large.

## Slice the decode window first

Per-kernel totals from a run containing a long prefill describe the prefill. Take the last `N generated in
X ms` milliseconds of the trace by timestamp before aggregating, or the numbers are meaningless.

## Reporting rule

Never present a theoretical byte saving as achieved decode throughput. State the measured ms/token, the
measured GB/s, and the arithmetic ceiling (what removing this cost entirely would yield) separately.
