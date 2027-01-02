# HY4.1 Flash four-chat handoff · 29 December 2026

**Stopped by owner. No restart, promotion or further kernel work.** The previous sealed pack was verified after GPUQ released the cards. Solo remains hy41-brakefix-v3. The four-chat candidate misses the 25 ms target at 64K by 0.205 ms. There is no maximum-depth performance result. The gap is small and the sample is short. Treat this as a diagnostic, with no production certification.

## Steady four-chat decode

| Layout and occupied tokens per chat | Steps | Mean ms | Median ms | Range ms | tok/s each | tok/s total |
|---|---:|---:|---:|---:|---:|---:|
| Striped Q8, 2,177–3,497 | 14 | 58.398 | 57.764 | 50.43–68.78 | 17.12 | 68.50 |
| Replicated Q5, 3,072 | 37 | 24.810 | 24.767 | 24.21–27.85 | 40.31 | 161.22 |
| Replicated Q5, 65,536 | 37 | 25.205 | 25.177 | 24.87–25.55 | 39.68 | 158.70 |

Each step emits one token per active chat. Rates use the reciprocal of mean time at width four, excluding transitions and marked steps. They exclude loading, partial width and serial verification. Neither Q5 result reaches 210 aggregate (19.048 ms). The Q5 short result is 2.35 times the Q8 rate observed with different inputs, precision and layout. This is a comparison across loads, with no isolated causal speedup estimate.

## What users waited for

Four cold prompts arrived together. The server processed prompt reads one at a time, with early chats waiting again as later prompts loaded. Q5 first-token latencies in arrival order were 6.85, 14.07, 21.33 and 29.46 seconds at 3K. At 64K they were 4.29, 9.88, 15.53 and 21.46 minutes. The 64K group took 1,288.58 seconds from first native acceptance to last completion. Four 41-token answers over that interval yield 0.127 visible output tokens/s aggregate for this cold, short-answer workload. Zero prefix reuse, no drafts, no speculation.

## Correctness and capacity

All eight joint answers reproduced exactly seven designated codes on seven lines, 56/56 in order. The 3K serial references matched 4/4 and the 64K references matched 3/3 completed pairs. Comparisons used HTTP native request IDs, input identity, reader position and rank words, all commit positions, token IDs and all three rank words, plus response text. The 294 matched commits include seven terminal tokens omitted by HTTP. This tests deterministic equivalence to the same Q5 engine and one synthetic retrieval workload. It cannot certify broad quality or Q8 equivalence.

The owner stopped serial prompt index 3 after 28,800 of 65,536 tokens. No request reached 247,040. The replicated slab did allocate four slots of 247,552 including the 512-token generation allowance. The three committed byte counts matched the CPU plan exactly. Free arena space was 202.371, 266.063 and 286.829 MiB, leaving only 2.371 MiB beyond the 200 MiB requirement on rank 0. Admission applies to this exact build and slab policy.

## Host breakdown

Mean milliseconds on the same steady steps. The submit column excludes table time. The tail includes completion waits. Host and device intervals overlap.

| Run | Lists | Routing | Submit | Table | Fence waits | Tail | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q8 short | 0.936 | 2.030 | 2.515 | 1.465 | 48.454 | 2.957 | 58.398 |
| Q5 3K | 0.992 | <0.001 | 2.020 | 1.033 | 0 | 20.724 | 24.810 |
| Q5 64K | 0.960 | <0.001 | 2.305 | 1.073 | 0 | 20.823 | 25.205 |

Tiny bind, check and residual intervals account for the remainder. All 384 Q5 host steps logged zero publication fences. Each of the 30 Q8 steps logged 12. Wait time includes useful device work. The Q5 timer still brackets an empty routing path.

## Device breakdown

Rank 2 in milliseconds for consistency across marked epochs. Each row is one observation. Rank 0 narrowly had the longest full span on the first Q8 sample. The CSV covers every rank.

| Run and epoch | Gather | Publish | Attention | Scan | Other index | Dense | Experts | Exchange | Other | Span |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q8 9 | 29.65 | 1.05 | 6.12 | 1.76 | 2.95 | 6.51 | 4.31 | 2.06 | 0.21 | 54.61 |
| Q8 28 | 41.33 | 1.26 | 6.13 | 1.74 | 2.94 | 6.52 | 4.40 | 1.91 | 0.21 | 66.43 |
| Q5 9 | 0.49 | 0 | 6.13 | 1.80 | 2.98 | 6.55 | 3.92 | 2.10 | 0.20 | 24.17 |
| Q5 230 | 0.43 | 0 | 6.13 | 2.35 | 3.01 | 6.51 | 3.86 | 2.02 | 0.21 | 24.52 |

Striped rank 0 spent 2.56 and 1.99 ms gathering, then 29.09 and 41.14 ms in exchange and mixing. That pattern is consistent with waiting on peer reads. Equal owner counts alone cannot explain the asymmetry. Physical link utilization was never measured. Replication brought all three gathers below 0.50 ms. Attention plus indexing still took 10.91 and 11.49 ms. The independent-row branch in core/hy41_rows_step.hpp dispatches per row before the batching paths to preserve distinct positions and cache pointers. The scan increased by 0.55 ms across the two Q5 samples. There is no evidence for a safe one-switch batching fix.

## Thermal evidence

Three MI50s, 175 W cap per card, MCLK 1,140 MHz. All 7,959 card observations across both jobs show that cap and memory clock and zero UE, DE and CE. Core clock varied. Pulse peaks for HBM, junction and raw VrMem1 were 67 °C, 76 °C and 117 for Q8, then 67 °C, 77 °C and 122 for Q5. The local raw stop was 126. No guard changes.

Q8 had no paused samples. Q5 entered pause 14 times, each recorded at raw 122. The pause flag covered 794.46 seconds, about 30% of the 2,653-second job. Of this, 330.67 seconds overlapped joint 64K and 347.77 seconds overlapped the first three serial 64K calls. Durations integrate each flag to the next pulse on the monotonic clock. The last pause was still active at shutdown. These observations cannot establish throughput without cooling pauses.

## Evidence limits and future runs

This is a partial telemetry export. The server sums 25 MHz stamp deltas by operation name before logging in tools/hy41/slots/serve/native_serve.inc lines 132–153. There are four marked epochs across both jobs and 366 rank/label totals. Individual layer times, kernel order, prefill GPU timings, serial GPU stamps and reliable gaps above memory floors cannot be recovered. Native TILE and SELECT data are correctness diagnostics. Historical 1227 traces belong to a different workload and are excluded.

The owner requires full-scale MRI on future long runs. The shared AGENTS.md now requires a short coverage test before committing GPU hours. Preserve ordered per-launch timings by card, layer, operation, depth, phase and configuration, including serial and joint paths, matched uninstrumented controls, hardware telemetry and raw exports. Do not book a long run on aggregated-only evidence. Two replicated slots near 500K remain an untested alternative here. No new run is scheduled.

## Operations and provenance

Phase 1 job 3f04d2f33d9849f498bff2a5a6eefdc6 finished normally. Its original receipt had an alignment issue corrected offline as documented in PHASE1-RESULT.md. Phase 1B job 74295dbb6d5b4230936750b6975b5139 exited rc=1 after owner shutdown during paused prefill. The server hit a private drain timeout. The client also attempted to create the existing shutdown sentinel. The automatic restore saw the still-active GPUQ job and refused. After release the same activation tool verified both sealed packs and restored 0bce1171b63ce2ac4fe5dde56b0a45199650e2bd5be3ceab15af8814e263abcf. The retry receipt supersedes RESTORE FAILED in acquisition.log. GPUQ showed all cards free. Shutdown issue reported to workstation maintenance.

Codex2 source session <uuid>. Base directory /srv/dev-bulk/builds/hy41. Raw logs under cert-1229-1229/phase1target, phase1-1229/v3/capture and prod. Restore receipt in cert-1229-1229/phase1bq5b-restore.jsonl. Reproduce tables offline with python3 -B phase1b/export_stopped.py from this report's project directory. Tables in phase1-1229/v3/telemetry. Join host and device on run and epoch. Device ticks divide by 25 for microseconds. Join Q5 responses to native by native_request and request. Use run and monotonic nanoseconds for pulse alignment. Keep request IDs as strings. No GPU access is required.
