# HY4.1 Flash four-slot diagnosis • 29 December 2026

**NO-GO for Phase 2 kernels.** The striped far-KV gather is the dominant measured bottleneck. A fast local gather alone still leaves about 28–29 ms per step on these samples. Getting under 25 ms would require most of the gather cost plus nearly all the route/list preparation and publication overhead. The 210 aggregate milestone requires 19.05 ms, well beyond what this change alone supports. No second hardware run, kernel changes or promotion.

## Conditions and evidence

GPUQ job 3f04d2f33d9849f498bff2a5a6eefdc6, one TP3 load, 175 W cap and 1140 MHz MCLK. Stock target, draft_loaded=0, speculation=0, Q8, 262144 reserved per slot, four private inputs of 2177–3497 tokens, 12 output tokens, two orders. The original 200 W archived diagnostic was a different grant. No causal power comparison.

Two waves each reached nine joint steps. 72 joint commits over 1.127667884 s equal 63.85 aggregate or 15.96 per client, including transitions and stamped steps but excluding partial width and prefill. The 14 stable unmarked steps averaged 58.398 ms, median 57.764 ms, equivalent to 17.12 each using mean time. The two marked steps averaged 63.692 ms. Neither sample is a sustained benchmark. The difference is not a calibrated timestamp correction.

| Host interval in ms | Stable mean, 14 unmarked | First full mean, 2 transitions |
|---|---:|---:|
| Bind and input retrieval | 0.003 | 0.010 |
| List preparation excluding checks | 0.936 | 8.586 |
| Fresh list and merged checks | 0.0002 | 15.339 |
| Stripe routing and descriptor checks | 2.030 | 2.068 |
| Submit loop excluding table and publication | 2.515 | 2.133 |
| Engram table interval | 1.465 | 1.605 |
| 12 publication blocks including prior GPU work | 48.454 | 47.745 |
| Final wait and bookkeeping | 2.957 | 3.745 |
| Remaining host time | 0.038 | 0.037 |
| Total | 58.398 | 81.270 |

The first full steps incur about 23 ms more list preparation and validation. That explains the apparent width reversal. Stable execution retains the 12 waits, but they include useful GPU work. Removing waits does not save 48 ms.

## Device timestamps

Coarse barrier groups in ms. Rank 2 is the slowest gather rank both times. Rank 0 has the longest overall span at epoch 9 by 0.034 ms over rank 2. Rank 2 has the longest overall span at epoch 28. Groups include stalls and may contain fused work. The native host and device clocks overlap.

| Rank 2 group | Epoch 9 | Epoch 28 |
|---|---:|---:|
| Far gather | 29.6525 | 41.3282 |
| Publication interval | 1.0451 | 1.2570 |
| Index scan | 1.7600 | 1.7432 |
| Other index and pack | 2.9485 | 2.9405 |
| Attention and gate | 6.1242 | 6.1275 |
| Dense and shared projections | 6.5054 | 6.5206 |
| Routed experts | 4.3090 | 4.3998 |
| Exchange and mixing | 2.0594 | 1.9054 |
| Other | 0.2064 | 0.2059 |
| Device span | 54.6104 | 66.4282 |
| Host wall for the same step | 57.5875 | 69.7974 |

| Rank | Far gather, epoch 9 / 28 | Post-attention exchange, epoch 9 / 28 |
|---|---:|---:|
| 0 | 2.558 / 1.987 | 28.197 / 40.284 |
| 1 | 29.496 / 41.262 | 1.296 / 1.014 |
| 2 | 29.652 / 41.328 | 1.191 / 1.013 |

In core/hy41_step.hpp the FFN exchange follows attention. The offsetting rank times strongly suggest rank 0 waits for peers. Do not count this as an independent 28–40 ms exchange saving. The gather implementation reads packed pools above the first 512 pools through peer mappings on non-owner ranks. The stamps isolate the slow operation, not a particular PCIe link or physical cause.

## Plain M=4 scenarios, not measurements at depth

Subtract the longest gather from the same marked wall and add 0.40 ms for a favorable local gather. The historical 1227 four-row 8K and 200K single-history traces had about 0.40 ms for that operation. This gives 28.335 and 28.869 ms. A more aggressive calculation uses rank 2's device span less gather and publication plus 0.40 ms, assuming all remaining host time hidden and the publication interval eliminated. That gives 24.31 and 24.24 ms. This is an optimistic scenario for unchanged remaining work, not a physical limit.

Historical mri/1227/passes_all.csv card 0 M=4 index scan rose from 1.851 ms at roughly 8K to 3.451 ms near 196K and 7.913 ms near 980K. Interpolating scan time alone relative to this run's 1.75 ms gives about +0.6 ms at 64K and +2.1 ms near 256K. This assumes comparable four-row search, bounded selection and local gather cost independent of depth. Different histories, quantization and cache residency can break those assumptions. There is no reliable prediction for the current unmodified remote path at depth.

| Occupied per slot | Local gather only | Optimistic with publication and host work hidden |
|---|---:|---:|
| ~3K | 28.3–28.9 ms | 24.2–24.3 ms |
| 64K | 28.9–29.5 ms | ~24.9 ms |
| 256K | 30.4–31.0 ms | ~26.4 ms |

The optimistic short case barely crosses 25 ms and does not reach 22 ms. A 175 W matched unmarked local control would be needed to claim it. No estimate supports 210 aggregate from this fix alone.

## Options for a later decision

1. **If four agents are required**, compare a draft-free local mirror covering 2048–4095 with this target-only control. The original B binary assumes draft-loaded admission and cannot be substituted directly. This checks locality without changing arithmetic. It does not solve deep history. A later exact deep candidate would gather selected records on owners, transfer contiguous packed records and restore their original order with all generation and bounds checks intact.
2. **If responsiveness matters first**, certify replicated two-slot 262K Q8 with matched work. The earlier replicated two-slot median was 14.97 ms at 200 W and short depth. Two 524K Q5 slots were projected 246 MiB/card short replicated with a resident draft. Recompute target-only admission before testing. No two-slot deep certification yet.
3. **If capacity is the limiting objective**, test Q5 far records separately with quality gates. The 4 × 262K replicated deficit of 1068 MiB/card after Q5 still exceeds the roughly 756–766 MiB freed by omitting draft. Q5 alone cannot guarantee local residency.

## Integrity and rollback

All three actual commitments matched CPU predictions (31063654656, 30996868608, 30975094272 bytes). Arena including public allocations 31472041984 bytes per card, with at least 189.47 MiB above the 200 MiB reserve. All 36 public buffers released. 89,970 checks passed. 105 outer observations, 704 guard publications, zero pause frames, zero UE/DE, peak HBM 67 °C, junction 76 °C and VrMem1 raw 117. Server rc 0, queue drained and previous staging manifest restored to 0bce1171b63ce2ac4fe5dde56b0a45199650e2bd5be3ceab15af8814e263abcf. Solo current symlink remains hy41-brakefix-v3.

Original live.json remains INCOMPLETE because the acquisition verifier assumed the trailing head buffer was already aligned before prefill. KfdArena aligns the next allocation start. The last buffer's size is ceil(vocab_rows/64) times (48 × 4096 + 512 + 4), leaving 40/44/44 bytes of padding to the next start. Corrected CPU-only postflight verified the original hashes, both serial orders, all eight HTTP calls, rank words, exact output, lifecycle, clock coverage, admission, hardware and release. This is a diagnostic only.

Raw evidence is in /srv/dev-bulk/builds/hy41/cert-1229-1229/phase1target. The separate replay and result are /srv/dev-bulk/builds/hy41/phase1-1229/v2/replay.py and offline-regrade.json. Use measured.py and phase1_read.py in this directory for the numerical split. No GPU rerun was used to correct the verifier.
