| date | what | forecast us | measured us | verdict |
|---|---|---|---|---|
| 12-25 | r64-p1200, second copy with 64 rows interleaved, one row, 1,200 tokens | -512 (539 by queue order) | paired -488, 95 % -799..+323, load 34, bit-equal | time not proven; to mega15 |
| 12-25 | r64-trace-p1200 | - | - | refused by the gate (trace not allowed for this lane), asked clmega |
| 12-25 | r64 at six rows (sim) | - | sim q_b 48.6->46.4, o_b 49.5->46.4, o_a 41.5->41.2, relL2 about 2.8e-7 | not bit-equal, dropped here; dsdense prototypes another |

Note (12-25): r64-p1200 ran with VJ_BATCH=0 and 31.5 GiB, that is, around the memory limit of the shared loading (31.375 GiB). Not allowed for speed runs (decision of the coordinator). Its time counts for nothing; the exactness result stands. Next runs: without the head copy, 31.3 GiB, shared loading.
