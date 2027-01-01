# Trials of lane pq
- 10:20 FP32 tail effect, SIMULATED: q8 product 5120 rows 217.6 us (960 groups), 5632 rows 379.1 us (1056 groups). 10 % more rows, 74 % more time.
- 10:15 3-plane dot4 alone, DERIVED: 928 against 1088 operations per 32 x 32 tile, at most 1.17 times. No 1.5 (same result as lane prefill).
- 10:40 stream kernels, first build: d4 89 registers, 325 SGPR spills; f32 53 registers, 11 SGPR spills. Not fit for a card yet.
- 11:52 v4 ahead read: SIMULATED 278.8 us on 5632x3072/64 (v2 286.7, old 379.5). Layer probe crash = hipMemsetD8 missing in the simulator; FFN probe over 700 MiB.
- 13:15 v7 (one buffer of 16 tokens, no read ahead): SIMULATED 373 us, refuted. v8 (32 tokens, touch the column first, then ask for the next; weights one step ahead; L2 read ahead): 237.4 us on 5632x3072/64, 81 % arithmetic (v4 278.8, old 379.5), relL2 4.43e-7. nudge arm of the morning was INVALID: hc_init missing in HY_NAMES, so no bit was flipped (all distances exactly 0); repeated since 13:03.
- 13:20 accuracy, MEASURED on the CPU, whole model, six texts, 247 positions, against ONE nudge (old rule): 24 bits median 1.18x but 7.7x on text code; 20 bits 11.3x; 16 bits 4.2x. 20 and 16 bits closed (LEARNED.tsv). 24 bits judged again with eight nudges: nudge8_run.log.
- 13:30 v9 layer 2, 128 rows, SIMULATED: products in one-row form, too fast to believe (needs 2.64 lines of x per cycle; MEASURED best is 2.4 for the card).
- 13:41 v10 r2 (two rows per lane, groups of 128 threads): 5632x3072/64 SIMULATED 252.7 us, 1.24 lines per cycle, relL2 4.02e-7; old 379.5 SIMULATED. With groups of 64 threads 327.4.
