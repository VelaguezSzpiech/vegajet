# Confirmation driver, Q8 wave and W4 screen

CPU review of confirm.py, confirm.cpp, conf.hpp, the launch scripts, result.py and previously recorded Q8 and Card 0 evidence. The verdict applies to measurement readiness and the Q8 report.

## Findings

P0 count 0. P1 count 0.

P2. Confirmation recall runs side 1 at K=2 with the standard policy, even when K=1 wins on speed. Use the actual promoted scheduler for the final ten-lane recall and cached-read check. Q8 confirmation reuses the first wave’s teacher evidence. Only Turbo regenerates the teacher files. result.py prints run summaries and visible recall hits. Check the expected arm count, ten distinct recall IDs, 256 tokens per speed output, teacher gate and safety logs separately before promotion. Zero matches for short contexts means no gold comparison was run.

## Driver

* In-memory regeneration reproduced confirm.cpp and conf.hpp exactly. The driver preserves phase prefill, target verification, lane commit, checkpoint, recurrence and row bounds. The measurement launch keeps the 175 W cap, 1,140 MHz memory clock check, thermal guards, VRAM and RAS checks. Each speed arm requests ten 256-token outputs and uses physical prefill chunks of 32. The earlier 8K and 143K sweeps are excluded from confirmation.
* Q8 runs 18 arms. Eight cross K=1 and K=2 with both FP16 expert exchange paths in reversed order, six test second drafts with the fused expert, and four repeat K=1. Both sides disable INT8. New policies 3, 4 and 5 affect only second drafts at nine or ten active chats. They require six eligible lanes, a positive LaneGate estimate or at least 80% eligible, respectively. Empty reach is safe. Policy 0 and the standard confidence of 0.80 are unchanged.
* Turbo runs eight arms covering both K choices in ABBA order. GOAL_BASE_FUSED fixes the expert path across both sides. Only side 1 enables INT8 on standalone exchanges. The fused expert continues to use FP16 if selected. confirm-check clears inherited switches. The driver flushes before changing modes and rejects prior pauses. Each arm gets a fresh scheduler.

## Q8 wave

I replayed 3,419 verifier rounds and 32,862 lane commits across 20 arms from q8.log. All 200 speed outputs reached 256 tokens. Lane 7 at 143K emitted EOS at position 256. The 250K outputs all ended by length. Each lane’s positions, K histogram, accepted count, active row sums and cache checkpoint matched its result. The largest elapsed-time residual after adding logged draft and verifier times was 0.000498 ms. A one-position mutation failed the replay.

| Context | Exchange | K | Median | Minimum | Visible median |
| --- | --- | --- | ---: | ---: | ---: |
| 250K | standalone | 2 | 80.4147 | 78.6063 | 13.4998 |
| 250K | fused | 2 | 80.9937 | 78.4658 | 13.5628 |
| 250K | standalone | 1 | 80.7644 | 79.5971 | 13.4607 |
| 250K | fused | 1 | 81.1634 | 79.7874 | 13.5269 |
| 143K | fused | 1 | 80.8587 | 80.2051 | 26.0798 |
| 143K | fused | 2 | 80.8625 | 78.9545 | 26.0628 |
| 8K | fused | 1 | 83.4544 | 82.6532 | 0.0000 |
| 8K | fused | 2 | 83.0733 | 80.4723 | 0.0000 |

Rates are tokens per second with the standard policy. Repeated arms use medians of their respective statistics. The 250K K=1 rows each have one observation. The paired whole-step improvements were 0.143625 ms at M20 and 0.710655 ms at M30. Every wall arm reported zero differences. The 250K speed arms matched all 2,560 output IDs per arm except both policy 1 runs at 2,554/2,560.

The three teacher traces matched the previously recorded Q8 traces byte for byte. Re-running teacher_gate.py at M20 gave 638/640 top-one agreement and mean KL 0.000800194202. Decoding the ten recall outputs independently reproduced 3/3 visible hits for every lane. The 1,732 telemetry samples peaked at 28.35101 GiB and 78/69 °C. FINISH reported zero pause time, and engine release reported zero errors.

## Confirmation wave

Independent repeat.log replay checked 3,052 rounds and 29,645 lane commits across 18 arms. All 180 speed outputs reached 256 tokens and matched all 46,080 reference positions. Maximum timing residual was 0.000499 ms. The standard side 1 K=2 recall passed all 30 visible checks.

| Exchange and policy | K | Repeats | Median | Minimum | Visible median |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standalone standard | 2 | 2 | 80.2941 | 78.3232 | 13.4324 |
| Standalone standard | 1 | 4 | 80.7859 | 79.6433 | 13.4976 |
| Fused standard | 1 | 4 | 80.9735 | 79.8050 | 13.4976 |
| Fused standard | 2 | 2 | 80.8965 | 78.4486 | 13.5146 |
| Fused policy 3 | 2 | 2 | 81.1991 | 79.7136 | 13.5527 |
| Fused policy 4 | 2 | 2 | 81.2528 | 79.3145 | 13.6053 |
| Fused policy 5 | 2 | 2 | 81.1220 | 80.0615 | 13.4628 |

Policy 5 gave the highest median of repeated per-run minima. Its individual minima were 79.9819 and 80.1411. Relative to fused standard K=2, all-ten verifier time fell from 18.7042 to 18.1990 ms and draft time from 1.4563 to 0.9950 ms. Tokens per active lane per round also fell from 1.6176 to 1.5608. The gain per round overstates the improvement at fixed output length.

The paired whole-step gains were 0.167295 ms at M20 and 0.690035 ms at M30. Every wall arm reported zero differences and zero pauses. The 1,477 external samples peaked at 28.35102 GiB and 80/70 °C, one degree higher on junction than the engine peak. Engine release reported zero errors.

## W4 estimate

I rechecked all 405 rows in dense/scan.csv against the 0.995 cosine threshold. These cover 5,028,839,424 weights. A total of 372 tensors passed and 33 failed. The scan estimates storage using 18-byte blocks. The packed benchmark uses 20 bytes, including an additional two-byte correction. I selected only packed variant 2 in k/second.log. Counts use the actual target projection groups from step0.log. The vocabulary projection runs once per rank.

| Group | Count | M20 gain in µs | M30 gain in µs |
| --- | ---: | ---: | ---: |
| Four opening projections | 12 | 68.772 | 109.440 |
| Five opening projections | 20 | 99.780 | 172.220 |
| Shared up | 28 | 52.948 | 14.308 |
| Dense up | 4 | 9.924 | 15.644 |
| Vocabulary | 1 | 52.841 | 93.882 |
| Total | | 284.265 | 405.494 |

The estimate assumes complete eligibility within these groups, additive timings and free activation conversion. The measured kernel excludes activation packing. Fused group cosine alone cannot certify each projection. The optimistic 0.284265/0.405494 ms misses the 1.0 ms minimum for either shape. These figures are a Card 0 screen, with no integrated whole-step, KL or recall claim. The five packed objects passed the strict gate again. The CPU check recovered all 131,072 activation blocks and rejected a poisoned high half.

VERDICT: PASS
