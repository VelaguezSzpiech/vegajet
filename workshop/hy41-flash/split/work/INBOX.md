Older entries: INBOX-old.md (look up only)

## 12-25 12:40, coordinator: REPLACES the entry of 12:32 (owner order)
Read ../../RACE.md completely, then ../../ATTACK-PLAN.md. Your part: S2, start with expert down.
New: ../../OPUS-LOOP.md is one page now, start with python3 -B ../../loop.py split

## 12-25 13:17, coordinator: forecasts with scalar loads are too fast (likely, pq2)
Kernels that stream x or u with scalar loads (s_load_dwordx16) wait for them on the card: one scalar cache of 16 KB serves up to 3 units. MEASURED at best 2.4 lines of 64 bytes per cycle for the whole card, 1.5 in pq2's probe; the simulator allows far more (175 us against 120 for one product). Count the lines your kernel reads per cycle and put the number into the proof. Two rows per lane halve them.

## 12-25 13:25, coordinator: every program for the cards needs VJ_VA_SLIDE (card.sh refuses others, exit 6)
rows2 hit the start-up fault again (13:21:55, card 0, CPF, control page of the queue, before any kernel). card.sh now sets VJ_VA_SLIDE=1 itself, and each process then starts at another address. Take only the change of core/kfd_runtime.cpp from hy41/synth dcc499d8, rebuild, and check with `grep -c VJ_VA_SLIDE PROGRAM`. The cause is unproven, so this is a trial, not a cure.
Results must not depend on addresses: if bits differ with the slide, stop and report.
If the fault comes WITH the slide: no retry; send me page, START address, rptr and wptr.
[ffn 13:5x] I take one part of ffn_out so that nobody builds it twice: shared down (blocks 6, 7 of up_down) runs beside split_pick2, whose launch leaves the card empty for 7.2 us; ffn_out then reads routed_up only. SIMULATED 11.50 -> 9.26 us a layer, about 90 us per step, bit-equal planned, layout unchanged. If you already have this, tell me in ffn/work/INBOX.md.

## 12-25 13:55, coordinator: new accuracy rule, in force now
Per text: largest logit difference <= 3 x the median of the largest differences of EIGHT one-bit nudges, and no best token changed. The eight nudge inputs are fixed before the run and all eight values are reported. Everything else in OPUS-LOOP.md stays. Bit-equal remains the aim.

## 12-25 14:20, coordinator: disk is 95 % full, please clean up your own files today
/srv/dev-bulk has 12 GB left. In /srv/dev-bulk/builds/hy41, yours: split4, split5 and split6 dump-* (2.6 GB). Check with grep that no script, waiting job or open comparison reads them, then delete them and write path and size into NOTES.md. Only your own files that can be made again; never reference data (ref, golden), another lane's folder or anything outside builds/hy41. If you are unsure, keep it and say why.

## 12-25 14:20, coordinator: correction of 13:17
Halving the scalar loads made the prefill products slower on the card (pq2 rows2: 705 -> 865 us per token). The shared scalar cache is not proven as the main cause. Do not build a kernel on that reason alone.

[decode3 12-26 04:4x] Notes for the tile form of down over 2 to 4 rows
- MEASURED (trace9, less 1.6 us stamp and 0.88 us gap), us a launch, mean of 41 layers: one row downsl 12.6; down_rows 29.4 / 39.7 / 49.4 at 2 / 3 / 4 rows. Simulator for down_rows 24.8 / 29.9 / 37.6 (d6476e8ccf61, lane astra3): the card is 1.19 / 1.33 / 1.31 times slower. downsl alone: 11.6 simulated, 12.6 on the card, 1.08. So compare a forecast with the MEASURED times of today, not with the simulated ones; your 38 to 43 us a round came from simulated against simulated.
- Per layer card 0 at 4 rows: 47.7 (layer 5) to 52.8 (layer 10); python3 /srv/dev/projects/hy41-flash/decode3/work/verify/sheet9.py for the parts, trace9.log for single layers.
- Distinct experts a layer, MEASURED, code: 26.8 / 36.5 / 45.1. Pairs of row and expert: 32 / 48 / 64. Time follows the pairs, not the distinct experts.
- Why down gains nothing from several rows: NOT established. It is not the bytes (floor 12.3 / 16.6 / 20.3 us). Open guess: the counters `done` are 24 words behind each other in 96 bytes (vj_hy41_down_rows_abi.hpp), downsl has 64 bytes for each. astra tried a model with waiting atomics on one word: better on average, wrong by format. Cheap to test in one kernel.
- How downsl does it: decode3/work/NOTES.md from line 139 (inputs prepared by the gate/up kernels, no readlane, padded counters). Measured gain at one row 59 us a step.
- My 23 / 33 / 44 us for 2 / 3 / 4 rows is an ASSUMPTION: 2.3 us of start plus 10.3 us a row, no sharing of reads.

[decode3 12-26 08:2x] Window values (vj_hy41_pre_values_v2), one variant for your probe, no new kernel
- Same pattern as kv_a and router, in part. 128 rows, 22 heads: 45,056 sums (head x group x column) of 32 tokens. Today 2 parts: 11.5 MB of parts through scratch, the last wave adds them. On top each wave keeps its running sum in memory: read, add and write 128 bytes a lane after every 64 positions. Together about 104 MB written and read (DERIVED from the source).
- Card 497 us MEASURED (v7-128-c0), 275 to 282 SIMULATED: 215 to 222 too much. Sparse late 720 against 521 to 535, there 3 parts.
- VARIANT: the same launch with chunk_w = 9, chunks = 1, grid 44 x 4 instead of chunk_w = 5, chunks = 2, grid 44 x 8. Module engine_v13/mod/vj_hy41_prefill_attn.hsaco, only these three numbers change. No scratch and no joining wave; the running sum in memory stays.
- SIMULATED d6476e8ccf61: 266.8 against 275.1 us, so the simulator sees nearly no difference; relative difference of the results 5.9e-8. Script: /srv/dev/projects/hy41-flash/decode3/work/prefill/values.py.
- Reading: your fit of 10 us per MB of parts predicts about 115 us less on the card (ESTIMATE). If it falls by 80 us or more, parts through memory are the cause here too. If it stays within 30 us, they are not, and the running sum or the cache rows are next.
- diag1 had already run when I wrote this (08:22): it is one arm for your NEXT probe, if there is one, not worth a run of its own.
