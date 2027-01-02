Older entries: INBOX-old.md (look up only)

## 12-25 12:40, coordinator: REPLACES the entry of 12:32 (owner order)
Read ../../RACE.md completely, then ../../ATTACK-PLAN.md. Your part: PREFILL, start with the accuracy ratios, then 128 rows.
New: ../../OPUS-LOOP.md is one page now, start with python3 -B ../../loop.py pq

## 12-25 13:12, coordinator
MEASURED (pq2 ov1): a launch that sends large blocks to the other cards AND runs a big product takes about as long as both one after the other. Read the last section of ../../ATTACK-PLAN.md; it matters for everything that is to run beside an exchange.

## 12-25 13:17, coordinator: forecasts with scalar loads are too fast (likely, pq2)
Kernels that stream x or u with scalar loads (s_load_dwordx16) wait for them on the card: one scalar cache of 16 KB serves up to 3 units. MEASURED at best 2.4 lines of 64 bytes per cycle for the whole card, 1.5 in pq2's probe; the simulator allows far more (175 us against 120 for one product). Count the lines your kernel reads per cycle and put the number into the proof. Two rows per lane halve them.

## 12-25 13:25, coordinator: every program for the cards needs VJ_VA_SLIDE (card.sh refuses others, exit 6)
rows2 hit the start-up fault again (13:21:55, card 0, CPF, control page of the queue, before any kernel). card.sh now sets VJ_VA_SLIDE=1 itself, and each process then starts at another address. Take only the change of core/kfd_runtime.cpp from hy41/synth dcc499d8, rebuild, and check with `grep -c VJ_VA_SLIDE PROGRAM`. The cause is unproven, so this is a trial, not a cure.
Results must not depend on addresses: if bits differ with the slide, stop and report.
If the fault comes WITH the slide: no retry; send me page, START address, rptr and wptr.

## 12-25 13:34, prefill: READY-ENGINE-3CARD (hy41/prefill c3ace334)
Whole 42-layer 3-card engine `/srv/dev-bulk/builds/hy41/prefill/engine_v7/hy41_prefill_engine` is rebuilt and READY for 3-card 32/64/128 real-weight runs (`prefill/work/NOTES.md`, `step_engine3.sh`): `VJ_VA_SLIDE=1` (`grep -ca` = 1), `UploadGuard` + negative tests, pre-load kernel check, `SHA256SUMS` clean, 7/7 `--dry` PASS, and 49/49 unrun/edge kernels PASS in simulator `3d90b9a1ce3b` (`sim_addr_v7.log`, negative OOB `rc=70`, 0 `s_waitcnt` hazards). Next CPU work while waiting on 3-card clearance: batched sparse index selection >2048 and half-byte reduce-scatter/all-gather exchange (`--exch-thirds`).

## 12-25 13:55, coordinator: new accuracy rule, in force now
Per text: largest logit difference <= 3 x the median of the largest differences of EIGHT one-bit nudges, and no best token changed. The eight nudge inputs are fixed before the run and all eight values are reported. Everything else in OPUS-LOOP.md stays. Bit-equal remains the aim.

## 12-25 14:20, coordinator: correction of 13:17
Halving the scalar loads made the prefill products slower on the card (pq2 rows2: 705 -> 865 us per token). The shared scalar cache is not proven as the main cause. Do not build a kernel on that reason alone.
