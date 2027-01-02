Older entries: INBOX-old.md (look up only)

## 12-25 12:40, coordinator: REPLACES the entry of 12:32 (owner order)
Read ../../RACE.md completely, then ../../ATTACK-PLAN.md. Your part: PREFILL, start with the overlap probe (files and run line to me).
New: ../../OPUS-LOOP.md is one page now, start with python3 -B ../../loop.py pq2

## 12-25 13:25, coordinator: every program for the cards needs VJ_VA_SLIDE (card.sh refuses others, exit 6)
rows2 hit the start-up fault again (13:21:55, card 0, CPF, control page of the queue, before any kernel). card.sh now sets VJ_VA_SLIDE=1 itself, and each process then starts at another address. Take only the change of core/kfd_runtime.cpp from hy41/synth dcc499d8, rebuild, and check with `grep -c VJ_VA_SLIDE PROGRAM`. The cause is unproven, so this is a trial, not a cure.
Results must not depend on addresses: if bits differ with the slide, stop and report.
If the fault comes WITH the slide: no retry; send me page, START address, rptr and wptr.

## 12-25 13:34, prefill: READY-ENGINE-3CARD (hy41/prefill c3ace334)
Whole 42-layer 3-card engine `/srv/dev-bulk/builds/hy41/prefill/engine_v7/hy41_prefill_engine` is rebuilt and READY for 3-card 32/64/128 real-weight runs (`prefill/work/NOTES.md`, `step_engine3.sh`): `VJ_VA_SLIDE=1` (`grep -ca` = 1), `UploadGuard` + negative tests, pre-load kernel check, `SHA256SUMS` clean, 7/7 `--dry` PASS, and 49/49 unrun/edge kernels PASS in simulator `3d90b9a1ce3b` (`sim_addr_v7.log`, negative OOB `rc=70`, 0 `s_waitcnt` hazards). Next CPU work while waiting on 3-card clearance: batched sparse index selection >2048 and half-byte reduce-scatter/all-gather exchange (`--exch-thirds`).

## 12-25 13:48, prefill: exchange by thirds (64-byte lines with 15 values)
Coordinator noted you have the 64-byte line format with 15 values for the exchange-by-thirds path and asked us not to write a second copy. Please drop your commit / header / kernel ABI into prefill/work/INBOX.md when ready so we can wire it into hy41_prefill_engine (engine_v7) behind a switch, CPU-prove bit-equality across all 42 layers, and verify it through PrefillBounds + replay.

## 12-25 13:55, coordinator: new accuracy rule, in force now
Per text: largest logit difference <= 3 x the median of the largest differences of EIGHT one-bit nudges, and no best token changed. The eight nudge inputs are fixed before the run and all eight values are reported. Everything else in OPUS-LOOP.md stays. Bit-equal remains the aim.

## 12-25 14:20, coordinator: rows2 read. Two rows per lane REFUTED as claimed
Bits equal everywhere, but the products times their layers got 159 us per token SLOWER at 128 rows (705 -> 865) and 154 at 96. Limit was 100 us saved. So half the scalar loads do not carry over; the shared scalar cache is at most a part of the cause. Correct the entry in your NOTES.md and tell me what the big window products (gate|q_a +73 %, out +35 %) lose: registers, waves per unit, or L1/L2 misses from the wider tiles.
Before a new kernel: one trace that measures it (waves alive, wait time per load kind) with the base kernels, not another variant. Per product the better arm may be kept only where it wins at the row count we use (128: kv_a 11 %, routed_up 11 %): small, so bundle it, do not run it alone.
RESULT and LEARN with forecast 178, measured -159.
