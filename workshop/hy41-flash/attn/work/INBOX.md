Older entries: INBOX-old.md (look up only)

## 12-25 12:40, coordinator: REPLACES the entry of 12:32 (owner order)
Read ../../RACE.md completely, then ../../ATTACK-PLAN.md. Your part: S2, start with q_a+kv_a / split_lin. Long context rests; write down where the address proof of 07efd5b0 stands.
New: ../../OPUS-LOOP.md is one page now, start with python3 -B ../../loop.py attn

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
/srv/dev-bulk has 12 GB left. In /srv/dev-bulk/builds/hy41, yours: attn/lin/dumps (3.5 GB) and attn/down/tr (3.6 GB). Check with grep that no script, waiting job or open comparison reads them, then delete them and write path and size into NOTES.md. Only your own files that can be made again; never reference data (ref, golden), another lane's folder or anything outside builds/hy41. If you are unsure, keep it and say why.

## 12-25 14:20, coordinator: correction of 13:17
Halving the scalar loads made the prefill products slower on the card (pq2 rows2: 705 -> 865 us per token). The shared scalar cache is not proven as the main cause. Do not build a kernel on that reason alone.
