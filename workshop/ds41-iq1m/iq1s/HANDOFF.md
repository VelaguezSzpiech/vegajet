# Handoff of the iq1s session to the coordinator session (2026-12-24, user's order: one session for everything)
The user asked for this handoff in the iq1s chat. From now on the coordinator owns all of it.

## What moves
- DSpark on the cards, S (IQ1_S) placement and quality, the lanes dspark, dshead, dsdense, dsmoe. Results: iq1s/STATUS.md. Plan: PLAN-200.md.
- Lane control: systemctl --user status|stop ds41-lane-<lane>; restart command below. Output: <lane>/work/{lane.out,rounds.log,check*.txt,STATUS,NOTES.md,CARD.md,UNDERSTANDING.md}. Briefs: <lane>/work/prompt.txt.
  systemd-run --user --collect --unit=ds41-lane-<lane> -p MemoryMax=6G -p MemorySwapMax=0 /srv/dev/projects/ds41-iq1m/pi-lane.sh <lane> work   (all = with briefing)
- The user approved these four with full access (no sandbox) in the iq1s chat; the coordinator reports that the user approved its six there.

## User's orders still in force
- 200 tok/s on code with S, all experts, 31.5 GiB per card. Agents: DeepSeek V4.1 Flash 1214 through pi (opencode-go/deepseek-v4.1-flash), as many as useful, same access as Astra and Neon, treated as intelligent sessions, Iron Rule and skills enforced.
- Q1_0 was approved as a local commit only. Nothing of this is pushed.

## State, MEASURED unless marked
- Draft body, one card's expert share: median 2.37 ms, min 1.86 (8 drafts). Three shards on one card: 2.54 ms (96 drafts). Stages: iq1s/work/dprof5.log.
- Hits on the card, 192 free drafts: code1 4.57 (CPU 4.68), prose1 2.89 (CPU 2.80). All 16 prompts on the CPU with kernel roundings: code 4.73, prose 2.56, thinking 2.63.
- Shortlist: top 256 by base logit plus top 256 by Markov bias keeps the hits (two texts); base logit alone does not.
- S without a draft: 46.2 tok/s with the fast options.

## Programs (iq1s/work, all through run.sh = gpuq and heat guard)
- dbench/draft.cpp full draft body; FORCE=1 exact stage inputs, ONE_SHARD=1 one card's share. dbench/draftp.cpp the same with PROF=1 stage times.
  bash run.sh NAME 100 $PWD/dbench/draft $PWD/dbench/hs $PWD/dbench/in_code1 /srv/ai/work/ds41-1214-dspark-q3/pack-0000.vjdata $PWD/dbench/idx.txt     (EXTRA="ONE_SHARD=1" in front)
- dbench/dump.py inputs and CPU reference; dbench/hits.py INDIR CAP tokens per step; dbench/short2.py shortlist; ../../draft/score.py and score_q.py; qualfast.log quality of the fast options.
- Python: $MNT/coding/opt/venvs/rocm-kl-lora/bin/python. Pack: /srv/ai/work/ds41-1214-dspark-q3 (wo_a is FP8 there, converted to VJ_Q4_DOT8 at load).

## Open, in this order
1. Review each lane's work/UNDERSTANDING.md when it appears; corrections go to its INBOX.md. Run the requests in its CARD.md and write the answers to INBOX.md.
2. Head, Markov chain, sums between the cards; then the whole draft step on three cards, joined with the 6-row step. The draft always computes all 5 rows.
3. Card fill: RamImage::limit is 30.2 GiB (core/offload/ram_engine.hpp:17); raise to 30.8, 31.2, 31.5, then a 30 minute load test.
4. Shortlist on more texts before it becomes the default.

## Traps
- 256 threads reading rows 2048 bytes apart: 534 us; staggered start 178.
- vj_vm_ar.hpp:150 and vj_ds41_hc_pre_fused.hip:150 do not compile with ROCm 6.4.1; dbench uses prebuilt objects in dbench/hs.
- wo_a's input is 8-bit. Free runs differ from the CPU by relL2 of about 0.2 to 0.3: that is 4-bit rounding; judge by tokens per step.
- pi-lane.sh waits for iq1m-* card jobs only before the first work round: stop the lanes, or expect CPU load, during whole-token timings.
