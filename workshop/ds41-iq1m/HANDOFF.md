# HANDOFF: DeepSeek V4.1 Flash IQ1_S on three MI50. PARKED by the user, 26 Dec 2026, 20:11
User's words: [quote removed]. Nothing runs, nothing is queued, all subagents are stopped. **Do not resume unasked.**
Read this file first. TRACK.md (orders), DEAD_ENDS.md (what not to try again) and SCOREBOARD.md belong to it. The full log until now: HANDOFF-LOG-until-26dec.md.

## 1. The parked version
| | |
|---|---|
| tag / branch | `parked-20261226` = `overnight/staging` = 42f812a1, worktree main/work/staging, clean |
| build | /srv/dev-bulk/builds/ds41-iq1m-clctx/merge4f (same commit, 235 of 235 kernel files pass the gate) |
| way back | tag `staging-before-park` (746a6dad) |
| `main` | 26c75802, UNCHANGED. Nothing merged into it, nothing pushed: the user reviews first |
| run it | `park/run.sh papers\|novel\|short --cpu` (checks only, all three pass 26 Dec 20:12), then `park/run.sh papers NAME` (cards, about 5 min) |
On by default with --spec and drafts: 188 expert slots per card (64 full + 124 small), 8-bit matrix layout p8 (exact), the new kernels ship-row1 / ship-rows. `VJ_SPEC_STACK=off` = before that.
Added when parking (746a6dad -> 42f812a1, audited PASS by another lane): own threads stay off the desktop card's interrupt processor (`VJ_HOST_CPUS=all` = as before), step trace and look counter (off), auto slots for chats (off), one more memory reading in chat checks. This commit ran on the cards once (look1h, rc=0). It has no speed run of its own: the speeds below were measured 26 Dec 12:16 and 13:37 on build dec3b with the same slots and p8 named.

## 2. Speeds, real prose, tok/s
| | plain | with drafts | label |
|---|---|---|---|
| 1M | 68.4 | **about 76** | plain MEASURED, drafts DERIVED |
| short, 1,200 tokens | 75.2 | **about 78** | plain MEASURED, drafts DERIVED |
- First measured with drafts: 81.9 at 1M and 84.9 short. **Too high:** pn1m@1047936 and p-trial repeat themselves (67/70 % and 22/27 %, MEASURED), and repeats are easy to draft.
- Single places with drafts, clean: papers at 1M 90.5 and 85.6; novel at 1M 67.6 (plain 67.4: drafts bring nothing there).
- Before 26 Dec 15:50 (same texts, not corrected): 58.0 plain, 71.4 with drafts at 1M.
- "1M" is a BUILT state: one 20,480-token page 51 times plus 12,288 real tokens. No real 1M text was ever read (about 7.5 h).
- Decode is lossless. Drafts may choose another word only at a near tie (0.15 rule; the user accepted the exception for checking several tokens at once).

**Chats (`--chat`):** default 36 slots. Behind 1M, drafted, clean pair: 77.5 tok/s with 36 slots, 86.6 with 140 (+12 %, MEASURED). 140 slots must be named: `VJ_IQ_CACHE_SLOTS=auto VJ_IQ_DENSE_P8=1 VJ_IQ_PROMPT8=0` (example clctx/work/chatslots/chatslots.sh). Cost: messages are read at 320-328 instead of 547-603 tokens/s. Not the default for that reason.

## 3. Telemetry
mri/full1m/mri.html and mri-data.zip: 444 real steps, 1,087,405 launches, 1M (18:48) and short (18:24). Rebuild: `python3 build.py` there. Read-outs: clprefill/work/RANK-1M.md, clrace3/work/BUDGET-100.md (its 81.9 still includes the repeating place).
Largest parts of a mean step on the 1M novel (19.42 ms): attention matrices 2.76, small in-between steps 2.42, experts 2.23 + 1.72, draft layers 1.53 ms.

## 4. Why it stopped short of 100
- Clean level about 76, so 100 needs 31 % more, 3.1 ms less per token.
- Kernels: no candidate reaches 1 ms per step (largest 0.78 after the discount, DERIVED).
- Drafts: SIMULATED on the clean places: 10 % of wrong drafts repaired = 78.7, 25 % = 83.0, 50 % = 92.7 tok/s. Looser acceptance about +0.6 to 2.6 %.
- No proven way to 100.

## 5. Parked work, each ready to pick up
| Work | State | To go on |
|---|---|---|
| Draft training test | STOPPED by the user 20:09 before the first fit. 50 texts recorded, none of the kept ones loops: 12,343 training, 1,653 settings, 7,124 unseen tokens (/srv/dev-bulk/datasets/draft-texts/rec). fit.py: fitting math NOT audited; the early-stop test was cut off | only on the user's word. Keep it SMALL: one fit (fit.A.py, CPU, 1.3-2 h ESTIMATE), one comparison on unseen text, stop under 10 % repaired. Folder clprefill/work/drafttrain, plan PLAN.md |
| 1M check of a trained draft | rec1m.sh, build rec3 (915ec70f), dry run not confirmed | only after a passed test |
| 92 slots in chats with fast reading | iq1m/clctx-merge4 0ea964d5, build merge4e, audit PASS, NEVER run on the cards; gate leaves 859 us, limit 1,000 | user parked it. clctx/work/merge4/start92.sh default chatfast1 -p chat-slots92-1m |
| Clean second novel place at 1M | words1mn cancelled at 20:11, never ran | clrace3/work/loops/words.sh 1mn NAME ROUTE, then new scoreboard levels |
| Does the repeated page cause loops? | partly (READ) | words.sh 12kq; better state from 8 passages about 18 min of cards (DERIVED) |
| Big parts named by the user | routed experts, balance of card 0, draft overhead 2.3 ms a step, index | only if a better draft gets to 90-96 tok/s |

Unmerged branches: iq1m/clctx-merge4 (92 slots), iq1m/clctx-chatp8 (rejected), iq1m/spec-words ec8df57a (writes the words, off), iq1m/clprefill-record 915ec70f (recorder, off).

## 6. Open for the user
1. Review of the parked version before it goes into `main`.
2. Training: go on small, or drop it.
3. Prompt work is retired; its 8-bit bundle did not pass its quality check (not decided after the three allowed runs, 11 of 12 needed texts) and stays out of `main` and chat servers.
4. Looser acceptance, a trained draft as default, dropping experts, flagbeside/flagpeer: only on the user's word.

## 7. Rules that stay
- Cards only through card.sh / gpuq. HOLD: `gpuq recover`, then `hold_diagnose.py --release`, never rm. Hung card: only gpuq-card-reset. Reboot only with the user's yes.
- All 384 experts stay, decode stays lossless. No push.
- A speed counts only on real prose with under 10 % repeats, and none of our CPU work beside a timed run.
- Before a new method: what would it bring at best at 1M (under +3 tok/s: do not start), cheapest test that can refute it, two misses with one cause close the direction. Keep audits and agents few: the user called the last setup overdone.
- Helper service ds41-quiet (main/work/overnight/quiet.py, keeps our CPU work off during timed runs) is stopped; start it again before timed runs with agents beside them.
- /srv/dev-bulk: 45 GB free, keep 40. Never touch $MNT/g. Keep the 17 GB draft checkpoints (/srv/dev-bulk/vj-ds41-swarm/s3_lanes_w38/astra_fix_kd_gpu_trainer).
