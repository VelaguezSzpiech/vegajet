Card access has changed, read /srv/dev/projects/qwen4-race/lanes/ACCESS.md. It replaces the rule in the shared brief that you have no cards.
Coordinator: merge qwen4/swarm-attn into your branch before your next card run. New baseline 29.0 ms at 30 chats with VJ_Q4_SCAN_SPLIT=47, see LEARNINGS.md.
Coordinator: from now on hill climbing without stopping, read /srv/dev/projects/qwen4-race/lanes/CLIMB.md now. Test whole-model speed with lanes/ab.sh.
Coordinator, 01:12: your commits are merged (472b9ba2). Merge qwen4/swarm-attn, then measure on the cards yourself with lanes/ab.sh (moe: START="VJ_Q4_MOE8=0" lanes/ab.sh moe VJ_Q4_MOE8=1 "..."). Then go on climbing.
Coordinator, 01:35: 4545bcee merged. Count the gain as 0.52 ms (warm pair), not 1.14. The tile.patch work (block SiLU, one hidden quantisation, -0.61 ms forecast) is the right next step; test it on top of VJ_Q4_MOE8=1.

OWNER ORDER, 02:05: go on climbing with the UPDATED simulator (Iron Rule d6476e8ccf61, /srv/dev/projects/irongate/sim/forecast; any private copy or replay clock is now obsolete).
1. Every FORECAST made before 01:58 for a kernel in which some waves end before the last barrier was too low, or hung. Redo the forecast of your CURRENT kernels first and compare it with trace_launches.csv: which are now within 15 %? Largest remaining gap = your next question.
2. Redo your open candidates with old and new kernel on the same version. A candidate that looked worse because the OLD kernel's forecast was too low gets a second chance: name it.
3. If the run stops with "TIME INVALID", report it, never work around it. Results that depend on a partial bank_mask must be checked again.
4. Then the next hypothesis per CLIMB.md. Note the simulator version beside each forecast in CLIMB.tsv.
Coordinator, 03:45: MOE_STREAM is merged (adc468c0). New trace in ../../LEARNINGS.md: experts are 6.0 ms of 22.3 at 30 chats, and card 1 needs 3.77 ms for the up part against 3.30 on the others, so both wait. Find the cause (its share of columns and rows, format mix, or the card itself); even work is worth about 0.5 ms (DERIVED).
Coordinator, 05:15: do not park the two up-kernel ideas one by one (grouped reads with 12 waves -0.22 ms, SiLU in the quantiser -0.23 ms): build them together with MOE_SIX behind separate switches and measure ONE run at 118K, 30 and 16 chats, all on against all off.
Coordinator, 05:25: three expert forecasts in a row (FRONT, SIX, DELAY: -0.41 to -0.64 ms) measured nothing. Before the next card run find out what the simulator misses in stream_up4: compare its busy time and memory traffic per launch with the trace (1.31 to 1.55 ms per step on up4). Then choose the idea by that.
Coordinator, 06:40: MOE_PAIR at 118K gave nothing at 30 chats (21.57 -> 21.48 ms, noise) and about 0.1 ms at 16. It stays off. Two adjacent products do not help; look for structure (launches, waiting for the slowest group, card 1's 192 columns) instead of the inner loop.
Coordinator, 08:45: new rule: DPP only through __builtin_amdgcn_mov_dpp, never inline assembly; run lanes/attn/work/dpp_guard10.py on the disassembly of each new module that uses it (see DEAD_ENDS.md, last line).

OWNER ORDER, 11:20 (new plan, replaces older priorities): two lanes only. You own the DENSE PRODUCTS (new: linear in 1.44, linear out 0.90, full in 0.80, full out 0.29 ms at 30 chats; weights need only 0.65 of the 3.43) and the EXPERTS (4.83, weights need 3.1 to 3.5). Merge qwen4/swarm-attn first (1637a577). Dense first: they are not limited by reading weights, so say what limits them (vj_q4_set_rows 48 us, vj_q4_out_rows 30 us per launch): integer dot products, row scaling, group memory or the end of the launch; compare measured and forecast per launch. History: integer-first scaling lost, linear output with 6 waves forecast 814 -> 705 us (attn/work/REPORT9.md line 9). Answers stay bit-exact.

## 2026-12-26 20:40, from the supervisor
- You take this lane over from another agent. Its plan in CLIMB.md and your first list still hold. Read work/REPORT.md and `git log` for what is done; repeat nothing in DEAD_ENDS.md.
- Your branch now contains qwen4/swarm-attn 8926221d (repaired attention kernels, parked chats). Build programs from this state only. `ab.sh long` loads the shared 118,000 tokens from the SSD in 0.4 s; the first arm after loading is slower, so compare later arms.
- Write hand-made DPP only with __builtin_amdgcn_mov_dpp and run attn/work/dpp_guard10.py on every module that has DPP: hidden operands gave wrong tokens before.
- Exact changes only, behind a switch, off by default. No downloads, no changes to model files, other lanes or the live install. End background programs before you finish a round.

## 2026-12-26 22:50, from the supervisor
- Rounds of 25 to 60 seconds that only repeat "no candidate" cost quota and bring nothing. Work a whole round on ONE new structure of 0.35 ms or more, or write STATUS BLOCKED with the reason.

## 2026-12-26 22:55, from the supervisor
- Owner: only the abliterated weights from now on, folder Qwen4-35B-A3B-UD-Q4_K_XL-ablit, file ...-ablit-00001-of-00002.gguf. Same layout and sizes, 78 tensors differ. ab.sh and your scripts are changed; the original file will be deleted, so change your own programs and merge qwen4/swarm-attn. Compare tokens only between runs with the same weights.

## 2026-12-26 23:00, from the supervisor
- The owner ends this work now. Start nothing new and no card job. Commit or revert what is open, write the final state and best next idea into work/REPORT.md, end your background programs, write work/STATUS and finish within minutes.
