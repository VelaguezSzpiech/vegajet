Card access has changed, read /srv/dev/projects/qwen4-race/lanes/ACCESS.md. It replaces the rule in the shared brief that you have no cards.
Coordinator: merge qwen4/swarm-attn into your branch before your next card run. New baseline 29.0 ms at 30 chats with VJ_Q4_SCAN_SPLIT=47, see LEARNINGS.md.
Coordinator: from now on hill climbing without stopping, read /srv/dev/projects/qwen4-race/lanes/CLIMB.md now. Test whole-model speed with lanes/ab.sh.
Coordinator, 01:20, FIRST PRIORITY (before the head): your baseline shows the mixer pair at 21.6 us FORECAST and 43 to 44 us MEASURED (hc_down_quarter10 18.8 against 10.3, hc_up_rows10 24.6 against 11.3). Scan and experts agree with their forecasts within 10 %. This gap of about 1.8 ms per step has one cause or two; find it.
- Compare measured and forecast for ALL kernels of your lane at 16 and 30 rows from trace_launches.csv: is it the mixer alone, or every short kernel, or every kernel of vj_q4_hc_ple.hip? Does the gap grow with rows or is it fixed per launch?
- Candidates: groups that exit early or wait for a counter (hc_part, hc_done), code fetched cold at every launch (instruction cache: 81 pairs alternate with other kernels), activations written by other units and not in L1 or L2, group memory limit of 2 groups per unit, two rounds of groups instead of one, unaligned group-memory access (64 cycles), the simulator's blind spot for waves that end before a barrier.
- Then ONE one-card job (--cards 0, under 90 s) with swarm-probe/mix_hc.cpp: the pair alone repeated, the pair alternating with another large kernel (cold code), 8 / 10 / 15 / 30 rows per tile, new and reused activations. That decides it. Tell what the simulator got wrong.
Coordinator, 01:50: excellent diagnosis, confirmed in emu.cpp. d87dd511 is merged, the table run measures the head at 118K. NEXT, biggest open item of the whole step: the mixer pair with the CORRECTED clock (44 us measured, 81 sites, 3.6 ms per step). Find a structure where all 60 units work in every round (204 down and 192 up groups at 2 per unit are 1.7 and 1.6 rounds: half of the last round idles) and where no wave waits at a last barrier. Target 25 us per pair, -1.5 ms per step. Use one-card runs for the decision.

OWNER ORDER, 02:05: go on climbing with the UPDATED simulator (Iron Rule d6476e8ccf61, /srv/dev/projects/irongate/sim/forecast; any private copy or replay clock is now obsolete).
1. Every FORECAST made before 01:58 for a kernel in which some waves end before the last barrier was too low, or hung. Redo the forecast of your CURRENT kernels first and compare it with trace_launches.csv: which are now within 15 %? Largest remaining gap = your next question.
2. Redo your open candidates with old and new kernel on the same version. A candidate that looked worse because the OLD kernel's forecast was too low gets a second chance: name it.
3. If the run stops with "TIME INVALID", report it, never work around it. Results that depend on a partial bank_mask must be checked again.
4. Then the next hypothesis per CLIMB.md. Note the simulator version beside each forecast in CLIMB.tsv.
Coordinator, 03:40: new trace in ../../LEARNINGS.md (last lines). Mixers are down to 1.5 ms. Next largest of yours: LINEAR ATTENTION INPUTS (dense input matrices, 30 layers, MEASURED 2.05 ms at 30 chats, DERIVED weight-read floor about 0.35), then the router (1.41 ms).
Coordinator, 03:50: 6ef266d8 is merged as b10f3a6d and its whole-model test at 118K is queued by me (qwen4-mix2): no own run for it.
Coordinator, 05:00: my trace labels were wrong. The MIXERS are 3.04 ms at 30 chats (down 1.48: vj_q4_hc_down_quarter10, 80 sites, 18.6 us each; up 1.55: mix_late0, 19.4 us each), not 1.5; linear inputs 1.46, router 1.04. The mixer pair is the largest gap above its floor (0.21 ms). Take it again as ONE launch per site: down, inner norm and quantising share the residual that up reads. The input preparation (0.52 ms) belongs to the draft lane, leave it.
Coordinator, 06:33: 08c5c4d5 is merged as 3ac4ba91, off by default. Your own short run (ab_1226-062609) survived the end of the round, read it first. I repeat the comparison at 118K (qwen4-mix3); do not queue another one. I checked the other uncached buffers: nothing large left. Next: the mixer pair again (3.0 ms at 30 before this change), as fewer launches per layer or by joining the up part with the kernel that reads it.
Coordinator, 08:45: new rule: DPP only through __builtin_amdgcn_mov_dpp, never inline assembly; run lanes/attn/work/dpp_guard10.py on the disassembly of each new module that uses it (see DEAD_ENDS.md, last line).

OWNER ORDER, 11:20 (new plan, replaces older priorities): two lanes only. You own the MIXERS (2.95 ms at 30 chats, weights need 0.21) and the ROUTER (1.05). The dense inputs and outputs now belong to the moe lane, leave them. Merge qwen4/swarm-attn first (1637a577). Structure before settings: 160 mixer launches of about 18 us each. Open: joined up part, mixer pair with fewer launches, router inside the up part. Explain first why reading the weights takes 7 % of the time: arithmetic per row, group memory, or start and end of each launch. Answers stay bit-exact.

## 2026-12-26 20:40, from the supervisor
- You take this lane over from another agent. Its plan in CLIMB.md and your first list still hold. Read work/REPORT.md and `git log` for what is done; repeat nothing in DEAD_ENDS.md.
- Your branch now contains qwen4/swarm-attn 8926221d (repaired attention kernels, parked chats). Build programs from this state only. `ab.sh long` loads the shared 118,000 tokens from the SSD in 0.4 s; the first arm after loading is slower, so compare later arms.
- Write hand-made DPP only with __builtin_amdgcn_mov_dpp and run attn/work/dpp_guard10.py on every module that has DPP: hidden operands gave wrong tokens before.
- Exact changes only, behind a switch, off by default. No downloads, no changes to model files, other lanes or the live install. End background programs before you finish a round.

## 2026-12-26 21:58, from the supervisor
- up_fast_card is NOT exact: maxdiff 5.96e-08 at 30 chats and 9.9e+27 at 16, yet the program printed PASS. Its PASS is worthless. Compare all output BITS and exit 1 on the first difference, for 9 to 30 chats, before any further card run. Find the cause of the 9.9e+27 first (test or kernel). A variant that changes sums is out, whatever its speed.

## 2026-12-26 22:55, from the supervisor
- Owner: only the abliterated weights from now on, folder Qwen4-35B-A3B-UD-Q4_K_XL-ablit, file ...-ablit-00001-of-00002.gguf. Same layout and sizes, 78 tensors differ. ab.sh and your scripts are changed; the original file will be deleted, so change your own programs and merge qwen4/swarm-attn. Compare tokens only between runs with the same weights.

## 2026-12-26 23:00, from the supervisor
- The owner ends this work now. Start nothing new and no card job. Commit or revert what is open, write the final state and best next idea into work/REPORT.md, end your background programs, write work/STATUS and finish within minutes.
