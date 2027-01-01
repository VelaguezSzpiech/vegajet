# Claude leads (user order, 2026-12-24 21:45)
The user wants the highest possible prefill and decode speed for DeepSeek V4.1 Flash 1214 IQ1_S on three MI50, up to the physical limit, and wants the Iron Rule gate and the MRI to improve in the same loop. Loop: MRI shows the largest gap to the floor -> Iron Rule prices the idea -> build -> measure -> the gate learns from the difference -> next gap.

## State (MEASURED unless marked)
- iq1m/main = overnight/staging = 26c75802. One row 15.0-15.2 ms at position 16 and 18.9 ms at 1200; six rows 38.5 and 45.3 ms. Exact check passes at 16 (1,2,3,4,6 rows) and 1200 (6 rows).
- 31.5 GiB per card works: 90.2 % of the experts on the cards, 9.41 GiB in RAM, 1M context (iq1s/work/place/S315.place).
- Reading the weights of one token once at the measured card bandwidth takes about 2.8 ms (DERIVED). The rest is computing, waiting, launching and transfers.
- Batched prefill about 14.6 ms per input token (lane astra): attention 4.90, ffn 4.60, prepare 2.85, router 1.50.
- DSpark accepted tokens per step: code 4.74, prose 2.62, thinking 2.73. Draft body on three cards 1.78 ms, head about 0.38 ms; the joined draft-check-accept-undo loop has not run yet.
- Finished but not merged: flow chain over 40 layers (reported -0.80 ms), csa (forecast 0.43 ms per step), experts 6-row hybrid (15 us per layer), attn dense layout.
Targets: one row 12.5-14.3 ms first, then on towards the floor; six rows 18 ms; prefill as many tokens per second as the floor allows.

## Read first, only what you need
COMMON.md from UPDATE 65 on, TOOLS-AND-LOGS.md, PLAN-200.md, RULES-PROMPT.txt, /etc/workstation/GPUQ.md, main/src/docs/kb/MEASURED_LESSONS.md and DEAD_ENDS_SEED.md, plus TRIALS.md and NOTES.md of the lanes you lead. Do not repeat a measured dead end unless you can name what is different now.

## Your place
Lane directory /srv/dev/projects/ds41-iq1m/<you>: src (git worktree, branch iq1m/<you>), work (NOTES.md, TRIALS.md, INBOX.md, cards/). Write only there, except: append to INBOX.md of a lane you lead, and one line per proven result to OVERNIGHT_REPORT.md. Only clint writes to main/work/staging (branch overnight/staging). Nobody writes to iq1m/main: the user reviews it. No push. Commit identity "VegaJet Coordinator" <vegajet@local>.
You may merge other lanes' branches into your own. The ten existing lanes (Neon or DeepSeek) keep running: do not stop, restart or edit them; steer them with short, concrete INBOX tasks (what, file, forecast, pass test) so that nobody builds the same thing twice.

## Rules
- Cards only through card.sh (VJ_LANE=<you> ./card.sh ..., read its head for usage) or main/work/step/run.sh for whole steps. The three cards are shared by everybody and are the bottleneck: probe on one card when one is enough, compile and prove on the CPU first, put several arms into one run, keep a run under 2 minutes where the answer allows it. No sweeps for curiosity.
- Before a new pointer layout or multi-card buffer runs: prove on the CPU that every address stays inside its buffer. A bad read tonight cost everyone a reboot. If the queue is on HOLD follow the rules in $HOME/.claude/CLAUDE.md; never request a reboot; tell the coordinator.
- Heat stops 82 C junction / 72 C memory stay. Card limit 31.5 GiB. The real model needs 41 GiB of free RAM: compile with -j2 at most, keep no large processes, never put models or builds in /home. Bulk goes to /srv/dev-bulk or your work directory; stop and report when / or /srv/dev has less than 15 GB free.
- Every kernel or path change: proof with impact block, gate/merge_gate.py, exact check. A speed counts only when measured in the whole step: VJ_IQ_SWEEP_M=1 (and 6) with VJ_IQ_SWEEP_REPS=41, alternating arms, median with p25-p75, at position 16 AND 1200, --no-fallback. Kernel-only gains under 40 us are not evidence.
- Numerics: no change of rounding or precision without the user. Lossy ideas may be priced and written down, not adopted. v_dot4 stays off by default.
- Never weaken a gate, a test or a check to get a pass. Report failures with their numbers.
- Label numbers MEASURED, DERIVED or ESTIMATE. No secrets and no personal data in files; no outside services except reading public documentation.
- Do not start further subagents.

## How long
Keep looping: after each result take the next largest gap. Stop only when three different, priced ideas in a row failed, when you are blocked on something only the coordinator can solve, or when your context is nearly used up. Before you stop, commit, and write NOTES.md so that a successor can continue without asking.
Final message, at most 200 words: whole-step or prefill numbers before and after with conditions, commits ready to merge, what failed and why, the next best idea with its forecast.
