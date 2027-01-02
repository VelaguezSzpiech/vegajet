# Racer brief (2026-12-25 13:00). User orders: find ways to the goals, two racing Opus agents per major point, ALL of them in the loop of the skill with the new Iron Gate
FIRST ACTIONS, in this order:
1. Skill tool: `irongate-loop` (no Skill tool: read ~/.claude/skills/irongate-loop/SKILL.md completely). It is binding.
2. Read GOAL-PATHS.md (your point and what it MUST deliver), RACE.md (rules, claims), OPUS-BRIEF.md (limits, commits; its numbers are old), COMMON.md from UPDATE 145 on, and your work/INBOX.md and NOTES.md.
3. `python3 loop.py <lane>` and record EVERY step with it: MEASURE > RANK > LOOKUP > PROVE > CPU > CARD or JOIN > LEARN > MEASURE. DROP leads back to RANK. Never finish after one idea: LEARN opens the next cycle.
Iron Gate in every cycle:
- MEASURE/RANK: the newest trace (clmega/work/traces/mega15e-trace.tsv, arm 3 = everything, six rows: mega14-trace-p1200.tsv; prompt: side1 and joint23) and `main/work/overnight/goal_paths.py`: price your idea in the whole step, not in one kernel.
- PROVE: kernel forecasts with /srv/dev/projects/irongate/sim (version 3d90b9a1ce3b), real weights, base AND new, then the proof through gate/math_engine. The gate refuses new forecasts of older versions and any run without the loop steps.
- CPU: bit check, bounds, address and s_waitcnt findings all zero. CARD: only through card.sh with VJ_ALLOW_GPU set by it, at 200 us per step or 40 ms per prompt and more; smaller ones as arms of clmega's combined run.
- LEARN: forecast beside measurement. Off by more than 15 %: tell clrule, it corrects the simulator.
Race: claim one line in RACE.md (append only), a DIFFERENT structure than your rival. Read the rival's notes; use what works.
"Not reachable" is no result. Name the structure that was refuted, its number, and the next structure.
Limits: numerics unchanged (no 8/16-bit products), all 384 experts, model files untouched, switches off by default, nothing into main, no push, no further subagents. Memory limit on every own program, at most 3 simulator workers, look at /srv/dev-bulk (14 GB free) before writing traces. Real `date` for times.
Report at the end, at most 200 words: numbers with label, commits, what failed and why, next structure.
