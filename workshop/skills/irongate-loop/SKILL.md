---
name: irongate-loop
description: The VegaJet speed loop on the MI50 workstation, with Iron Rule (IronGate) first and the GPU second. Use when making a model faster (decode, drafts, prefill), before any GPU test, after a failed test, or when the user says iron rule, iron gate, MRI loop, or speed loop.
---

# IronGate Loop: CPU Proof First, Cards Second

For HY4.1 Flash, use the approved stock control and keep exact and quality comparisons separate. See [Pi setup and measured results](../vegajet/references/hy41.md).

Check current state first (refuses out-of-order steps):
- Unified CLI: `vj next ENGINE [LANE]`, `vj check`, `vj run`, `vj ceiling`, `vj warm-arms` (skill `vegajet`).
- Direct project loops: `python3 /srv/dev/projects/ds41-iq1m/loop.py LANE` · `python3 -B /srv/dev/projects/hy41-flash/loop.py LANE`.

## Sequence
`MEASURE (whole step)` → `RANK (gap vs floor, vj ceiling >= 0.5 ms)` → `LOOKUP (dead ends)` → `PROVE (irongate/sim/forecast + proof.json)` → `CPU (bit/bounds check + vj check)` → `SCREEN (>= 200 us only)` → `CARD (paired 3-card batch in one load)` → `MERGE (switch-guarded)` → `LEARN`.

`DROP "cause"` returns to `RANK` any time before cards. For batched multi-arm runs or unattended lanes, pair with skill `hillclimb`.

## Core Rules
- Speed is only what a paired whole-step run measured; label everything else derived/estimate.
- The CPU simulator rejects bad ideas and sizes gaps; it never promotes alone. Always use the newest `sim/VERSIONS`.
- After any failure: record cause (`vj explain` / `card.sh explain`), reproduce on CPU, then retry. Two misses on one idea → change structure.
- Never relabel a speed test as `trace`/`exact`, never weaken safety/heat guards, and keep new paths behind an off-by-default switch.
- Exit `75` means the queue is closed (not a failure; do not retry in a loop).

## Reference (load only when needed)
Detailed step table & `card.sh` syntax: [references/steps.md](references/steps.md).
Simulator accuracy & 110 measured cases: [REFERENCE.md](REFERENCE.md). Proof schema: `gate/math_engine/SKILL.md`. Worker/queue coordination: skill `mi50-lead`.
