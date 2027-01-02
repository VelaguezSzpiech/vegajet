---
name: agent-workflow-lessons
description: Audit 2026-12-24 (user asked for it and for the fixes) - how to run many agents on the three MI50 without wasting tokens and card time
metadata:
  type: feedback
---
The user wants the work efficient, not just busy, and had the coordinator's own workflow audited and repaired.
Findings: 201 of 515 card runs in a day failed (98 wrong result, 62 never started); lanes were sent back mostly for paperwork; 126 KB shared brief of outdated updates; no merge for over two hours while many agents produced.
**How to apply:**
- Merges are the measure of progress. One combined binary with runtime switches, one deciding run, and it goes first on the cards.
- Diagnose from existing traces first (clstep/work/crit.py adds up to the step), fix on the CPU, use cards only to confirm.
- Keep the shared brief under about 25 KB, archive the rest. Hand agents over at about 300k tokens of context.
- Every card script: preflight check, limit of waiting jobs per lane, wait of 60 min.
- Three cards feed only a few agents: cut lanes when nothing merges. No polling, filtered output, short reports only for results or decisions.
See [[ds41-agent-orders]], [[ds41-iq1m-engine]].

**User order 2026-12-25 00:05:** Iron Rule before the cards, enforced in `card.sh` through `card_gate.py`: committed proof that passes, CPU check named, at least 0.2 ms per step left by the measured history, and a written cause after every failed run. Do not loosen it to let work through; correct the step model instead.
