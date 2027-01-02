---
name: card-fault-guard
description: Why the PC froze (full MI50 resets), the guard that blocks lanes after card faults, and the kernel patch that blocks full resets
metadata:
  type: project
---
User order 2026-12-25: structural guardrails so that a card fault can never freeze the PC again, not rules for agents.
- Finding: 34 full card resets 2026-12-14 to 12-25; at least 5 PC stops came within 15 s of one that never finished.
- Live: `gpuq-faultguard` service plus a check in `worker.py`. Source `/srv/dev/projects/gpuq-noreset`, rules at the end of `/etc/workstation/GPUQ.md`.
- Kernel livepatch `gpuq_noreset` blocks full resets, live since 2026-12-25 01:21 and at every start. A hung card then needs a PC restart.
**Why:** the user wants freezes prevented, but agents must stay able to act: they unlock lanes and restart the PC (`agent-reboot`) on their own findings, no approval from the user.
**How to apply:** never add an owner-approval step to card unlocking. Undo of the patch is in `install-patch.sh`. See [[gpuq-speedups]].
