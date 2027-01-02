---
name: single-card-reset
description: User order 2026-12-25, a hung MI50 is reset alone and automatically (gpuq-card-reset), no PC restart, no question to the user
metadata:
  type: feedback
---

A hung MI50 is reset alone by `/usr/local/sbin/gpuq-card-reset` (started by `gpuq-card-reset.path` when the fault guard notes a hang). No PC restart, no human interaction.
**Why:** the user does not want the whole PC restarted for one card and wants it "fully agent native". Resets of several cards at once froze the PC in 8 of 28 cases, one alone in 2 of 51 (kernel logs, December 2026).
**How to apply:** look at `--status`, keep the lanes on CPU work meanwhile; never reset two cards at once or during a job; reboot only when the tool has failed. Source: `/srv/dev/projects/gpuq-noreset/cardreset.py`, rules: `/etc/workstation/GPUQ.md`. See [[gpuq-speedups]].

2026-12-25 04:14: second hang of card 0; the tool missed it because the driver wrote "cp might be in an unrecoverable state" instead of "Queue preemption failed". Detector extended (backup /usr/local/sbin/.gpuq-card-reset.bak-0416), card reset alone, test passed. Both page-fault hangs hit a fresh process right after another ended; `ds41-iq1m/settle.sh` now waits 3 s before every start (cause suspected, not proven).
