---
name: mi50-guard-telemetry-evidence
description: "Where the MI50 guard's per-card telemetry and trip records live, and how to analyse clock pins offline without touching devices"
metadata:
  node_type: memory
  type: reference
  originSessionId: <uuid>
  modified: 2026-12-19T18:21:48.952Z
---

The rig guard (`$HOME/local-ai/scripts/guard.py`, unit `mi50-guard`) writes 1 Hz per-card CSVs and trip records to `$HOME/local-ai/run/`:

- `log.csv` (card 0c), `log-0000_45_00.0.csv`, `log-0000_48_00.0.csv`. Columns as read on 2026-12-19: epoch, edge °C, junction °C, mem °C, W, sclk, mclk, busy %, 3 VR temps, fan rpm.
- `TRIPPED` (live latch) and archived `TRIPPED*` files with epoch + cause.

This is enough to study clock pins (`sclk≈922 mclk=350` while busy) with no gpuq call and no device sysfs read. Ready-made read-only scripts: `/srv/dev-bulk/vj-ds41-swarm/s3_lanes_hi/s3_fable_cross_stage_blindspots/analysis/{pin_stats,burst_hazard,pin_recovery}.py`, run as `python3 -I <script> $HOME/local-ai/run <since_epoch>`.

Findings as of 2026-12-19 (see that lane's `CROSS_STAGE_BLINDSPOTS.md`): pins are not correlated with temperature or power; card 45 never pinned; the guard does SIGINT → 5 s → SIGKILL on clock-pin trips. Related: [[vegajet-campaign-self-healing]].
