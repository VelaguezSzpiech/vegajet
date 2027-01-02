---
name: iron-rule-learns-from-live-runs
description: Every live result and every failure goes into the Iron Rule's silicon ledger so its forecasts get closer to the real hardware
metadata:
  type: feedback
---

Whenever a live run finishes, or anything goes wrong (crash, hold, clock trip, wrong output, regression), record it with `iron-rule learn record`.

**Why:** user, 2026-12-21: "[quote removed]"

**How to apply:** write down the predicted delta before the run, record the measured delta after it, then `iron-rule learn pending` must be empty. Lessons change forecasts only, never sealed specs or proof verdicts. See [[agents-implement-not-just-ideas]].
