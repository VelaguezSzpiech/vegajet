---
name: agents-implement-not-just-ideas
description: Optimization subagents must implement and test their highest-value ideas through the Iron Rule, and report back only with real results
metadata:
  type: feedback
---

Subagents running the Iron Rule loop must not stop at a ranked list of ideas. They take the highest-value idea, write the kernel and engine changes, compile, pass the Iron Rule gate, test it, and iterate; they come back when it passes and the best result is real.

Work as a continuous loop: biggest lever -> implement -> test -> if it gives nothing, write it off with the reason -> use what was learned to find the next biggest place where memory is used inefficiently -> repeat.

**Why:** user, 2026-12-21: "[quote removed]"

**How to apply:** run lanes through `math_engine_workers/lever_loop/lever_loop.py` (shared BOARD.jsonl, LIVE_RESULTS.md). Every optimization lane prompt asks for a working patch, built objects, gate receipts and a ready live run, not a ranking. After the live run, record the outcome in the Iron Rule ledger and send the agent the lesson for the next round. See [[subagents-astra-neon-medium]], [[raw-decode-goal-200]], [[iron-rule-learns-from-live-runs]].
