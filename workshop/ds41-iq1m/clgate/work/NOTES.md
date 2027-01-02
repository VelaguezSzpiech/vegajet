# clgate notes (2026-12-24)
Installed in gate/: math_engine/engine/step_model.py, catalogs/STEP_HISTORY.json, tests/test_step_model.py, merge_gate.py prints the expected range.
Backup of the replaced merge_gate.py: work/backup/merge_gate.py.before-clgate1 (also gate/merge_gate.py.bak_clgate1). Own tree: work/dev/gate (copy before editing).
Verdicts of old and new gate compared equal on main, attn, csa, experts, flow ranges. 135 math_engine tests, 2 skipped, pass in gate/.

## Next round (after about 5 new whole-step results)
1. Append each to STEP_HISTORY.json whole_step (us saved, probe/forecast booked, noise, log file); probe pairs to "probe".
2. cd gate/math_engine && python3 -m engine.step_model   (errors, held-out, leave-one-out)
3. Expected soon: flow pos 1200 (all40, AQL), csa rawsel and chain-after-site pos 1200, experts hybrid six rows, Q1_0 one-row, attn in-place dense, cldraft/clprefill results.
4. Split flow-aql-pipeline from flow-chain-all40 properly if clint measures them separately (now DERIVED by subtraction).
Pricing questions: python3 -m engine.step_model price OP LAYERS DELTA_US [--launches N] [--basis probe|forecast]

## Not modelled yet (no data to fit)
Code size / cold instruction cache (one case), overlap with the critical path (card 1/2 slack), position dependence, rows 2..4.

## Round 2 (22:50)
Installed: engine/critpath.py, catalogs/critpath/*.txt (build 8e886b4b), catalogs/PROOFS_BEFORE_CRITPATH.txt (main/staging + traced build), crit_refresh.py, merge_gate.py block rule. History now 20 entries. Backups work/backup/*.before-clgate2.
RANKING.md comes from work/rank.py (re-run after a new trace; idea numbers are typed in there).
Open: "parallel launch" (1-6 ms) has no owner; a split in crit.py would fix csa credit. Path cap itself is not backtested (trace is newer than the history).
