# Merge of w3_iron_rule_learning/work into gate/math_engine (2026-12-22)

Source (read only): /srv/dev-bulk/vj-ds41-swarm/math_engine_workers/w3_iron_rule_learning/work

Taken from the learning copy, unchanged: engine/learning.py, catalogs/SILICON_LEDGER.jsonl (83 rows),
tests/test_learning.py, tests/test_kernel_receipt_gate.py, tools/kernel_receipt_gate.py, cli/vj_math_cli.py
(its only difference to ours was the added `learn` command and `silicon_forecast` fields).

Conflicts (both sides differ), all resolved to OURS because ours is the newer shared version:
| file | learning copy | ours | kept |
|---|---|---|---|
| engine/registry.py | LOCK_SHA256 116908a8.. (9 files) | 3bea7517.. (11 files, with nano) | ours |
| specs/LOCKFILE.json | 9 files | 11 files | ours |
| tests/test_math_engine.py | expects 1 model | expects ds41 + nano | ours |
| tests/test_offload_model.py | 9 locked files, 1 model | 11 files, 2 models | ours |
| docs/IRON_RULE_ARCHITECTURE_AND_MEGA_BUILD.md | audit "VERDICT line pending" | "VERDICT: FAIL" + Q2 correction (+34 %) | ours |
Only in ours, kept: docs/{BENCHMARKS,PRODUCTION_STATUS,QUANTIZATION_OPTIONS}.md, tools/build_nemochonk_spec.py, nano spec + plan.

Found while merging: the ledger loads and its chain is intact, but the evidence files of 5 entries have changed since they
were recorded (sha256 mismatch): verify-shared-mega-prep-card-20261222, verify-wob59-live-20261222,
raw-gu-bridge-down-merge-card-20261222, raw-chain-csa-merge-card-20261222, speculation-replay-bit-identical-20261222.

Added on top (new files): engine/weight_sim.py, tools/{sample_weights,seal_samples,build_qwen4_spec}.py,
tests/test_weight_sim.py, samples/. Changed: cli/vj_math_cli.py (`sim`), SKILL.md (step 6).

Qwen4 step (race copy only): specs/{models,plans}/qwen4_35b_a3b_udq4kxl_{replica,tp3}.json added and sealed. This changes
LOCKFILE.json (15 files) and engine/registry.py LOCK_SHA256 to afa00491..; the 11 shared entries are byte-identical.
tests/test_math_engine.py and tests/test_offload_model.py: only the expected inventory changed (4 models, 15 files).

Real Qwen4 samples: samples/qwen4_35b_a3b_udq4kxl/ + samples/LOCK.json, new SAMPLES_LOCK_SHA256 in engine/weight_sim.py.

Missing baseline (2026-12-22): engine/registry.py (MissingBaselineError; load_bundle without a baseline id now picks the one
baseline bound to the model, for DS41 still w33_anchors), engine/schema.py (baseline format measured_v1 beside the unchanged
DS41 checks), cli/vj_math_cli.py (status NO_MEASURED_BASELINE, exit 2; --workload takes the names in the model's baseline).
New: tools/build_baseline.py, tests/test_measured_baseline.py.

Qwen4 proposals (2026-12-22, second step, race copy only):
- Workload names of a proposal come from the model's baseline: engine/schema.py (`normalize_proposal(p, workloads)`), prover.py, compose.py, cli.
  Without a model (`schema`, `verify-code` without `--model`) the DS41 names stay. gate/work/ds41_compare.py compares 85 DS41 and Nano answers
  with the shared copy (without `spec_hashes` and `silicon_forecast`).
- specs/baselines/qwen4_one_card_build2.json: MEASURED single runs of claude/work/bench/first.log (repeats = 1). Rebuild with work/build_baseline.sh
  (inputs work/qwen4_stages.json). `merged` buckets are designs: time of the source stages shared out by launches, derived in the registry.
- specs/plans/qwen4_35b_a3b_udq4kxl_replica.json: measured arena of the one-card engine (work/qwen4_arena.json) and the widths it ran;
  engine/equations.py `rank_budget` uses it when a plan has one.
- engine/compose.py: new refusal `source_overlap` when two buckets change the same measured launches.
- 16 sealed files, the 11 shared entries byte-identical. New LOCK_SHA256 in engine/registry.py.
- Proposals, their generator and results.json: fused/work/proposals/. Second calculation of plan_fused.py: gate/work/check_plan.py.
