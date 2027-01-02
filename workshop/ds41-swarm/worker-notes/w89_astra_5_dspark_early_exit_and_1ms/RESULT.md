# DSpark smart exit — offline handoff

`lane.patch` enables `VJ_DS41_DSPARK_SMART_EXIT=1` on the existing DS41 DSpark verify plan. No GPU run, kernel modification, full build, or new HSACO. The 1 ms goal is **not established per neural submission**. The first confidence logits arrive after the draft program drains. Host truncation cannot retroactively remove any of those 54 packets. This patch reduces verify width, avoids whole submissions, and removes one separate V3 DLoop stage-2 download, not the mandatory rank waits/status checks.

## Behavior

* Reuse the packed `[did0, ids..., confidence logits...]` readback and existing stable sigmoid. With smart exit active, replace legacy p_min/K_min on this path: keep at least one, cut before p < .45 or cumulative survival < .25 (.40 following a weak first-token miss). Uniform p >= .85 can go full width. Stop a cut chain from regrowing via DLoop or suffix extension; a final p < .70 also blocks extension. Apply the same rule across stage 2. Existing room, governor and eviction caps still apply. K=11 needs a wide plan and a suitable suffix/extension; one five-output forward cannot synthesize 11 tokens.
* Keep the existing suffix-first decision, min_match, confidence and backoff. Unless `VEGAJET_SPEC_CASCADE_MIN` is explicit, accept a confident prefix of length one instead of requiring four. Existing suffix-only cycles already cost zero neural launches. After two failed neural probes with p0 < .25, use up to two CPU one-token guesses from the suffix index (anchor fallback) through the same M=2 verifier. A hit clears backoff. Explicit depth_gov takes precedence over this cooldown. No smart policy for CoPrune/AcceptMoE, DriftGuard/adaptive pruning, raw-step override or forced serial verification. Trace with `VJ_DS41_DSPARK_TRACE=1` (`source=cooldown` distinguishes bypasses).
* No change to `step_batch`, its equality predicate, bonus, undo, stop logic or seed commit. Conditional on identical causal target rows across widths: by induction, each matching draft equals the next greedy token; at first mismatch or exhaustion the bonus is the target prediction on that identical prefix. The committed row consumes exactly root plus matches. Thus proposal choice and depth cannot change the greedy sequence. CPU tests prove this for the tested oracle; they **cannot** certify GPU floating-point row invariance or device cache rollback. Compare token streams against flag-off on silicon before promotion.

## Timing model, not benchmark

`python3 model.py`: exact rational arithmetic for declared histograms. Rate = 1000 × (cycles + total accepted) / (sum verify ms + 2.67 × neural submissions). Excludes CPU, sink, synchronization outside these times, prefill, EOS and boundary effects. V2/V3/V6 = 15/18/26 ms for M=2/3/6. Verify that lean M=2 is actually available (`VJ_DS41_VERIFY_LEAN_M2=1`).

| Assumed distribution | baseline → smart tok/s | gain | smart draft ms/cycle |
|---|---:|---:|---:|
| Prose M6 mean .85 → 65% M2, 35% M3, same acceptance | 64.53 → 98.82 | +53.15% | 2.670 |
| Same, 65% bypass neural, same acceptance | 64.53 → 108.92 | +68.80% | 0.9345 |
| Same bypass, all CPU guesses miss, mean .50 | 64.53 → 88.32 | +36.87% | 0.9345 |
| High-confidence Code M6 mean 4.5 unchanged | 191.84 → 191.84 | 0% | 2.670 |
| Code mean 4, 20% shift M6 neural → M3 suffix | 174.40 → 188.42 | +8.04% | 2.136 |
| Repeat already 100% suffix M6 mean 5 | 230.77 → 230.77 | 0% | 0 |

At least 62.55% of cycles must avoid the neural forward to average <=1 ms at 2.67 ms/submission with no DLoop. The 64-cycle sustained low-confidence zero-hit CPU test schedules 22 submissions (0.9178 ms/cycle modeled; 0.89 steady state). **Not** an estimate of actual P_RAW_64 bypass frequency. The supplied mean .85 cannot determine retained acceptance, p distribution, suffix hits, or Code performance. Actual gains require paired traces; later cycle boundaries change after truncation. No V4 speedup assumed.

## Evidence

* Patch SHA256 `33e5af720ec19ab4101b8e4d9238d68b73c7d04137f5db9111334e6065cd0807`. `git apply --check` and actual apply in isolated clean clone at `5ab7ef2c80967c752005e499c8020fc588815d0d`, followed by C++17 syntax and oracle PASS. Also checked against shared working tree without writing it. `git diff --check`, `bash tools/privacy_audit.sh` PASS.
* From patched clone: `clang++ -std=c++17 -I. -Iinclude -Ithird_party/hip_shim/include -fsyntax-only core/vm_engine.cpp`; `clang++ -std=c++17 -I. -O2 tests/test_ds41_dspark_smart_exit.cpp core/spec_cascade.cpp core/suffix_trie.cpp -o ../oracle && ../oracle`. 40,962 exact prefix token/state comparisons over all masks and cuts for K=1..11; 40,962 corrupted bonuses rejected. Tests include real short and 11-token cascade decisions, cooldown and invalid confidence. Existing `tests/test_spec_cascade.cpp` compiled the same way: 2,714 checks passed (`cascade.log`).
* `gate.log`: ran `python3 /srv/dev-bulk/vj-ds41-swarm/repo/tools/vj_strict_gate.py --max-vgpr 40` individually on all nine W88 staged V4 HSACOs. All PASS; maxima 39 VGPR, 8960 B LDS, 7072 B kernel text, zero scratch/FLAT/BFE64. They are separate V4 objects, not replacements for the confidence/status ABI. No copies or new objects needed in `hsaco/`.
