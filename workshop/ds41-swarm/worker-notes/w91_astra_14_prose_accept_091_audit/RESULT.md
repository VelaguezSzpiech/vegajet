# Offline DSpark audit — partial result

`lane.patch` fixes an explicit cascade-cap override and adds an opt-in cross-rank MRI. It is not a demonstrated fix for either live target. No task-746 raw log, matched proposal traces, weights or GPU timings were supplied in the lane. The results below distinguish the reproduced bug from the two unconfirmed causes.

## Acceptance

- Compared `6213e41..7fd95c8`. `core/spec_cascade.cpp` is unchanged. `core/vm_lower_ds41.cpp::expand_dspark` limits ordinary outputs to min(5,verify_rows-1); `VmEngine::generate` limits neural_room to five at both widths. The `max_draft=11` message describes suffix capacity, not eleven predictions from the neural model. `core/server.hpp` divides accepted tokens by verification steps; the DSpark branch increments the denominator by one per cycle, not K. Increasing the configured maximum alone cannot dilute this metric.
- `config_from_env` reads `VEGAJET_SPEC_CASCADE_MAX=5`, but `generate` re-expands `max_burst_rows` to 12 with splice, and `effective_max_draft()` takes max(5,12-1). This predates the diff. The patch preserves an explicitly parsed ceiling while retaining automatic wide bursts when unset. For an M6-like suffix schedule use `VEGAJET_DS41_VERIFY=12 VEGAJET_SPEC_CASCADE_MAX=5`. This is not a default policy change and cannot explain the run if splice or the explicit override was absent.
- V4/SMART_EXIT off does not revert the verifier. `92b7455` rewrote PMC GU and DOWN for narrow M. Also check prompt prefill width if fast prefill was enabled; `prefill_batch` uses batch_M and ds41_prefill_max_M. Neither is proven to cause a divergence. Compare identical prompt IDs, shortlist, flags and model with `VJ_DS41_DSPARK_TRACE=1` and `VJ_XRAY_JSON` at VERIFY=6, 12+MAX=5, and 12 uncapped. Compare first unequal anchor, draft IDs, source, K, pred0 and bonus. If the first change is a target prediction with identical prefix and M, bisect the PMC objects rather than adjusting suffix counts.

## BAR0

The executed batch kernel is in `ops/kernels/vj_dspark_boundary.hiph`, not the scalar HC kernel. Both it and `vj_bar0_direct_push.hiph` are unchanged. Straight and Ultra V3 edits guard V4 helper inclusion. The batch leader publishes, then waits for all three senders on the tile epoch before HC reduction. Thus the stamp includes peer delay. `run_token_program` timestamps only rank 0 on proposal #2. The 2.109 ms is a sum, not three measured 703 us calls. One 2041 us outlier plus two 34 us calls produces exactly that report. A peer arriving late, transport delay and a local slowdown cannot be distinguished from the aggregate. No ordering, timeout, epoch, payload or fence changes are justified by it.

Use `VJ_DS41_DSPARK_MRI=1 VJ_DS41_DSPARK_MRI_ALL=1` to stamp all peers in the same submission. Compare `[vj-dspark-ar]` preceding and inclusive durations per packet, not absolute timestamps across devices. Long preceding work on one peer paired with long inclusive waits on the others suggests skew. Repeat across requests; measure production latency without stamps. Even subtracting the entire AR group gives 4.785-2.109=2.676 ms, already above 2.4 ms. Restoring 0.102 ms alone gives 2.778 ms.

## Verification

- `clang++ -std=c++17 -I. tests/test_ds41_draft_cap_cpu.cpp core/spec_cascade.cpp core/suffix_trie.cpp -o oracle && ./oracle`: fails the K=5 comparison against 7fd95c8, passes patched. 640/640 synthetic suffix IDs and confidence words match VERIFY=6 bit-for-bit, 128 corruption controls detected, three synthetic clock origins and non-monotonic rejection checked. Not a 40L token or GPU parity test.
- `clang++ -O2 -std=c++17 -I. tests/test_spec_cascade.cpp core/spec_cascade.cpp core/suffix_trie.cpp -o cascade && ./cascade`: 2714 checks passed (`cascade.log`).
- Shared HEAD advanced to `20cec11`. `git apply --check` passes there. In the isolated patched checkout `check/`, `clang++ -std=c++17 -I. -fsyntax-only core/vm_engine.cpp` and `bash tools/privacy_audit.sh` passed. No GPU tools or binaries run. Host-only patch; no HSACO built, so no ISA gate artifacts.
