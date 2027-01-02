<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# CI gate hardening: offline run handoff

Base: `0114a275b559f37c546d11670994c1a9346c5ffc`. No production inference changes or GPU measurements.

## Findings and changes

- The baseline wrapper counted throughput INFO records as comparisons, so an absent or zero throughput baseline could pass. Require at least one matched positive-baseline throughput PASS and no failures.
- A declared execution width is checked before the TP3 parity exception. Check candidate and baseline, prefer `meta.actual_tp` over `meta.tp`, and label legacy scorecards with no TP identity. The existing DEC-010 exception is otherwise unchanged.
- Missing required tool self-tests now fail the stage rather than counting as executed.
- The DeepSeek packet-patching CPU/HIP-body oracle retains assertions even in Release builds and is registered for both flag values in separate CTest processes. A build with assertions disabled is explicitly rejected.
- The Vulkan CI software-driver job explicitly builds and runs the model-runner oracle and gates the no-ICD contract. This is independent of the installed MI50s.

## Verification

- `python3 -B -m unittest tests.test_tools_ci_regression tests.test_regression_gate`: 23 tests passed, including absent/zero/matched throughput, TP mismatches, and missing self-tests.
- Direct standalone CPU compile of the DeepSeek contract at `-O3 -DNDEBUG -UNDEBUG -std=c++17 -Wall -Wextra -Wpedantic -Werror` passed. Both `VJ_DS41_GPU_KAPATCH=0` and `=1` executions passed.
- CPU-only Release CMake configure succeeded. Generated build flags contained `-UNDEBUG` after `-DNDEBUG`; CTest registered both environments. With the directly compiled test binary at the configured target path, `ctest -R '^test_ds41_kapatch_contract(_enabled)?$' --no-tests=error --output-on-failure` passed 2/2. A negative-control syntax-only compile without `-UNDEBUG` failed with the intended assertion guard. The complete CMake target dependency graph was not built.
- Privacy audit returned 1 on untouched base and working tree; outputs were identical before this handoff note. Pre-existing unrelated gate failure is not claimed fixed.
- Vulkan SDK/lavapipe were unavailable in the offline environment. The newly blocking Vulkan runner and no-ICD checks require hosted workflow verification. Full CPU/sanitizer suite and live GPU qualification were not run.

Next: review hosted CI results, resolve any pre-existing blockers separately, and complete human review/DCO before merge.

## Requalification on the published workshop (main `a0442d54`)

The actual documented command, `python3 tools/irongate/selftest.py`, originally replayed the 59 whole kernels successfully but failed both numerical suites on a CPU-only host: disassembly required a fixed ROCm installation path. Its CI compilation step only listed kernel metadata. Main `17340d34` (merged #27) independently landed the portable AMDGPU LLVM lookup and `HIP_PLATFORM=amd` for fresh builds. This reconciliation retains that implementation verbatim and adds the independent fail-closed tests, Python metadata decoder dependency, and execution of both freshly compiled fixtures against their numerical oracles. Checkout mtimes do not silently select a different compiler. A missing measurement, a zero-test subprocess, an incomplete case table or an unfinished oracle is not a pass.

- **Bundled suite:** 44 instruction-value checks + 2 early-barrier checks; 59 whole-kernel forecasts, mean absolute error **6.6%**, worst **27.9%**. The five individual instruction timing cases are reported separately by that suite. This validates the simulator against the historical MI50 samples, not any inference throughput improvement.
- **Fresh builds:** both numerical suites also passed when run on fresh LLVM 21.1.8 code objects with the workgroup-ID correction being tested separately in #25. The uncorrected project shim caused `meet` to write out of bounds; the gate correctly refused it. Do not equate this local upstream-shim result with hosted hipcc.
- **Negative controls:** 26 `unittest` cases across the IronGate, regression and tools-CI suites. The new tests exercise zero/partial output, subprocess failure, a missing trace, incomplete release metadata and nonfinite measurement values.
- **Published full release:** archive digest verified against GitHub release `workshop-data-20270102`. Its 322-row case table references 78 absent `ops2/` instruction traces (no whole-kernel row is missing). The old loader would silently drop all 78; `IRONGATE_DATA=/path/to/release python3 tools/irongate/selftest.py --all` now refuses certification until the exporter restores them. Do not reduce the corpus floor to hide the failure.

No private run log or physical GPU was used. Hosted Vulkan/no-ICD and full baseline CI are distinct gates; nothing here changes the privacy review window or waives checks.

**Latest main reconciliation:** preserved #27's compiler lookup and HIP_PLATFORM selection; no duplicate lookup in this PR. All 224 available whole-kernel release rows also replayed (244 of 322 rows have traces), with **7.30% mean / 69.07% worst** against the existing 12/45% gates. Worst case HY4.1 lane12 k1 measured 59.65 µs versus simulated 18.45 µs. Do not waive this or reduce the release count. The complete CPU Release packet gate built its actual 198-step dependency graph and passed both registered CTest variants.

### Iron Rule catalog provenance after #27

The stale-input failure follows the three published GPU identifier pseudonyms: comparison against the preceding main confirms every other parsed field, including the 3-card physical model, is unchanged. The lifted 21-kernel catalog contains static code-object math based only on architecture, ISA constants and occupancy tables; its payload and all original kernel hashes are unchanged, only the exact hardware-document digest is rebound. The existing tile optimizer was run on the old and new reviewed inputs; its outputs agree exactly after removing only the two changed dependency digests. The previously checked-in tile file lagged this same generator for 8/21 static bank-placement proposals (it now chooses padded layouts when appropriate, not measured speedups). Regenerated all 21 proposals through `l2_lds_tile_optimizer.py --optimize-all`; do not treat them as new qualified performance settings.

`seal_specs.py` rebuilt the inventory of 19 entries: exactly the hardware document and its two dependent catalogs changed; the other 16 entries did not. The proposed registry trust anchor and optimizer input pins reflect those reviewed exact contents. No validation code or stale/partial/tampered-inventory rejection was weakened. `seal_specs.py --verify` and the complete 129-case Iron Rule suite passed (9 asset-dependent skips); a new CI regression also demands byte-for-byte regeneration of the sealed tile catalog. Historical proof manifests and privacy-review policy remain untouched; final human review of the new pins remains required.

Reconciled through main `4172a03c` (#28): the workshop now lives in [vegajet-workshop](https://github.com/VelaguezSzpiech/vegajet-workshop). Preserve main's new release download command. The trace findings above concern the archive verified before relocation; no workshop files are reintroduced by these edits.
