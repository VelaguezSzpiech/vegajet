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
