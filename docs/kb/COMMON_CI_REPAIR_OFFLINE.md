<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Common CI failure repair: offline handoff

Base: `0114a275b559f37c546d11670994c1a9346c5ffc`. Reproduced the reported failure classes in main's hosted CPU, CI and Vulkan workflow logs. No GPU or model weights were used. No CI gate, spill limit or waiver was changed.

## Changes

- Infrastructure formatting: align `core/config.cpp` with the exact existing clang-format policy (no parser behavior changes).
- Shared CSA math: use Clang's loop hints only where the compiler supports them; Werror remains enabled, and GCC executes the same math. The two IQ1M host translation units that inherit this header compile without the original unknown-pragmas errors.
- Equation 2 upstream compiler: load the HIP runtime declarations before including the shared descriptor in device compilation. Plain C++ compilation does not need HIP headers.
- Equation 2 Down: use disjoint lane-private FP32 workgroup LDS words rather than keeping eight runtime-selected token partials live. The whole-32-column, width-at-most-512 validation guarantees the old short and multi-chunk branches were unreachable. The unchanged order is expert, hit group, slot, two ordered FMAs, then 16-lane sum. One weight pass per expert. Static LDS increases from 2,048 to 10,240 bytes, with matching host sizing and tests.
- Equation 2 Gate+Up: the exact upstream compiler revealed additional VGPR-ceiling failures after the include-order fix. Finish the first four-dword activation dot and FMA before loading the second group, avoid the duplicate scale load (validated globally aligned groups share one scale), and remove unreachable tail paths. The current chunk is staged at a local LDS offset; using a model-wide block number in this consumer could address another token or exceed the staging tile. The new shared offset helper uses the lane-local block. Weights, quantization, accumulation order, token routing, launch ABI and barriers remain unchanged.

## Verification

- clang-format 18.1.8 on all seven existing infrastructure lint files and clang-tidy 18.1.8 on the same three files as the existing lint target: both exited 0.
- GCC `-O3 -Werror -DNDEBUG -Wall -Wextra -Wpedantic` syntax checks for the exact failed host translation unit `core/ds41_iq1m_kfd_backend.cpp` and companion `core/ds41_iq1m_runtime.cpp` passed. Standalone `test_iq_radix` with assertions enabled passed exact wave dots, 76 masks/picks through 1,048,576 positions, and 27 compact row selections.
- Standalone existing `test_eq2_e2e_parity` using production host sources (`-O3 -Werror -ffp-contract=off`, assertions enabled): 6,384/6,384 checks passed. Includes bit-exact replay of the actual LDS partial indexing/FMA helper against the prior lane-major register accumulation, disjoint lane/slot mapping, chunk-local GU address bounds, the shared-scale invariant, and the original TP/quantization/parity cases.
- The signed official LLVM 21.1.8 toolchain (matching upstream CI compiler version) built actual Equation 2 code objects on both targets. The existing offline `tools/hsaco_audit.py` with the unchanged manifest and no waivers returned PASS for all six kernel/arch combinations:

| Arch | Kernel | VGPR | Private B | SGPR spills | LDS B | Text B |
|---|---|---:|---:|---:|---:|---:|
| gfx906 | GU Q4 | 62 | 0 | 0 | 25216 | 6308 |
| gfx906 | GU Q3 | 62 | 0 | 0 | 25216 | 7328 |
| gfx906 | Down Q4 | 56 | 0 | 0 | 10240 | 4592 |
| gfx908 | GU Q4 | 63 | 0 | 0 | 25216 | 6260 |
| gfx908 | GU Q3 | 63 | 0 | 0 | 25216 | 7280 |
| gfx908 | Down Q4 | 58 | 0 | 0 | 10240 | 4568 |

No illegal LDS instructions were flagged. The upstream include-order-only experiment produced 69/70 VGPR on GU; the committed live-range changes restore the 64-VGPR ceiling without adding private storage. AMD's older ROCm 6.4.3 CI report showed 48 B private in Down; its signed package repository failed signature validation locally, so the exact older compiler is not certified here. No unsigned packages or gate exemptions were used. Local LLVM 19 also built the new Down body with zero private storage; the original body had zero on LLVM 19 as well, so that comparison alone cannot establish the older ROCm fix.

## Outstanding privacy policy review

The redacting scanner proposed in draft #14 reports the same 37 source occurrences on base and this tree, all in its model-file category. No other category or new occurrence was observed. The existing expression matches generic model-format filenames and extension handling as well as concrete model-file references, so the count is not evidence of 37 private leaks. The existing reviewed baseline is an ancestor 517 commits behind main (verified via GitHub compare); historical patch additions and metadata must be reviewed in a complete checkout. A source change cannot erase an old added line from that review window. Do not waive these findings, split forbidden strings to evade the expression, alter the history baseline, or rewrite public history automatically. First finish the scoped owner review (including whether public format examples/functional extension handling are intended to be forbidden), replace genuinely sensitive hardcoded paths with runtime inputs, and obtain human approval for any privacy-policy or reviewed-baseline update. Draft #14 is complementary and has not been duplicated here.

## Next

Hosted full CTest/sanitizer, lavapipe, complete upstream HSACO set and older ROCm compiler qualification remain pending. Once offline gates pass, compare the affected Equation 2 GPU path and original certified model path with identical input, greedy parity and spill/thermal limits. Measure the added LDS traffic/residency trade-off; no throughput claim is made. Human review/DCO required before merge.
