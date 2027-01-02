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

## Workshop requalification (main `a0442d54`): results supersede the earlier EQ2 counts

**Run:** `bash tools/qualify_eq2_irongate.sh` (x86 Linux; CMake/Ninja, g++, AMDGPU LLVM 21.1.8 including lld, clang-offload-bundler, llvm-readobj and llvm-objdump; Python with numpy and msgpack). This is a new blocking step in the gfx906 upstream CI lane, before the general kernel build. No GPU, private log, model weights, thermals or engine throughput measurements are involved.

The production CPU oracle passed **6,384/6,384**, yet the real gfx906 binaries revealed failures the host model could not show:

1. The upstream HIP shim incorrectly gave `blockIdx` the work-item accessors used by `threadIdx`. A freshly compiled published IronGate fixture computed `129 * threadIdx.x` for `128 * blockIdx.x + threadIdx.x` and wrote out of bounds. Use the actual workgroup intrinsics for x/y/z. Recompiling the published values/barrier fixtures with this shim makes their 44+2 numerical checks pass.
2. Opaque inline-assembly LDS reads handed results to INT8 dot instructions before the values were ready. New and old code objects failed the strict `s_waitcnt` hazard checker on all three entry points; the first draft's generic Down-partial pointer also became FLAT accesses. Use typed volatile workgroup loads/stores so LLVM tracks the real dependencies and schedules waits at consumers; preserve the lane-private accumulation. An additional binary16 class decoder supports the plain non-subword predicate generated by the qualified compiler. Unsupported forms still stop; no bounds, timing or numerical check was relaxed.
3. Two-chunk Gate+Up is now proven with actual instructions: the reference with correct waits but the previous indexing produces wrong values for Q4 and Q3 at 1,024 columns; the new kernels match the independent analytical output. A 3D launch oracle independently checks all ten FP16 classes, both NaN signs, and different work-item/group IDs across **768** outputs. All **15/15** nonzero EQ2 kernel/shape cases match their independent outputs with zero reported soft-bound accesses.

**Same-compiler comparisons.** Identical flags, geometry, nonzero inputs, simulator, and corrected group-ID shim. The untouched algorithm was not eligible for timing: it fails the hazard check. The comparison arm therefore keeps the original algorithms with **only** the include-order fix and the same wait-generating LDS helpers. All tokens route to either one expert or two (25%/75%, two distinct weight scales). This checks expert-major planned slots against token-major routing weights and exercises the second grid dimension. These are synthetic kernel-level cases, not a production routing trace.

| Tokens / model width / FF width | Down: reference → draft (µs) | GU Q4 (µs) | GU Q3 (µs) |
|---|---:|---:|---:|
| 1 / 512 / 160 | 6.256 → 5.617 | 10.840 → 10.591 | 11.433 → 11.294 |
| 4 / 512 / 160 | 8.121 → 7.339 | 15.373 → 15.326 | 15.923 → 16.037 |
| 8 / 512 / 192 | 11.397 → 10.409 | 21.739 → 21.936 | 22.224 → 22.647 |
| 4 / 1024 / 160 | 8.254 → 7.403 | wrong output → 21.981 | wrong output → 23.491 |
| 4 / 512 / 160, **two experts** | 12.656 → 11.115 | 16.697 → 16.706 | 17.251 → 17.367 |

All times **SIMULATED**. With both outputs correct, GU is a tie by the project's 3% noise rule; Down forecasts ~9–10% shorter with one expert and 12.2% shorter in the two-expert case. This is not a tok/s gain or a guarantee for other expert unions. The published DeepSeek MRI lists EQ2 in its static ISA inventory, not as a directly timed launch in the matching per-kernel table. The workshop also records unsuccessful extra LDS staging on other model paths; do not extrapolate this result to those paths.

**Unchanged resource audit after these changes:**

| Arch | Q4 GU / Q3 GU / Down metadata VGPR | Private bytes, SGPR spills | Q4 GU / Q3 GU / Down LDS bytes |
|---|---|---|---|
| gfx906 | 42 / 42 / 40 | 0 / 0 for each | 25216 / 25216 / 10240 |
| gfx908 | 43 / 43 / 40 | 0 / 0 for each | 25216 / 25216 / 10240 |

All six compiled entry points pass; there are no waivers and no forbidden LDS instructions. **Metadata is not occupancy.** The gfx906 compiler emits 42 used GU VGPRs in metadata but `.amdhsa_next_free_vgpr 85` (88 as allocated in the descriptor); it reports occupancy two because of workgroup resources. The simulator used the descriptor for both arms. Down allocates 40. Do not treat the audit's register-only waves column as achieved throughput.

**Still open:** The full upstream target is not green: the unrelated VM batch and universal VM objects fail to link the device math symbol `__ocml_sincos_f32` on both architectures. Before the shim correction universal VM also hit LLVM's VGPR-to-SGPR backend error. This draft does not guess trigonometric behavior or waive those targets. Vendor ROCm 6.4.3 is not certified by this upstream build; its prior package-signature failure was not bypassed. Hosted checks (including privacy history) and locally authorized greedy parity, memory/thermal checks and production MI50 timing remain separate. No human signoff or merge is implied.

Reconciled through `4172a03c` (#28), preserving the independently landed LLVM lookup and the workshop relocation to [vegajet-workshop](https://github.com/VelaguezSzpiech/vegajet-workshop). After #27, the same exact `tools/qualify_eq2_irongate.sh` recipe passes all 15 cases, 768 independently checked values and the gfx906 resource audits. The new portable disassembler also passes bundled calibration (6.6% / 27.9%). No duplicated tool lookup, workshop history or additional privacy baseline changes in this draft.
