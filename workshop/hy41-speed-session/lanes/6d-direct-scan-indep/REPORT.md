# Phase 6D — independent direct scan

**CPU-only result: requested gfx906 gates and HY41_EMU parity passed.** No GPU access, queue operations, timing, or hardware parity claims. The 0.45–0.60 ms target remains unmeasured.

Base: `source` at `4308dcd338c360f46cf2c1ed46fa2ca5f349d763`. `6d-direct-scan-indep.patch` is the output of `git -C source diff` and changes only `core/hy41_indep_far.hpp`, `core/hy41_far_step.hpp`, and `ops/kernels/vj_hy41_indep_far.hip`. Apply **also** `build/manifest.patch` at integration; the source manifest was intentionally not edited. Both patches were checked, and `git diff --check` passed.

## Dispatch and work

- The existing `rows_merge` guard (`independent`, M > 1, `VJ_HY41_INDEP_FAR=1`) now packs the 152-byte `ScanIndepKA` into `vj_hy41_far_direct_indep` for eligible batches. No `VJ_HY41_DIRECT` setting is required. Grid `(60,M)`, block 256. All rows must have consistent `scan_part` metadata, contiguous `n == n0`, and `512 <= own <= 9216`. A single over-limit row selects `vj_hy41_stripe_scan_indep` for the whole otherwise valid batch. `far::spans` routes `_indep` to the extended validator, which rechecks each interval, local strides, and both peer extents without requiring a direct-path screen.
- **The actual cutoff is not 190K.** `kDirectTiles=3072`, `kCards=3`, `kPool=4`; `own=floor(pos/4)`. Last accepted position 36,867, first fallback 36,868. `kMirrored=190464` is a separate cache limit. Production 64K and 180K still use the screened scan.
- One FP32 key pass per row: 16 pools × 16 heads, two `f4` pairs per inner iteration to keep VGPRs low, same 128 ordered FMAs, ReLU, four weighted sums and final addition tree as scalar direct. At 3,072 tokens each card has 256 candidates: all fit in 511 cells. These emit directly to list and both peer boxes, padding with `kNoPool`, without a score scratch write or grid rendezvous.
- Above 511 local candidates, groups write ordered scores at `kXHead`. A per-row phase-2 acquire/release ticket elects the last group, avoiding spin waits. It reuses key LDS for 2,048 scores and a 256-bin histogram; the tail stays in scratch. Existing `rank511`, `prefix`, and `emit_cell` preserve lower-pool tie breaks and ascending emission order. A failed query suppresses publication for that row. The fallback's `HIDE_V` before `readfirstlane` keeps uniform bounds scalar on LLVM 22 (43 → 39 VGPRs) without changing the math.

## Offline gfx906 verification

`bash build/verify.sh` uses ROCm 6.4.1 `hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -mllvm -disable-machine-licm -std=c++20`, then `clang-offload-bundler --unbundle` for the gfx906 ELF, `llvm-readelf -sWn`, `llvm-objdump -d`, and `tools/vj_strict_gate.py --max-vgpr 40 --max-lds 12288 --require-abi-set --kernarg-map build/abi.map` with the HIP source and both local native gate tools. The gate table was generated from a build-only copy of the manifest with the proposed entry. No waiver or manifest skip. The same strict checks passed with `bash build/verify.sh /srv/dev/opt/therock-7.12 therock`.

| `build/vj_hy41_indep_far.hsaco` symbol | VGPR | LDS B | FUNC B | SGPR/VGPR spills | Private B |
|---|---:|---:|---:|---:|---:|
| `vj_hy41_far_pack_indep` | 16 | 0 | 3296 | 0/0 | 0 |
| `vj_hy41_far_gather_indep` | 37 | 0 | 1844 | 0/0 | 0 |
| `vj_hy41_far_store_indep` | 23 | 1600 | 3924 | 0/0 | 0 |
| `vj_hy41_far_merge_indep` | 38 | 7236 | 4784 | 0/0 | 0 |
| `vj_hy41_far_direct_indep` | 35 | 9552 | 4040 | 0/0 | 0 |
| `vj_hy41_stripe_scan_indep` | 40 | 11332 | 10248 | 0/0 | 0 |

Total text is 28,680 B across six functions; the specified 24,576 B limit is **per FUNC**. No LDS-direct dword loads, flat operations, MUL32 or BFE64 reported. Direct kernarg offset 0, size 152. TheRock direct: 34 VGPR, 9,552 B LDS, 4,028 B FUNC, zero spills. See `build/{vj_hy41_indep_far,therock}.{gate.log,readelf,objdump}` and `build/SHA256SUMS`.

## CPU correctness

`bash build/parity.sh` compiles `build/parity.cpp` with Clang C++20, `-ffp-contract=off`, `HY41_EMU`, and the repository attention emulator. It runs the actual kernel sources and `rows_merge`/`far::spans` on seeded FP32 keys, queries, signed head weights, Q8 screens and bounds. It compares all 511 cells plus the untouched 16-byte sentinel in each of `list`, `tx[0]`, `tx[1]` against scalar `vj_hy41_stripe_scan`.

- **48 batches, 1,071 whole-buffer `memcmp(8192)` comparisons, zero differing bits** (`build/parity.log`). M=2/3/4, all three card indices, 3,072 / 16,384 / 65,536 / 184,320 positions, mixed depths including 3,072 / 8,192 / 65,536 / 131,072, minimum depth, 511/512 boundaries, cutoff ± one pool, all-tied scores and permuted key slots.
- 156 independent direct rows checked. In 78 rows from fallback batches, the test checked **both** the production screened path and an extra raw call to the new direct body on contiguous mirrored intervals, bypassing host dispatch only in the emulator. This is safe for the test because the LDS cache is bounded and remaining scores use allocated scratch. The scalar `vj_hy41_far_direct` reference was additionally checked for 122 rows fitting its fixed LDS array; never invoked beyond its capacity.
- Negative checks: disabled switch, bad shape/stride/depth/peer/partition, missing screen on fallback, deliberate one-bit corruption, and failed-query isolation. `tests/test_hy41_direct_plan.cpp` also passed 360 cases each at widths 0, 2 and 4 (`build/direct_plan.log`). Emulation does not model device cache visibility, peer traffic or timings.

## Additional checks

The optional diagnostic `--audit` (not the strict gate) reports terminal-drain warnings across the module and low x4/wait for direct, store and stripe; no load-use hazards (`build/isa_audit.log`). The repository-wide `tools/privacy_audit.sh` fails on pre-existing `.gguf` matches (53 files at HEAD), and its history baseline is absent. Its working-tree patterns pass on all three changed files and the manifest patch (`build/changed_privacy.log`, `build/privacy.log`). No unrelated files were changed to suppress these findings.
