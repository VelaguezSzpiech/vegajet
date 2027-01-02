# CPU-Only K8V4 Sparse Attention (`cpumass::store`, `cpumass::attend`)

Offline CPU-only implementation and verification under `VJ_ALLOW_GPU=0`. No GPU access, no `gpuq`, no network, no subagents, no live edits, and no performance claims.

## Deliverables

All created files live under `/srv/dev-bulk/builds/m5n/fast/agents/turboattn`:

- [`attn.hpp`](/srv/dev-bulk/builds/m5n/fast/agents/turboattn/attn.hpp) (`sha256: 1c8466508369a6331c2434a412848fecffd4a154713d76cf8e626c79717827c8`):
  - C++20 header-only implementation in `namespace cpumass` of:
    - `inline void store(uint8_t* kv400, const float* k256, const float* v256);`
    - `inline void attend(const uint8_t* kv400xN, const uint32_t* positions2048, const float* q16x256, float* out16x256);`
  - Matches `P/ops/kernels/m5n/vj_m5n_attn_body.hiph` (`M5N_PACKED` K8V4 `kKvRow = 400`, `kHeadDim = 256`, `kChunk = 128`, `kAttnTopk = 2048`, `0.0625f` scale) and `P/tools/m5n/vj_m5n_engine.cpp` low-M decode conventions across 16 concatenated heads (TP=3 `6/5/5` split):
    - `store`: two 128-element `int8` K halves (`1.0f / 127.0f`, `127.0f / amax`, `rintf`/round-to-nearest-even) at offsets `0..255` with scales at `384..391`; two 128-element `int4` packed V halves (`1.0f / 7.0f`, `7.0f / amax`, low/high nibbles) at offsets `256..383` with scales at `392..399`.
    - `attend`: Q quantization (`quant128_i8`), `(d0 * (qs0 * ks0) + d1 * (qs1 * ks1)) * 0.0625f` with `fma(d0, qs0 * ks0, d1 * (qs1 * ks1))`, chunk max (`-3.4e38f`), `std::exp`, wave-64 XOR butterfly reduction order (`32, 16, 8, 4, 2, 1`), 4-wave strided value accumulation (`s = w, w+4, ...`), and `attn_merge_wg` final merge (`num / den`). Supports full 2048 positions and `~0u`-terminated shorter lists.
  - AVX2/FMA fast path plus portable scalar fallback; zero heap allocations, zero static mutable state, unaligned-safe loads/stores, and no nested OpenMP (caller-parallelizable across rows).
- [`test_attn.cpp`](/srv/dev-bulk/builds/m5n/fast/agents/turboattn/test_attn.cpp) (`sha256: dd53c049731e58a09509930d6c14b83c1df30ad99857624818ef0471a20a2eed`):
  - Independent scalar oracle (`oracle::store_scalar`, `oracle::attend_scalar`), independent FP64 mathematical reference (`oracle::attend_fp64_reference`), `M5N_EMU + M5N_PACKED` 6/5/5 split cross-check, adversarial/unaligned/in-place/partial-chunk (`nsel = 0, 1, 63, 64, 65, 127, 128, 129, 255, 513, 2047, 2048`) cases, and OpenMP caller-parallel `M = 12` row test.
- [`emu_ref.cpp`](/srv/dev-bulk/builds/m5n/fast/agents/turboattn/emu_ref.cpp) (`sha256: f9b50597006abaf2a67d4667d8deda2044696ee0c68895cc5d99a98288baf8af`):
  - Read-only wrapper around `P/ops/kernels/m5n/vj_m5n_attn_body.hiph` (`M5N_EMU=1`, `M5N_PACKED=1`) running `kv_append_wg`, `attn_q_wg`, `attn_chunk_wg<true, 6u>`, and `attn_merge_wg` across TP=3 head splits `{6, 5, 5}` concatenated.
- [`build`](/srv/dev-bulk/builds/m5n/fast/agents/turboattn/build) (`sha256: 6dfb737aa66c33062286b826006e8da81777625ab767431a9cff49c2fc0ab880`)
- [`test_attn`](/srv/dev-bulk/builds/m5n/fast/agents/turboattn/test_attn) (`sha256: c5caa07a7ee2e946d012c3bdba39cda156a02b6221bcd8162894f42b1326522a`)
- [`build.log`](/srv/dev-bulk/builds/m5n/fast/agents/turboattn/build.log) (`sha256: be64ecb7608851b0cf8885b1cfff9f3f3b23edbeaae8ea1f861cad49b9fff11f`)
- [`test.log`](/srv/dev-bulk/builds/m5n/fast/agents/turboattn/test.log) (`sha256: 512e4c7a4da36a80996225de13eacad620c762bc0622028e45d13cf222878649`)

## Observed Verification

1. **Verified Builds (`VJ_ALLOW_GPU=0 bash build`, `rc=0`)**:
   - `turboattn-emu-ref`: `/srv/dev/opt/therock-7.12/lib/llvm/bin/clang++ -std=c++17 -O2 -march=native -ffp-contract=on -Wno-everything` -> `rc=0`, `1737/1737` `PROTECTED.sha256` intact.
   - `turboattn-test-avx2`: `g++ -std=c++20 -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror` -> `rc=0`, `1737/1737` `PROTECTED.sha256` intact.
   - `turboattn-test-scalar`: `g++ -std=c++20 -O2 -mno-avx2 -mno-fma -ffp-contract=off -fopenmp -Wall -Wextra -Werror` -> `rc=0`, `1737/1737` `PROTECTED.sha256` intact.
   - `objdump -d test_attn | grep -c -E 'vfmadd.*ps|vpmaddwd'`: `48` active AVX2/FMA instructions in the `-ffp-contract=off` binary.

2. **Test Suite (`VJ_ALLOW_GPU=0 ./test_attn` and `VJ_ALLOW_GPU=0 ./tmp/test_attn_scalar`, `rc=0`)**:
   - `store` (`rand_aligned`, `rand_unaligned_7`, `all_neg_zero`, `half_zero_mix`, `extreme_range`): `guard=PASS`, `vs_scalar=BIT_EXACT`, `vs_hip_emu=BIT_EXACT` on both AVX2 and scalar builds.
   - `attend` (`full_2048_sparse`, `unaligned_inplace`, `nsel_0`, `nsel_1`, `nsel_63`, `nsel_64`, `nsel_65`, `nsel_127`, `nsel_128`, `nsel_129`, `nsel_255`, `nsel_513`, `nsel_2047`, `sharp_softmax_2048`): `guard=PASS`, `vs_scalar(bits=0 max_abs=0.000e+00)`, `vs_hip_emu_655(bits=0 max_abs=0.000e+00)`, and `vs_fp64(max_abs <= 3.099e-06)` on both AVX2 and scalar builds.
   - `omp_parallel_rows M=12`: `bits=0 max_abs=0.000e+00 -> PASS` on both AVX2 and scalar builds.
   - `sha256sum --quiet -c /srv/dev-bulk/builds/m5n/fast/PROTECTED.sha256`: `PROTECTED_OK` (`rc=0`).
