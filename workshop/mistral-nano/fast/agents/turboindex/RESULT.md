# Turbo KL CPU Selector (`cpumass`)

## Concrete Files

- `/srv/dev-bulk/builds/m5n/fast/agents/turboindex/selector.hpp`: Header-only AVX2 implementation of `cpumass::store_index` and `cpumass::select_cpu` matching the `M5N_PACKED` GPU kernels (`P/ops/kernels/m5n/vj_m5n_attn_body.hiph`, `vj_m5n_packed_score.hip`, `vj_m5n_lanes_large.hip`).
  - `store_index(uint8_t* ik68, const float* normalized_key128)`: Symmetric int4 quantization (`sc = amax * (1.0f / 7.0f)`, `inv = amax > 0.0f ? 7.0f / amax : 0.0f`, round-to-nearest-even) packed into 64 bytes (`k[2j]` low nibble, `k[2j+1]` high nibble) + 4-byte FP32 scale at offset 64.
  - `select_cpu(const uint8_t* ik68xN, int n, const float* iq4x128, const float* raw_wp4, bool exact, uint32_t* positions2048)`: Q8 query quantization (`quant128` per head), `iw = raw_wp4 * 0.044194173824159216f`, AVX2 int4xint8 dot products (`dot * (qs * ks)` -> `max(..., 0)` -> `fmaf(..., iw, score)`), `f32_key` monotonic float-bit ordering with ascending-position tie-breaking, and ascending 2048-ID output.
  - `exact == true`: evaluates all `n` causal tokens.
  - `exact == false`: evaluates all `(n + 7) / 8` 8-token block anchors (`8 * b`), selects top `16384` blocks, scores causal tokens `< n` inside those blocks, and selects top `2048` token IDs.
  - Thread-safe with no internal OpenMP or shared mutable state.
- `/srv/dev-bulk/builds/m5n/fast/agents/turboindex/test_selector.cpp`: Standalone test harness comparing AVX2 `store_index` and `select_cpu` (`exact` and frozen) bit-for-bit against an unvectorized scalar oracle implementing the kernel specification.
- `/srv/dev-bulk/builds/m5n/fast/agents/turboindex/test_selector.log`: Full output log from both Release (`-O3`) and ASan+UBSan (`-O2`) runs.

## Verification

All builds ran via `bash "/srv/dev-bulk/builds/m5n/fast/verified-build"` (`1737/1737` `PROTECTED.sha256` checks passed):

1. **Header syntax check (`turboindex_hdr`, rc=0)**:
   `g++ -std=c++20 -O2 -march=native -ffp-contract=off -Wall -Wextra -Werror -I$W -fsyntax-only $W/tmp/hdr_check.cpp`
2. **Release build (`turboindex_rel`, rc=0)** and execution (`tmp/test_selector_rel`):
   `g++ -std=c++20 -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror $W/test_selector.cpp -o $W/tmp/test_selector_rel -pthread`
3. **ASan+UBSan build (`turboindex_asan`, rc=0)** and execution (`tmp/test_selector_asan`):
   `g++ -std=c++20 -O2 -march=native -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror $W/test_selector.cpp -o $W/tmp/test_selector_asan -pthread`

Both runs passed all checks (`ALL TESTS PASSED` in `test_selector.log`):
- `store_index`: 2000 trials (zeros, `-0.0f`, half-way ties, normalized vectors, unaligned offsets `0..3`) byte-identical to scalar `quant128_i4`.
- Causal tails: `n=240000`, `n=240001` (including exact-sized buffer under ASan), `n=240007` with high-scoring partial last block anchor (`240000`), exact & frozen 2048 IDs bit-identical to scalar oracle.
- Ties & edge values: `all_ties_240005` (`0..2047` ascending), `stratified_ties_neg_wp_int4_min` (cutoff ties across blocks/tokens, negative `raw_wp4`, `-8` nibbles).
- Snapshots: `n=250000`, `n=250003`, `n=1000000` (exact & frozen), plus 4 concurrent caller threads on `n=1000000`.
