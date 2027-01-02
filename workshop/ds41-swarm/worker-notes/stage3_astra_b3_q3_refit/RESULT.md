# Stage 3 B3 — CPU energy-refit audit

**Result:** On the unrotated layer-2 weights, Q3 relL2 fell from 19.94% to 17.26% and Q2 from 46.40% to 34.21%. Both decoded norm ratios moved to within 0.000001 of unity. This is a weight reconstruction result, **not** a nine-layer decode or DSpark acceptance result. Keep Q2 off the backbone. Q3 is a candidate for Recipe E evaluation, not a measured end-to-end win.

## Implementation

`lane.patch` changes only `tools/vj_fp8_pack.cpp` and `tests/test_i8_packed_fp4.py`. `--energy-refit` opts in for Q2/Q3 g64 (including mixed jobs), after optional rotation; other group widths are rejected. Default packing is unchanged. For each nonconstant group, contract the min/max range about its midpoint by {0.60, 0.70, 0.78, 0.85, 0.92, 1.0}, clip and round to nearest even. For each code vector, fit `s = ||w-mean(w)|| / ||q-mean(q)||`, `b = mean(w) - s*mean(q)`. Store FP16 `(s, -b/s)` because the existing decoder computes `d*(q-zero)`. Choose the lowest squared error **after** FP16 rounding. Constant groups retain RTN; unrepresentable fits fail closed. No kernel, manifest schema, bit layout, guard, payload size or ABI change. The grid adds offline pack time.

## Real weights

Used the w20 cohort (expert IDs 0–15, w1/w2/w3) and the packer's production FP4 reader, packer and decoder rather than a simulated quantizer. Shard 5 actually declares 384 layer-2 experts; `--keep-experts 16` selects the lowest 16. Each run measured all 48 matrices, 566,231,040 weights, E2M1 I8 low-nibble first with two UE8M0 block-32 scales per g64. The FWHT rows use block 64, seed 99539950, with rotation undone for metrics. Payloads before/after: Q3 247,726,848 bytes, Q2 176,947,968 bytes.

Metrics pool elements, not per-tensor ratios. For reference `w` and decoded `y`, cosine = `<y,w>/(||y|| ||w||)`, relL2 = `||y-w||/||w||`. **Radial norm ratio** = `||y||/||w||`; **w26 projection alpha** = `<y,w>/<w,w>` = cosine × norm ratio. These are distinct. Matching energy does not enforce unit projection. Projection moves below 1 despite better cosine and relL2; do not infer elimination of the w26 activation bias. Clipping also increases the unrotated worst absolute error (Q3 0.02229→0.03563, Q2 0.05208→0.05881).

| Rotation | Format | Fit | Cosine | relL2 | Norm ratio | Projection alpha |
|---|---|---|---:|---:|---:|---:|
| none | Q3 | RTN | 0.980692499396 | 0.199418206847 | 1.019748863720 | 1.000060061918 |
| none | Q3 | refit | 0.985106557348 | 0.172588766281 | 0.999999897335 | 0.985106456212 |
| none | Q2 | RTN | 0.911505712543 | 0.463996296400 | 1.126296836827 | 1.026626000787 |
| none | Q2 | refit | 0.941490764922 | 0.342079571373 | 0.999999683754 | 0.941490467179 |
| FWHT | Q3 | RTN | 0.982118537597 | 0.192148016082 | 1.020559166817 | 1.002310076445 |
| FWHT | Q3 | refit | 0.985343250329 | 0.171211798193 | 0.999999334714 | 0.985342594794 |
| FWHT | Q2 | RTN | 0.913915702855 | 0.449701161027 | 1.107495263125 | 1.012157311807 |
| FWHT | Q2 | refit | 0.943839081243 | 0.335144365678 | 0.999999183865 | 0.943838310943 |

## Reproduction

All edits, builds and measurements used `/tmp/stage3_b3_build`, a private rsync copy excluding `build-gpu`. No GPU access. From a patched copy:

```bash
export TMPDIR="$PWD/tmp"; mkdir -p "$TMPDIR"
cmake -S . -B b3 -G Ninja -DVEGAJET_CPU_ONLY=ON -DCMAKE_BUILD_TYPE=Release
nice -n 15 cmake --build b3 -j2 --target vj_fp8_pack test_sub4 test_sub4_integration
ctest --test-dir b3 -R '^(test_sub4|test_sub4_integration|test_trunk_w4_pack|test_i8_packed_fp4|test_hc_base_no_truncate)$' --output-on-failure
shard=$MNT/e/models-test/deepseek-v4.1-flash-1214/model-00005-of-00048.safetensors
for rot in --no-fwht --fwht; do
  for fmt in q3 q2; do
    for fit in '' '--energy-refit'; do
      nice -n 15 b3/vj_fp8_pack "$shard" --only-prefix layers.2.ffn.experts. \
        --keep-experts 16 --threads 2 --metrics full --dry-run --group 64 --fmt "$fmt" "$rot" $fit
    done
  done
done
```

CPU build exited 0; 5/5 targeted CTests passed. The independent NumPy oracle rejected a negative control that stripped `--energy-refit` (Q2 0.699914 vs expected 0.462845). Additionally wrote and read back expert 0 with `--fwht --energy-refit --verify-pack --stride 1` for each format; all three matrices matched in-memory relL2 to verifier precision (Q3 0.171189, Q2 0.335089). Privacy audit passed with generated build files excluded. No HSACO changes or hardware tests. `git apply --check --whitespace=error` passed against the supplied repository working tree, not just HEAD.
