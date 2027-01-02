# DS41 HC BF16 — offline only

Apply `vm_engine.cpp.diff`, `kernels.diff`, `registration.diff` at repo root (`-p1`). Keep baseline objects installed and add both `_bf16.hsaco` files. Set `VJ_DS41_HC_FN_BF16=1` only for scalar TP3 `RAW_SOL_V2` + `RAW_WOB_AR_OVERLAP` + `RAW_WOB_MEGA_FUSE` (all `VJ_DS41_`); not 59/T64/160. Default off. Only bound SOL matrices use compact allocations and in-place RNE; not lossless `bf16_exact`. Four BF16 values per 8-byte load, FP32 accumulation. Savings for 80 eligible matrices: 78,643,200 bytes (75 MiB) per rank and that many fewer weight bytes requested per token, not measured HBM traffic.

`bash build.sh` (gfx906 fast + strict gates):

| Variant | VGPR (FP32 → BF16) | LDS | .text | explicit ABI |
|---|---:|---:|---:|---:|
| sol_dual | 40 → 39 | 6644 | 9016 | 160, no hidden args |
| raw_wob_mega | 39 → 38 | 8440 | 15524 | 368, hidden x at 368 |

Both PASS: zero scratch, spills, MUL32, BFE64 and hazards. Advisory low x4/wait flags remain. Recompiled default HSACOs byte-identical (`default.log`). Host C++17 syntax, patch dry runs and repo privacy audit passed.

**Numerical qualification: partial.** `g++ -O3 -std=c++17 -ffp-contract=off -I../repo oracle.cpp -o oracle && ./oracle` uses real `../fast_lab/snapshots/ds41_l0_real` weights/scales/bases, 32 synthetic input vectors per role, ordered reductions and 20 Sinkhorn iterations. Packed vs expanded BF16 dots matched exactly. Final HC pre/post/comb passed every vector (worst relL2 0.000127 attention, 0.0000672 FFN; min cosine >0.99999999); sign corruption failed. **Raw normalized projections fail** relL2 at 0.001765 and 0.001695 despite cosine >0.99999; oracle exits 4 intentionally. See `oracle.log`. Plain BF16 RNE cannot guarantee <0.001 for linear outputs. No GPU, full-model/token parity, runtime upload or speed verification.
