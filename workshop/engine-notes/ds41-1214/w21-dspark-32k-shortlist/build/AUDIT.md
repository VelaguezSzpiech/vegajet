# gfx906 resource audit -- `vj_dspark_shortlist_argmax.hip`

Compile-only: `hipcc --offload-arch=gfx906 -O3 --genco`, then `-Rpass-analysis=kernel-resource-usage` +
`llvm-objdump -d --mcpu=gfx906` + `llvm-readelf -S`. Nothing was executed on a GPU.

| kernel | VGPR | SGPR | LDS B | scratch B/lane | spills v/s | waves/SIMD | `.text` B |
|---|--:|--:|--:|--:|--:|--:|--:|
| `vj_dspark_shortlist_gemv_bf16_m6` | 43 | 40 | 12288 | 0 | 0/0 | 5 | 12380 |
| `vj_dspark_shortlist_argmax_bf16_m6` | 45 | 56 | 12488 | 0 | 0/0 | 5 | 12380 |

| instruction class | count | gate |
|---|--:|---|
| `ds_read_b32` / `ds_write_b32` / `*2_b32` (LDS dword data) | 0 | must be 0 |
| `ds_read/write_b64` / `_b128` (LDS vector) | 48 | - |
| `ds_bpermute_b32` (`__shfl_xor` lowering) | 216 | not gated (cross-lane, not LDS data) |
| `s_bfe_i64` | 0 | must be 0 |
| `buffer_wbinvl1*` | 0 | must be 0 |
| `scratch_*` | 0 | must be 0 |
| `global_load ... glc` (coherent partial reads) | 6 | - |
| `global_atomic*` | 1 | - |
| `.text` total | 12380 B | <= 24576 B |

**GATE PASS: `.text` 12380 B <= 24576 B, VGPR 45 <= 64, 0 scratch, 0 spills, lds_dword=0, s_bfe_i64=0, buffer_wbinvl1=0**
