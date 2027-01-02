# gfx906 resource audit -- TheRock 7.12, compile-only

`amdclang++ -x hip --offload-arch=gfx906 -O3 --cuda-device-only -c` -> `__CLANG_OFFLOAD_BUNDLE__` ->
`extract_hsaco.py` -> `.hsaco`; then `-Rpass-analysis=kernel-resource-usage`, a pure-Python ELF read and
`llvm-objdump -d --mcpu=gfx906`. No GPU, no `/dev/kfd`, no `gpuq`.

| object | kernel | VGPR | SGPR | LDS B | scratch B/lane | spills v/s | waves/SIMD | `.text` B | gate |
|---|---|--:|--:|--:|--:|--:|--:|--:|---|
| `vj_moe_dot8_swl10_k7` | `vj_moe_k7_gu_q2_kernel` | 45 | 39 | 0 | 0 | 0/0 | 5 | 5528 | PASS |
| `vj_moe_dot8_swl10_k7` | `vj_moe_k7_gu_q3_kernel` | 44 | 49 | 0 | 0 | 0/0 | 5 | 6752 | PASS |
| `vj_moe_dot8_swl10_k7` | `vj_moe_k7_down_kernel` | 47 | 46 | 0 | 0 | 0/0 | 5 | 6680 | PASS |
| `vj_ds41_lmhead_w4_tropical` | `vj_lmhead_w4_prep_xq_kernel` | 11 | 22 | 0 | 0 | 0/0 | 10 | 940 | PASS |
| `vj_ds41_lmhead_w4_tropical` | `vj_lmhead_w4_tropical_kernel` | 31 | 27 | 0 | 0 | 0/0 | 8 | 3024 | PASS |

## instruction classes (per kernel)

| kernel | `v_dot4_i32_i8` | `lds_dword` | `ds_bpermute` | `ds_*_b128` | `s_bfe_i64` | `scratch_*` | `buffer_wbinvl1` | fence order |
|---|--:|--:|--:|--:|--:|--:|--:|---|
| `vj_moe_k7_gu_q2_kernel` | 32 | 0 | 8 | 5 | 0 | 0 | 0 | n/a (no fence) |
| `vj_moe_k7_gu_q3_kernel` | 32 | 0 | 8 | 5 | 0 | 0 | 0 | n/a (no fence) |
| `vj_moe_k7_down_kernel` | 56 | 0 | 11 | 15 | 0 | 0 | 1 | `s_waitcnt vmcnt(0)` before every fence |
| `vj_lmhead_w4_prep_xq_kernel` | 0 | 0 | 5 | 0 | 0 | 0 | 0 | n/a (no fence) |
| `vj_lmhead_w4_tropical_kernel` | 8 | 0 | 16 | 13 | 0 | 0 | 1 | `s_waitcnt vmcnt(0)` before every fence |

`lds_dword` covers `ds_read_b32` / `ds_write_b32` / `ds_read2_b32` / `ds_write2_b32`; the tiles move as
`ds_*_b128` only. `ds_bpermute_b32` is the `__shfl_xor` lowering, not LDS data, and is not gated.

**GATE PASS: every kernel -- VGPR max 47 <= 64, 0 scratch, 0 spills, `.text` max 6752 B <= 24,576, lds_dword=0, s_bfe_i64=0, and the BAR0 fence is drain-then-fence ordered.**
