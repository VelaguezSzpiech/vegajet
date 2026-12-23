# DS41 Verify dense v3 and AR/Post v3 — gfx906 offline verification

Baseline: `5d941e4`. No GPU was accessed. The ISA results below are static, not measurements of residency, bandwidth, latency, or TP=3 BAR0 behavior.

## Dense diagnosis and change

ROCm 6.4.1 `llvm-objdump -d` located every `v_mul_lo_u32` in the four affected symbols. In each format branch, the first nonliteral multiply formed the fused activation's token byte offset, and the second formed the weight row byte offset. The multiply-by-31 sites came from W4A8 bytewise sign extension (eight per block, two blocks in the weight burst).

| Suffix | Fused stride / weight row multiply addresses | Multiply-by-31 addresses |
|---|---|---|
| `m4_w4a8` | `42C4 4568` | `47B0 47B8 47C8 47EC 47FC 4810 4840 485C 4A5C 4A6C 4A98 4AB0 4AB8 4AC8 4AF8 4B14` |
| `m6_w4a8` | `70DC 74DC` | `75FC 7614 761C 762C 7648 767C 769C 76A4 7984 799C 79A4 79B8 79D4 7A08 7A28 7A30` |
| `m4_dual` | `83A8 8650 8E88 90FC` | `8894 88A4 88D0 88E0 88F0 890C 8924 8948 8B50 8B60 8B80 8BA0 8BAC 8BBC 8BEC 8C04` |
| `m6_dual` | `9FD0 A3E0 ACA4 B038` | `A500 A514 A538 A540 A550 A588 A590 A5AC A890 A8A0 A8CC A8D4 A8DC A914 A91C A938` |

Bytewise add/XOR replaces the sign extension. Fused staging scalarizes the wave-uniform token stride and bursts the W4 activation reads, with no reads past ragged tiles. The only remaining `MUL32` is row-byte addressing (one per format branch). Dual shares the same LDS allocation between Q8 and W4A8, and terminal drain is after both format branches. The inline ABI remains 72 B for singles and 104 B for dual (which has two output descriptors).

## AR/Post v3

`VJ_DS41_VERIFY_AR_POST_V3=1` takes precedence over v2 and enables the split boundary. It also selects the AR/Post object for split down when `VJ_DS41_VERIFY_DOWN_V3=1`. V3 has 40 workgroups of 256 lanes versus v2's 64 workgroups of 128 lanes in this checkout (`kArThreads == 128` for v1/v2). That is 80 vs. 128 remote tile-flag writes per rank, excluding the local writes. At M=6, each active push wave handles one token's tile per push iteration, and every epilogue lane handles its assigned column for three tokens. The last group is masked for odd M. The three `rx` reads issue before a single wait, and both `rx` and `hc` load with `glc slc`. The BAR0 helper, per-wave store drain, leader publish fence, and acquire fence are unchanged. Static disassembly shows the publish wait at `0x1824` and invalidate at `0x1828`, and the acquire invalidate at `0x201c`.

## Exact `vj_strict_gate.py --audit --src` output

TheRock 7.12: `hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I .`, then `clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --unbundle`. The diagnostic warns at **2.5**, while the dense strict gate enforces **2.0**. The multi-symbol dense object's aggregate `.text` is 43,244 B; the manifest's **per-kernel** cap is 24,576 B. Largest dense symbol: 8,940 B. VGPR ranges are 32–40 for dense and 24 for AR; largest dense LDS is 3,856 B. Both objects passed the manifest/ISA/strict gates (zero scratch, spills, LDS-direct dword, `s_bfe_i64`, or flat operations). The tightened dense gate rejected the baseline object as a negative control.

```text
=== ISA AUDIT: build/w32/before/vj_ds41_verify_dense_v3.hsaco ===
kernel                                          INS   VLD   X4 VMWAIT  x4/wait  LDmin  LDavg MUL32 DRAIN  HAZ STATUS
vj_verify_dense_v3_m4_w4a4                      680    14    8      5     1.60      6   52.6     2    OK    0 FLAG(low_x4_per_wait=1.60)
vj_verify_dense_v3_m4_q8                        569    14   10      4     2.50      8    8.0     2    OK    0 PASS
vj_verify_dense_v3_m4_w4a8                      637    11    7      4     1.75      8    9.0    18    OK    0 FLAG(low_x4_per_wait=1.75)
vj_verify_dense_v3_m6_w4a4                      802    14    8      5     1.60      6   71.8     2    OK    0 FLAG(low_x4_per_wait=1.60)
vj_verify_dense_v3_m6_q8                        700    14   10      4     2.50      7    7.7     2    OK    0 PASS
vj_verify_dense_v3_m6_w4a8                      768    11    7      4     1.75      7    8.7    18    OK    0 FLAG(low_x4_per_wait=1.75)
vj_verify_dense_v3_m4_dual                     1335    25   17      7     2.43      8    8.5    20 FAIL(1)    0 FLAG(terminal_drain=1,low_x4_per_wait=2.43)
  TERMINAL_DRAIN vj_verify_dense_v3_m4_dual@0x96f8 idx=1066 vm_outstanding=1 lgkm_outstanding=1
vj_verify_dense_v3_m6_dual                     1533    25   17      7     2.43      8    8.5    20 FAIL(1)    0 FLAG(terminal_drain=1,low_x4_per_wait=2.43)
  TERMINAL_DRAIN vj_verify_dense_v3_m6_dual@0xb6fc idx=1232 vm_outstanding=1 lgkm_outstanding=1
=== ISA AUDIT: build/w32/before/vj_ds41_verify_ar_post_m_v2.hsaco ===
kernel                                          INS   VLD   X4 VMWAIT  x4/wait  LDmin  LDavg MUL32 DRAIN  HAZ STATUS
vj_ds41_verify_ar_post_m_v2                     545    18    0     14     0.00      2    6.8     1    OK    0 PASS
=== ISA AUDIT: build/w32/after/vj_ds41_verify_dense_v3.hsaco ===
kernel                                          INS   VLD   X4 VMWAIT  x4/wait  LDmin  LDavg MUL32 DRAIN  HAZ STATUS
vj_verify_dense_v3_m4_w4a4                      908    23   11      5     2.20      6   52.6     1    OK    0 FLAG(low_x4_per_wait=2.20)
vj_verify_dense_v3_m4_q8                        570    14   10      4     2.50      8    8.0     1    OK    0 PASS
vj_verify_dense_v3_m4_w4a8                      789    14    8      4     2.00      7    8.3     1    OK    0 FLAG(low_x4_per_wait=2.00)
vj_verify_dense_v3_m6_w4a4                     1030    23   11      5     2.20      6   71.8     1    OK    0 FLAG(low_x4_per_wait=2.20)
vj_verify_dense_v3_m6_q8                        701    14   10      4     2.50      7    7.7     1    OK    0 PASS
vj_verify_dense_v3_m6_w4a8                      918    14    8      4     2.00      7    8.3     1    OK    0 FLAG(low_x4_per_wait=2.00)
vj_verify_dense_v3_m4_dual                     1365    28   18      7     2.57      7    8.2     2    OK    0 PASS
vj_verify_dense_v3_m6_dual                     1620    28   18      7     2.57      7    8.2     2    OK    0 PASS
=== ISA AUDIT: build/w32/after/vj_ds41_verify_ar_post_m_v3.hsaco ===
kernel                                          INS   VLD   X4 VMWAIT  x4/wait  LDmin  LDavg MUL32 DRAIN  HAZ STATUS
vj_ds41_verify_ar_post_m_v3                     540    18    0     12     0.00      2    6.7     0    OK    0 PASS
```

## CPU results

- `test_ds41_verify_dense_v3`: PASS. The W4A8 unpack check is exact against the old expression. Additional baseline-vs-candidate CPU replay compared all 7,359,840 output bytes including canaries with `cmp` (identical SHA-256 `44d1a8fdbd163b015a7132821cd8c0435ac5eb1d933a14c9a16c5681ba45669c`). The independent scalar GEMV comparison remains tolerance-based because the reduction order differs.
- `test_ds41_verify_qkv_dual_cpu`: PASS, bit-exact dual vs. separate projections.
- `test_ds41_verify_ar_post_split`: PASS, bit-exact AR + hc_post replay for M=2–6 and byte-exact quantized/BF16 outputs; cached and fresh TP=3 packets agree.
- `test_ds41_verify_down_v3`: PASS, bit-exact CPU partials and v3 write-out packet geometry/epoch/ABI assertions.
- Strict-gate Python tests: 36 run, one skipped, zero failures. Privacy audit: PASS.
