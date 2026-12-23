# W39A — verify dense v4 (offline, opt-in only)

`VJ_DS41_VERIFY_DENSE_V4=1` takes precedence over v3/v2; unset leaves the old selection intact. Dual binding still requires `VJ_DS41_VERIFY_QKV_DUAL=1`. No device access, speedup, live token parity, or two-second runtime qualification is claimed.

## Design

One shared stage feeds 32 rows (256 threads), or 16 rows (128 threads) when the 32-row grid would have fewer than 180 workgroups. Both sides of a dual use the same width, with independently rounded row ranges. At 2,112 rows this gives 132 WGs; 1,280+576 gives 116; 5,120 gives 320; 25,600 gives 800. The first two still fall below 180, so actual utilization needs measurement. Compared with v3 the full groups stage each activation once per 2 or 4 waves, not once per wave. This is not a measured HBM reduction.

Prequant producers issue four vector loads per active lane on full tiles. Fused producers load token bursts per eight-lane block, limited to four tokens on W4A4. The v3 codec, per-lane K order and XOR reduction are reused. Output addressing is recomputed after the loop to avoid spilling live predicates. Single buffering retains the overwrite and publish barriers; doubling the 3,856-byte M6 W4A4 stage at 128 threads would allow at most eight WGs per CU by LDS, i.e. four waves/SIMD. The compiled register limits give at most six waves/SIMD for M4 and five for M6, not eight. No split-K or extra rounding step.

## Final gfx906 code object

`build/gpu-gfx906/hsaco/vj_ds41_verify_dense_v4.hsaco` SHA-256 `d93c3782af0eecacd8a66f7988f8647bfef4ad5e5896827a1d43a1266052ee83`.

| Entry suffix | VGPR | SGPR | LDS B | Text B | x4 / vmcnt(0) | Ratio | MUL32 total / in loop |
|---|---:|---:|---:|---:|---:|---:|---:|
| m4_w4a4 | 40 | 58 | 2576 | 4788 | 13/5 | 2.60 | 1/0 |
| m4_q8 | 38 | 56 | 2304 | 4536 | 14/4 | 3.50 | 1/0 |
| m4_w4a8 | 38 | 56 | 2304 | 5360 | 11/4 | 2.75 | 1/0 |
| m4_dual | 39 | 67 | 2304 | 9880 | 25/9 | 2.78 | 2/0 |
| m6_w4a4 | 46 | 56 | 3856 | 6312 | 15/6 | 2.50 | 1/0 |
| m6_q8 | 47 | 56 | 3456 | 5976 | 16/4 | 4.00 | 1/0 |
| m6_w4a8 | 47 | 53 | 3456 | 6968 | 13/4 | 3.25 | 1/0 |
| m6_dual | 47 | 64 | 3456 | 12940 | 29/9 | 3.22 | 2/0 |

`tools/vj_strict_gate.py` with the ABI header and source scans, and separately `--audit --require-audit-pass`, passed all eight entries. Manifest and ISA gates passed; zero scratch, spills, flat ops, `s_bfe_i64`, LDS-direct dword loads or audit hazards. ELF `hidden_block_count_x` is 72 for six single entries and 104 for both dual entries, equal to host struct sizes. The v4 gate requires these offsets and the 256-byte implicit block. MUL32 is the audit's `v_mul_lo_u32`: disassembly branch/fall-through reachability found no path from any of the ten multiplies back to itself. Dual has one row-offset multiply per codec branch.

## Verification and handoff

- Built `vegajet`, both dense v3/v4 HSACOs, `test_ds41_verify_dense_v4_cpu`, and `vj_bench_verify_dense_v4` offline with the gfx906 preset and TheRock 7.12.
- CPU-release CTest: `test_ds41_verify_dense_v3` and `test_ds41_verify_dense_v4_cpu` passed. The v4 CPU replay compares FP32 bytes including padding against v3 for M=2..6, three single formats, Q8/W4A8 dual, both producer modes, both widths and ragged K. It checks a corrupted result fails comparison. It does not simulate wave timing or barriers.
- Gfx906-build host CTest: dense v2, v3 schedule, v4 schedule and v4 CPU all passed. Mock schedules cover opt-in precedence and three-rank fallback. Strict gate hardening: 38 tests, 1 skipped, no failures. `bash tools/privacy_audit.sh` passed.
- Coordinator: under the rig queue, expose only Card 0 and run `build/gpu-gfx906/vj_bench_verify_dense_v4` (optional argument: HSACO directory). It uses device 0, one warmup and 32 timed iterations per arm, M6/M4 synthetic projections, finite bitwise output checks and HIP event timing. Cases include WO-B K=2816/2560, Q-B N=2112 plus 11264/10240, dual 1280+576 by 5120, and both Engram formats at 25600 by 6144. Repeated inputs can favor cache; verify whole-step time and tokens before enabling.
