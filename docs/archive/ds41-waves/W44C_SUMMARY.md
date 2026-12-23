# W44C — verify SOL v2 (offline candidate)

**Default off.** Set `VJ_DS41_VERIFY_SOL_V2=1` with an enabled M=2..6 verify plan. See `DIAGNOSIS_W44C.md` for design choices, remaining launches and the measurement plan. No GPU access, hardware measurements, model token comparisons or acceptance tests were performed. The 600/550 GB/s, <0.7 ms, ~14 ms and token-rate targets are unverified.

## Changes

- Dense v5: weight-once 24 × M output tiles for W4A4, Q8 and W4A8; a single dual dispatch for compatible QKV; one prep for raw FP32 rather than quantization per output tile. The distinct grouped WoA ABI uses its existing staged v3 pair. V4/v3 cover unsupported trunk geometry.
- Down v5: 240 persistent WGs, original slot masks and owner selection, independent scale and activation waves, one ordered FP32 combine before the selected AR. Up to 860,160 B/rank of reusable scratch, not per layer. Replay still patches the original GU and down selectors and final AR epoch.
- HC: one vectorized dispatch in place of split mix + collapse on eligible boundaries, including RMS and Q8/Q8_1; separate pre-stream entry. Independent norms after the QKV projections still run. The patch doesn't imply fewer total packets everywhere: down adds one combine and raw dense adds one prep. No changes to GU or CSA kernels. The sibling GU_COMPACT, AR_60CU and CSA_V2 implementations are absent from this base and require integration testing after merge.

## Evidence

`MAKEFLAGS=-j2`, isolated `build_w44c`, Release, gfx906 offline HIP build. Built `vj_bench_verify_sol_v2` and its baseline/candidate objects. Ten focused CTests passed, including `test_ds41_verify_sol_v2_cpu` with deliberate corruption, dense, down, HC, TP=3 mock schedules, template replay, and alias/undersize rejection. `git diff --cached --check` and `bash tools/privacy_audit.sh` passed. The CPU oracle checks numerical components and scheduling, not device execution.

| Code object | VGPR | Peak LDS (B) | Whole .text (B) | static x4/wait |
|---|---:|---:|---:|---:|
| `vj_ds41_verify_dense_v5` | 36–39 (prep 27) | 4,608 M4 / 6,912 M6 | 22,700 | 2.67–2.75 |
| `vj_ds41_verify_down_v5` | 38 / combine 22 | 9,800 | 10,420 | 2.50 / 3.50 |
| `vj_ds41_verify_hc_collapse_v2` | 28 / pre 25 | 72 | 11,420 | 0.53 advisory |

`vj_hsaco_gate`, `vj_isa_scan`, `vj_strict_gate.py --max-vgpr 48 --audit --src ...` and separate hard gates (40V dense/down, 32V HC, 12,288 B LDS, explicit `.abi` map) returned success. No private/SGPR/VGPR spills, `s_bfe_i64`, flat ops, LDS-direct dword loads or audit hazards. HC's whole-symbol ratio flags the generic streaming heuristic, not a hard-gate failure. Confirmed hidden block count X at 104/40 (dense/prep), 112 (down/combined reduction), 152 (HC) bytes. Logs: `build_w44c/{final-build,strict-final,ctest-final}.log`.

Final local `build_w44c/hsaco/` SHA-256:

```text
80ff679530f754c2b6560d354508efb7308d48eb3f5b9d3d7666ba1b58960d95  vj_ds41_verify_dense_v5.hsaco
2aab5397732c2a841b3109cb373a2226add58793a52fdaf8066b9cd2e60215f6  vj_ds41_verify_down_v5.hsaco
453177dc1f8f8239097f2a01dcc29c517d3d8e3e60e5051afc4cda00dd8dcddf  vj_ds41_verify_hc_collapse_v2.hsaco
```

**Coordinator next:** under the authorized Card-0 queue, run `build_w44c/vj_bench_verify_sol_v2 build_w44c/hsaco`. It checks every image at M=2..6, then reports paired M4/M6 timings for prequant and raw W4A4, dual Q8/W4A8, down including combine, and HC vs the two-packet split. Approx. 2 s aggregate event timing excluding setup and parity, 4–20 images per rotation (>32 MiB). Require exact GPU parity and measured benefit before a TP=3 run. Do not promote on CPU/ISA evidence alone.
