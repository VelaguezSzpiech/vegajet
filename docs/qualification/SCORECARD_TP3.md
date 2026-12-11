# Universal Engine TP=3 Scorecard (`feat/universal-engine` @ `2026-12-08`)

- **Branch & HEAD:** `feat/universal-engine` (`e04320b` + `2026-12-08` sub-10 ms `verify_straight` sprint, built with `-DVEGAJET_ROCM_PATH=/srv/dev/opt/therock-7.12`)
> Historical scorecard: measured at 150 W caps before 2026-12-05; current rig and thermal policy: `docs/RIG_POLICY.md`.

- **Hardware & Telemetry:** `3× AMD Instinct MI50 32 GB` (`gfx906`, PCIe BAR0 P2P, `150 W` cap), `0 UE / 0 CE / 0 DE` (`rasStop=null`, `ceDelta={}`), `TMem = 38–48 °C` (`< 65 °C`)
- **Execution:** Every GPU run serialized through `gpuq` / `tools/rig_queue.sh --rig`, RAS read before/after, kernel log scanned.

## Verified `TP=3` Benchmarks

| Model | Workload / Flags | Throughput (warm) | Latency | Parity / Accept | Coverage / Notes | Commit |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- |
| **Qwen4-35B-A3B-UD-Q4_K_XL** | Straight-Line Spec Verify (`M=2`, `VEGAJET_DENSE_W4=1`, `vj_xray` `n=64`) | **167.04 tok/s** (`177.8` at matched `0.97` acc) | **11.15 ms/step** wall (**`9.96 ms` GPU**, `0.85 ms` bar wait) | `0.88` mean accept (`4/4` `--sweep 4 -n 128` identical at **`10.90 ms/step`** uninstrumented) | **`81/81` straight-line** (`82` dispatches), fused AR, straight PLE, BF16 router, atomic-free P3 | `2026-12-08` |
| **Qwen4-35B-A3B-UD-Q4_K_XL** | Raw `M=1` Decode (`VEGAJET_MTP_K=0`, default) | **99.6–104.1 tok/s** | 9.60–10.04 ms/tok wall (9.18–9.23 ms/tok GPU) | **4/4** token-identical | 81/81 straight-line launches | `ad1fda6` |
| **Qwen4-35B-A3B-UD-Q4_K_XL** | Batched Prefill (`VEGAJET_SWEEP_PP=512`, `VEGAJET_PREFILL_W4A8=1`) | **924.5 tok/s** | 553.8 ms (512 tok) | **2/2** token-identical | `M=512` batched prefill | `ad1fda6` |
| **Qwen4-35B-A3B-UD-Q4_K_XL** | Opt-In Spec Verify (`VEGAJET_MTP_K=1`, `VEGAJET_EQ2_MOE_UNION=1`) | **64.6 tok/s** | 15.47 ms/tok | **2/2** identical (`0.55` mean accept) | Default-off (`M=2..12` unblocked) | `ad1fda6` |
| **Qwen4-35B-A3B-UD-Q4_K_XL** | Opt-In Spec Verify (`VEGAJET_MTP_K=2`, `VEGAJET_SPEC_CASCADE=1`) | **52.0 tok/s** | 19.24 ms/tok | **2/2** identical (`0.28` mean accept) | Default-off (`M=2..12` unblocked) | `ad1fda6` |
| **Flint Q8_0** | Raw `M=1` Decode (cross-architecture) | **73.1 tok/s** | 13.69 ms/tok | verified | ~100% Rank 1 HBM2 saturation (`vj_vm_gemm.hip`) | `ad1fda6` |

> **Default Policy:** Keep `VEGAJET_MTP_K=0` and `VEGAJET_EQ2_MOE_UNION=0` default-off until verify super-kernel fusion eliminates the `2.4×` verify step overhead.

## Offline Gates (`2026-12-08`)

- **EQ1/EQ3 ISA Gate (`tools/check_eq1_eq3_gates.sh`):** `PASS (13/13 kernels)`
- **`vj_vm_verify_straight_w4.hsaco` (5 kernels incl. `vj_vm_ple_verify_straight`):** `max VGPR=63`, `0` SGPR spills, `0 B` private spill, `max .text=24,140 B < 24,576 B`, `lds_dword=0`
- **`vj_vm_verify_straight.hsaco` (5 kernels incl. `vj_vm_ple_verify_straight`):** `max VGPR=56`, `0` SGPR spills, `0 B` private spill, `max .text=23,796 B < 24,576 B`, `lds_dword=0`
- **`vj_vm_straight.hsaco` (lean):** `max VGPR=63`, `0` SGPR spills, `0 B` private spill, `.text=23,148 B`, `lds_dword=0`
- **`vj_vm_verify.hsaco` (`M=2..12`):** `max VGPR=64`, `0` SGPR spills, `0 B` private spill, `.text=22,656 B`, `lds_dword=0`
- **`vj_moe_eq2.hsaco`:** `max VGPR=63`, `0` SGPR spills, `0 B` private spill, `.text=7,404 B`, `lds_dword=0`
- **`vj_prefill_w4a8.hsaco` / `vj_prefill_seq.hsaco`:** `max VGPR=63 / 54`, `0` SGPR spills, `0 B` private spill, `.text=3,064 / 6,700 B`, `lds_dword=0`
- **CPU `-Werror` `ctest`:** `332/336` passed (4 pre-existing unrelated failures: `test_cli_reference`, `test_interp_dense_qwen3`, `test_interp_qwen4exp_e2e`, `test_universal_e2e`)
- **Privacy Audit (`tools/privacy_audit.sh`):** `PASS (rc=0)`

See [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md) for the complete chronological record of all changes, measured outcomes, bug fixes, and reverted/ruled-out experiments across `feat/universal-engine`.
