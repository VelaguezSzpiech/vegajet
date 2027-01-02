# VegaJet Adaptive Bare-Metal Engine — Complete Verification & Upgrade Scorecard

**Hardware:** `2× AMD Instinct MI50 32 GB` (`gfx906`, `<vbios-image>` `113-D1640200-043`, `did=0x66a0`, 32 GiB BAR0 `< 0x100000000000`, `PEER_BAR_P2P`, `<pci-45>` @ `1080 MHz` + `<pci-48>` @ `1140 MHz`, persisted zero-CE HBM2 straps `--REF 15000 --RFC 280`, `200 W / 1025 mV` N=2 cap, DPM `high`)
**Kernel / Toolchain:** Clean Linux `7.0.0-43-generic` (`amdgpu.vm_fragment_size=9` only) | Rootless TheRock `7.12` (`$MNT/coding/opt/therock-7.12`)
**Reference Workload:** `Qwen3.8-Flash-Next-UD-IQ3_XXS` (48L TP=2: 36 GDN + 12 QSA, 512 routed + 1 shared MoE) + optional `Q4_0` MTP draft (`mtp-Qwen3.8-Flash-Next-Q4_0.gguf`)
**Note on Boot PCIe Link:** This boot trained PCIe at Gen1 (`2.5 GT/s`, `--bench-ar` `3.64/5.55/7.26 µs` vs Gen3 `2.58/3.10/3.54 µs`), adding ~0.44 ms/tok to 96× P2P AR; Gen3 boot numbers are noted alongside current-boot A/B numbers.

---

## 1. End-to-End Commit History & Milestone Scorecard (Phases 1–5 + Priorities 1–7)

| Milestone | Commit | Headline Achievement | Measured Silicon Result | Safety / Guardrail Status |
| :--- | :---: | :--- | :--- | :--- |
| **Phase 1** | `4b653cb` | Clean-kernel `M=1` baseline + Dual-BAR `PEER_BAR_P2P` + `queue_active` fix | `98.31 tok/s` raw `M=1` (@ Gen3), `2.58 µs` INT8 AR, `1,452 GB/s` 28.5 GiB soak | `0 B` spill, `ZERO_KERNEL_FAULTS`, `0 UE / 0 DE` |
| **Phase 2** | `4366300` | Universal `vegajet::quant` repacker (`VJ_Q8_DP4A`, `VJ_Q4_DOT8`, `VJ_IQ_PACKED`) | `Q2_0 -> VJ_Q4_DOT8` `3.39×` faster (`0.149 -> 0.044 ms/tok`), `98.64` raw / `151.42` MTP (@ Gen3) | `96/96` + `129/129` lossless, `0 B` spill |
| **Phase 3** | `d5748fe` | `M=64` batched prefill + fused WY/Neumann GDN super-kernel (`0 SOLVE_TRI`) | `pp512 = 606.89 tok/s` (`int8` wire), `pp2048 = 529.40 tok/s`, MoE GU `4.6×` faster (`88.9 -> 19.3 ms`) | `63` VGPRs, `0 B` spill, `27.13 / 30.50 GiB/GPU` |
| **Phase 4** | `3519fef` | Boundary-aligned persistent super-kernels (`<18 KB` `.text`, `<=64` VGPRs) | `+2.77 tok/s` same-boot raw `M=1`, `-48` barriers/tok (`Top10` overlapped behind `ShGU`), `GDN` `-5.2%` | `15.8–17.3 KB` `.text`, `<=64` VGPRs, `0 B` spill |
| **Phase 5** | `b4c67d2` | Zero-CE `amdmemtweak` HBM2 strap sweep & boot persistence (`--REF 15000 --RFC 280`) | `1,430.64 GB/s` soak, `pp512 = 607.77`, `pp2048 = 565.30`, `tg512 = 135.55 tok/s` (`+41.7%`) | `0` CE delta across soak + `tg512`, `TMem <= 48°C` |
| **Priority 1** | `a8487b0` | Roofline 0/1 VRAM Knapsack (`I* = 5.01 inst/B`) + Vega 20 TCC L2 Anti-Camping | `16/16` TCC channels across `K ∈ {1536..8192}`, rejects 283 neg-ROI upgrades, `8/8` GPU quant PASS | `26` VGPRs, `0 B` spill, `vegajet doctor --bench` PASS |
| **Priority 2** | `cb5e698` | AMDGPU MessagePack ELF Introspection + Auto 2D Split-K + WaveTune Cache | Hard runtime `private_seg_size == 0` assert, skinny GEMV CU eff `93.3%–100.0%`, `5/5` bit-exact Split-K | `22` VGPRs (10 w/SIMD), `0 B` spill, zero FP atomics |
| **Priority 3** | `e0e7753` | Model-Free `SuffixDecoding` (`0 B` VRAM) + Online Adaptive MoE Governor | Live 2× MI50 `repetitive_code`: **`144.12 tok/s` (`1.58×` vs `91.32` raw, `96/96 EXACT`)**; low-α `K*->0` (`90.21`) | `0.60 µs` draft latency, `0 B` VRAM, `first_diff=-1` |
| **Priority 4** | `aa07905` | BW-Proportional Asymmetric TP (`b=32` largest-remainder) + GQA/MLA + Collective Router | Live 2× MI50 (`798.1 / 829.2 GB/s`): **`1571.8 -> 1653.7 GB/s (+5.21%)`**, `verify_errs=0`, LSE err `2.38e-7` | `0 UE / 0 DE / 0 CE delta` |
| **Priority 5** | `7397799` | Minima-KV Mixed-Format Paged KV Controller (`Q8_0`/`Q4_0`/`TQ3_3P5`) + Split-KV FlashDecoding | Auto-bypass on hybrid Qwen3.8 (`816 MiB <= 3.37 GiB`); Llama-70B `1.56–1.69×`; GPU Flash `min_cos=0.9919`, `4/4` needles | `VGPR=30 (<=48)`, `glc=1 slc=1`, `0 B` spill |
| **Priority 6** | `e4f1cf2` | Universal `ReplaySSM` State Manager (`Mamba2`/`GDN`/`KDA`) + WY/Neumann Prefill | `16.7×` HBM2 state write reduction (`L=16`), `O(1)` spec commit/rollback, GPU WY & Replay err `<= 2.3e-7` | `32/39` VGPRs, `0 SOLVE_TRI`, `0` non-flush writes |
| **Priority 7** | `0fe3a7a` | Declarative Micro-IR + Fusion `PassManager` + Persistent Bytecode VM | 48L IR `432 -> 156` ops (`2.77×`), `50.4×` workspace packing (`30.5 KiB`), GPU 1-AQL-dispatch VM `cos=0.999892` | `.text = 4.19 KB (<< 24 KB)`, `53` VGPRs, `0 B` spill |

---

## 2. Final End-to-End Verification Gate Summary (Post-Priority 7)

### 2.1 All-HSACO `0 B` Spill & SQC L1I Audit
Every compiled `.hsaco` target passed both compile-time `llvm-objdump` inspection and runtime AMDGPU MessagePack ELF verification with **strictly `0 B` private register spill**:

| Binary | `.text` Size | Max VGPRs | Private Spill | Status |
| :--- | ---: | ---: | ---: | :---: |
| `build/mi50_megakernel.hsaco` | `9,224 B` (`0x2408`) | `<= 48` | `0 B` | **PASS** |
| `build/qwen4exp_kernels.hsaco` | `502,832 B` (`15.8–17.3 KB`/super-kernel) | `<= 64` | `0 B` | **PASS** |
| `build/vj_quant_ops.hsaco` | `25,536 B` (`0x63c0`) | `<= 32` | `0 B` | **PASS** |
| `build/vj_kv_flash_ops.hsaco` | `4,000 B` (`0x0fa0`) | `30` | `0 B` | **PASS** |
| `build/vj_ssm_neumann_ops.hsaco` | `5,332 B` (`0x14d4`) | `39` | `0 B` | **PASS** |
| `build/vegajet_megakernel_vm.hsaco` | `4,292 B` (`0x10c4`) | `53` | `0 B` | **PASS** |

### 2.2 Live `Qwen3.8-Flash-Next-UD-IQ3_XXS` End-to-End Metrics (2× MI50, Clean Kernel, Current Boot)
- **Roofline Knapsack Active:** `I* = 5.01 inst/B`, `30.50 GiB/GPU` ceiling -> `3 VJ_Q8_DP4A | 3 VJ_Q4_DOT8 | 283 VJ_IQ_PACKED | rej_neg = 283` (`27.13 / 30.50 GiB/GPU` base, `27.82 / 30.50 GiB/GPU` with MTP -> `2.68 GiB/GPU` free headroom).
- **Raw `M=1` Decode (`--suite --profile --ar-wire fp16`):** **`91.33 tok/s`** (`10.95 ms/tok`, `103` dispatches/tok, `473.1 GB/s` effective HBM2, `simple 32/32`, `code 32/32`, `math[17] deterministic_rerun=EXACT`; `98.64–101.14 tok/s` on Gen3 boot).
- **Batched Prefill (`pp512`, `M=64`, `--ar-wire int8`, `WY_GDN=ON`, `0 SOLVE_TRI`):** **`609.54 tok/s`** (`839.98 ms`, `next_tok = 314`, `Pwr max = 184 W`, `TMem max = 41°C`).
- **Model-Free `SuffixDecoding` (`--bench-suffix`, `0 B` VRAM, NO `--mtp`):** **`144.12 tok/s`** (`1.58×` vs raw `M=1`, `96/96 lossless=EXACT first_diff=-1`), low-alpha prompt safely drops to `K* = 0` (`90.21 tok/s`, zero MoE slowdown).
- **Milestone `--mtp` Gate (`draft_k=4`):** **`tg128 = 139.78 tok/s`** (`146.54 tok/s` code, `accept = 81.7%`, `4.27 tok/cyc`, **`lossless = 96/96` + `129/129 first_diff=-1`**), `WY-PREFILL PARITY: simple=EXACT | math=EXACT`, `Pwr max = 187 W`, `TMem max = 47°C`.
- **Hardware Health & RAS ECC:** `0 UE / 0 DE / 0 CE delta` across all 6 RAS blocks (`umc`, `gfx`, `hdp`, `mmhub`, `pcie_bif`, `sdma`) on both GPUs (`TMem <= 47°C`, `PwrCap = 200 W`, **`ZERO_KERNEL_FAULTS`**).

---

## 3. Clean Module Inventory (Ready for Direct Lift into `$MNT/coding/projects/vegajet/`)

| Subsystem | Header / Source / Kernel | Unit & Live GPU Test |
| :--- | :--- | :--- |
| **Roofline Knapsack & TCC Anti-Camping** | `include/quant_repacker.hpp`, `src/quant_repacker.cpp`, `kernels/vj_quant_ops.hiph` | `tests/test_quant_repacker.cpp`, `tests/test_vj_quant_gpu.cpp` |
| **MessagePack ELF & 2D Split-K Planner** | `include/kfd_runtime.hpp`, `src/kfd_runtime.cpp`, `include/grid_planner.hpp`, `src/grid_planner.cpp` | `tests/test_grid_planner.cpp` |
| **SuffixDecoding & Adaptive MoE Governor** | `include/spec_engine.hpp`, `src/spec_engine.cpp` | `tests/test_spec_engine.cpp`, `qwen4exp_runner --bench-suffix` |
| **BW-Proportional Asymmetric TP & Collectives** | `include/asymmetric_tp.hpp`, `src/asymmetric_tp.cpp` | `tests/test_asymmetric_tp.cpp` |
| **Minima-KV Controller & Mixed FlashDecoding** | `include/kv_controller.hpp`, `src/kv_controller.cpp`, `kernels/vj_kv_flash_ops.hiph` | `tests/test_kv_controller.cpp` |
| **Universal `ReplaySSM` & WY/Neumann Prefill** | `include/ssm_state.hpp`, `src/ssm_state.cpp`, `kernels/vj_ssm_neumann_ops.hiph` | `tests/test_ssm_state.cpp` |
| **Micro-IR, Fusion `PassManager` & Bytecode VM** | `include/graph_compiler.hpp`, `src/graph_compiler.cpp`, `kernels/vegajet_megakernel_vm.hip` | `tests/test_graph_compiler.cpp` |
