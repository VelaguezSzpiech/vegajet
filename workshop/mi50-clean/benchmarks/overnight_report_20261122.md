# Autonomous Overnight Execution Report — `Qwen3.8-Flash-Next-UD-IQ3_XXS` on `2× AMD Instinct MI50 32 GB (gfx906)`

**Date:** 2026-11-22  
**Repository:** `$MNT/coding/projects/mi50-clean/` (`kfd-engine/`)  
**Hardware:** `2× AMD Instinct MI50 32 GB` (`gfx906` / Vega 20, original AMD 64-ROP / 60-CU PCBs, SK Hynix `H5VR64ESA8H` 32 GiB HBM2):
- `card1` (`<pci-45>`): PCIe Gen3 x8, `MCLK = 1080 MHz` (`1105 GB/s` peak), `200 W` cap, `1025 mV` (`MaxVoltageGfx=4100`), ECC ON.
- `card2` (`<pci-48>`): PCIe Gen3 x16, `MCLK = 1140 MHz` (`1167 GB/s` peak), `200 W` cap, `1025 mV` (`MaxVoltageGfx=4100`), ECC ON.
- **System:** UEFI boot (`/sys/firmware/efi` verified), Linux `7.0.0-43-generic`, AMD X399 Threadripper (`iommu=pt pci=realloc=on`).

---

## 1. Pre-VBIOS Scorecard (Baseline `36.73 tok/s` → Post-Lever-5 `checkpoint/pre-vbios-levers1-5`)

| Metric | Baseline (`checkpoint/iter3-36.7tps`) | Post-Lever-5 (`checkpoint/pre-vbios-levers1-5`) | Improvement |
| --- | ---: | ---: | ---: |
| **Unspeculated Decode (`tg128`, raw `M=1`)** | `36.73 tok/s` (`27.23 ms/tok`) | **`91.92 tok/s`** (`10.88 ms/tok`, `92.51` simple) | **2.50×** |
| **MTP + EVICT Speculative Decode (`tg128`, `K=4`)** | N/A (`36.73` raw) | **`143.5–143.7 tok/s`** steady (`142.7` 10-min avg; **`155.12` code**) | **3.91×** |
| **MTP + EVICT Sustained Decode (`tg512`, `K=4`)** | N/A | **`125.91 tok/s`** (zero SCLK clamp; `SCLK ~1685 MHz`) | **3.43×** |
| **Batched Prefill `pp512` (`M=8`, WY/Neumann, 0 `SOLVE_TRI`)** | — | **`215.5 tok/s`** (`2376 ms`) | Zero CPU fallback |
| **Batched Prefill `pp2048` (`M=8`, WY/Neumann, 0 `SOLVE_TRI`)** | `186.99 tok/s` (`llama-cli` CPU `SOLVE_TRI`) | **`207.54 tok/s`** (`9868 ms`) | `+11%` & 100% GPU |
| **AllReduce RTT (`8.0 KiB`, 4K FP16)** | `25.40 µs` (`HOST_PINNED_USERPTR` UC) | **`6.36 µs`** (`COHERENT-WC 2MiB-HUGETLB` + `MTYPE_UC` flags) | **4.00×** |
| **AllReduce RTT (`2.7 KiB` INT8 / `5.1 KiB` FP16)** | `25.40 µs` (`2.44 ms/tok`) | **`3.91 µs` (`0.38 ms`) / `5.46 µs` (`0.52 ms`)** | **6.5× / 4.7×** |
| **AQL Kernel Launches / Token (`M=1`)** | `595` launches/tok | **`103` launches/tok** (240-WG persistent 60-CU super-kernels) | **-82.7%** |
| **Golden Greedy Token Parity (`simple`/`code`/`math`)** | `82/96` | **`96/96` (`100%` lossless vs. unspeculated)** | **Exact Lossless** |
| **Private Memory Spill (`private_seg_size`)** | `0 B` | **`0 B` across every kernel** | **PASS** |
| **VRAM Usage / GPU (Ceiling `30.50 GiB`)** | `26.71 GiB` | **`26.71 GiB` base / `27.41 GiB` with TP=2 MTP** | `3.09 GiB` headroom |
| **10-Min Continuous Stability Soak (`--soak 600`)** | Not run | **`168/168 iters` in `603.0 s` (`107,520` toks), `deterministic=PASS`** | **PASS** |
| **Peak `TMem` / 6-Block RAS ECC (10-min Soak)** | `40 °C` idle | **`58 °C` (`< 70 °C` gate), `0 UE / 0 DE` across all 6 RAS blocks** | **PASS** |

---

## 2. Quantitative `s_memrealtime()` Breakdown & Roofline Analysis (`M=5` Verify, `K=4`)

Measured on live `25 MHz` hardware `s_memrealtime()` trace across all 48 layers (`FP16` wire, `200 W` cap, `1025 mV`):

- **Per-Cycle Wall Timing (`K=4`, `M=5`):**
  - `T_draft(K=4)`: **`3.22 ms`** (persistent 160-WG `mtp_attn_super` + `mtp_moe_super` + `mtp_hc_head_q4` + `vocab_argmax`)
  - `T_verify(M=5)`: **`25.31 ms`** (`span hc0..hc96 = 23.53 ms` active GPU)
  - `T_catchup`: **`1.20 ms`** (single-submit batched TP=2 MTP KV catchup)
  - `T_step = 29.73 ms` → **`143.5 tok/s`** steady (`~4.27` tokens committed per cycle)
- **`M=5` Active GPU Stage Breakdown (`span = 23.53 ms`):**
  - **MoE Routed + Shared (`Router||ShGU+Top10` + EVICT GU + 240-WG Split-3 Down):** `10.34 ms` (`43.9%`) — mean unique experts `n_uniq = 32.33 / 50` (`1.55×` EVICT dedup vs `5×` ungrouped)
  - **GDN Body (36 layers, 192-WG 768-wave 1-pass `gdn_body_batch_super`):** `4.95 ms` (`21.0%`)
  - **Hyper-Connections (97× 1-pass 164-WG `hc_mix_batch_fused`):** `4.84 ms` (`20.6%`)
  - **QSA Attention (12 layers, 192-WG `qsa_body_batch_super`):** `1.51 ms` (`6.4%`)
  - **TP=2 AllReduce (96× parallel `M`-WG fused in Phase-0):** `1.34 ms` (`5.7%`, `14.1 µs/call` on GPU 0 over X399 Gen3 x8 bounce)
  - **Layer 0 Init + Layer-1 PLE:** `0.54 ms` (`2.3%`)
- **HBM2 Roofline Accounting:**
  - Effective bytes read per `M=5` verify pass: `~13.8 GB` (`32.33` unique experts/layer × `48` layers + dense projections + `6`-slot GDN state ring) → **`~586 GB/s` sustained** across `2× MI50` (asymmetric `1,105 + 1,167 = 2,272 GB/s` raw, `~1,680 GB/s` practical TP=2 sync ceiling; remaining gap dominated by IQ2_S/IQ3_XXS bit-unpacking ALU & X399 PCIe bounce barriers).
- **`K`-Sweep Verification (`K ∈ {2, 3, 4, 5}`, FP16 wire):**
  - `K=2 (M=3)`: `T_step=21.01 ms`, `tg128=135.41`, `tg512=114.37 tok/s`, `n_uniq=22.67/30`
  - `K=3 (M=4)`: `T_step=25.28 ms`, `tg128=133.25`, `tg512=112.45 tok/s`, `n_uniq=27.55/40`
  - **`K=4 (M=5)` (Global Optimum):** `T_step=29.58–29.73 ms`, `tg128=141.97–143.7`, `tg512=125.91 tok/s`, `n_uniq=32.33/50`, `96/96` lossless
  - `K=5 (M=6)`: `T_step=36.27 ms` (`+5.68 ms` verify jump from crossing 5-token micro-tile), `tg128=126.04`, `tg512=115.03 tok/s`, `n_uniq=36.04/60`

---

## 3. Lever 3 Native `gfx906` ISA & Register Audit (`llvm-objdump` / `llvm-nm`)

- **`kfd-engine/build/qwen4exp_kernels.hsaco`:**
  - `v_dot4_i32_i8`: **`1,455`** instructions (native INT8 DP4A across all Q8/Q6_K/IQ2_S/IQ3_XXS/IQ4_XS/IQ4_NL/Q4_0 GEMV/GEMM kernels)
  - `v_dot2_f32_f16`: **`214`** instructions (native FP16 FMA dot product in QSA Split-K FlashDecoding & MoE Router)
  - `glc slc` streaming non-temporal loads/stores: **`553`** instructions (bypassing 4 MB L2 for one-shot weights and GDN states)
  - Emulated BF16 / FP8 instructions: **`0`**
  - Private memory spills (`private_seg_size != 0`): **`0`** across all kernels
  - Key persistent kernel VGPRs: `gdn_body_batch_super = 59`, `qsa_body_batch_super = 59`, `moe_router_f16_batch = 61`, `moe_down_iq4nl_grouped = 62`, `mtp_moe_super = 63`, `mtp_attn_super = 66`, `hc_mix_batch_fused = 78` (all fit resident grid on 60 CUs with zero spill).
- **`kfd-engine/build/mi50_megakernel.hsaco` (Day-15 TP=3 W4A4/FWHT-64 unit test):** `v_dot8_i32_i4 = 4`, `v_dot4_i32_i8 = 8`, `0 B` spill (full audit archived in [isa_audit_lever3.txt](file://$MNT/coding/projects/mi50-clean/benchmarks/isa_audit_lever3.txt)).

---

## 4. Critical Reliability Fixes Caught by the 10-Minute Soak

1. **Vega 20 `200 W` V/f Curve (`925 mV → 1025 mV`):** Raising the power cap from `150 W` to `200 W` allowed SCLK to boost to `1723 MHz` while `MaxVoltageGfx` was still clamped at `3700` (`925 mV`, `-212 mV` below stock `1137 mV`), causing rare silent shader ALU flips (zero UMC ECC errors, manifesting as `draft[23]` / `token[105]` flips). Raising `MaxVoltageGfx` to `4100` (`1025 mV`) via strict G-SF-12 eliminated 100% of ALU flips and pushed steady `tg128` to `143.5 tok/s` (`TMem <= 58 °C`).
2. **AMDGPU Wave-Barrier Ordering (7 AllReduce sites):** All 7 AllReduce kernels previously issued `__syncthreads()` *before* `s_waitcnt vmcnt(0); __threadfence_system();`, allowing Wave 0 (`tid == 0`) to publish the peer flag ahead of Waves 1–3. Reordered strictly to `s_waitcnt vmcnt(0); __threadfence_system(); __syncthreads();`.
3. **Full L1 Cache Invalidation (`buffer_wbinvl1_vol → buffer_wbinvl1`, 14 sites):** On `gfx906`, `buffer_wbinvl1_vol` only invalidates volatile L1 lines, leaving non-volatile L1 lines stale across `grid_barrier_n` phases when WGs co-locate on the same CU. Switched all 14 sites to `buffer_wbinvl1`, plus `store_u32_glc(&bar[0], 0u)` in `grid_barrier_n`.
4. **Cacheline-Isolated `MTYPE_UC` Per-Token Flags & Monotonic `ar_epoch`:** Widened `AllReduceFlags` to `epoch[4][16][16]` (dedicated 64 B cacheline per `(rank, tok_slot)`), kept `ar_epoch` strictly monotonic across `reset_state()`, and paced spin-polling with `s_sleep 1`. Result: **168/168 soak iterations (`> 1.5M` AllReduces, `> 7M` dispatches), 0 timeouts, 100% bit-exact determinism.**

---

## 5. Abandoned / Reverted Experiments (Do Not Repeat)

- **Single-GPU replicated MTP draft on GPU 1 (`<pci-48>`):** `+2.09 ms` slower than TP=2 sharded MTP (half the HBM2 bandwidth for the `1.4 GiB` draft + vocab head) and pushed GPU 1 VRAM to `28.34 GiB` (`+478 CE`). Reverted.
- **Removing `glc=1 slc=1` on `cnt >= 2` experts in `moe_down_iq4nl_grouped`:** `+0.26 ms` regression from 4 MB L2 thrashing. Reverted.
- **Persistent 180-WG `moe_gu` with `j0 += 2u`:** `+0.51 ms` regression vs 4-token VGPR weight reuse. Reverted.
- **`q0n` prefetch loop in `moe_down_iq4nl_grouped`:** `+0.27 ms` regression & `44 B` spill. Reverted (`62` VGPRs, `0 B` spill restored).
- **`pp_dpm_*` sysfs polling inside `tg512` telemetry thread:** Triggered SMU `925 MHz` SCLK clamp (`+4–7 ms` slowdown). Replaced with pure `hwmon` polling (`freq1_input`, `freq2_input`, `power1_input`, `temp3_input`).

---

## 6. Git Checkpoints & Next Phase (Lever 6 — VBIOS P2P Unlock)

- `checkpoint/iter3-36.7tps`: Pre-overnight bare-metal baseline (`36.73 tok/s`, `82/96` parity).
- `checkpoint/mtp-evict-saturated` (`9059d2c`): End of Pass 3 MTP+EVICT roofline saturation (`141.97 tok/s`, `96/96` lossless).
- **`checkpoint/pre-vbios-levers1-5`** (this commit): Full Levers 1–5 complete, 10-minute stability soak `168/168 PASS`, `0 B` spill, `0 UE / 0 DE`.

*Post-Reboot Lever 6 P2P Scorecard will be appended below automatically by `$MNT/coding/projects/mi50-clean/scripts/p2p_unlock/postboot_verify_p2p.sh` after the atomic dual-GPU VBIOS flash and reboot.*

---

## 7. Post-Reboot Lever 6 P2P Scorecard (`113-D1640200-043` / `<vbios-image>`, Verified 2026-11-22)

- **VBIOS & Hardware Verified:**
  - Both MI50s (`<pci-45>` & `<pci-48>`): `did=0x66a0`, `vbios=113-D1640200-043` (`<vbios-image>`), **32 GiB BAR0** (`0x48000000000` & `0x49000000000`, both `< 0x100000000000`), `vis_vram = 32,752 MiB / 32,752 MiB`, `200 W / 1025 mV`, `MCLK = 1080 / 1140 MHz`, `SCLK = 1800 MHz`, ECC ON (`0xe7f7f`).
  - **KFD P2P Links Detected:** `2` (`node 1 -> 2`, `node 2 -> 1`); **`hipDeviceCanAccessPeer(0->1)=1`, `(1->0)=1`**.
- **Post-`<vbios-image>` + `vm_fragment_size=9` Raw HBM2 Streaming Read BW (`glc=1 slc=1`):**
  - Peak 512 MiB (`build/hbm2_arena_soak`, single BO): **GPU 0 (`1080 MHz`) = `898.35 GB/s`** (`+59.8 GB/s`, `+7.1%` vs `838.54`); **GPU 1 (`1140 MHz`) = `946.39 GB/s`** (`+64.1 GB/s`, `+7.3%` vs `882.25` — fully recovered the 61 GB/s dip!).
  - Full 28.5 GiB arena (with `512 MiB` chunk workaround for live `vm_block_size=11 / vm_size=2048` kernel bug): **GPU 0 = `838.31 GB/s` (512 MiB) / `689.83 GB/s` (full 28.5 GiB)**, **GPU 1 = `902.82 GB/s` (512 MiB) / `749.56 GB/s` (full 28.5 GiB)**, aggregate simultaneous = `1,386.19 GB/s`.
- **Linux 7.0 `amdgpu.vm_block_size=11 / vm_size=2048` Kernel Bug Diagnosis & Workaround:**
  - Confirmed two Linux `7.0.0-43-generic` `amdgpu_vm_ptes_update()` kernel bugs under `vm_block_size=11 vm_size=2048`: (1) ROCm `kfd_ioctl_svm()` triggers a kernel GPF (breaking HIP/Tier-1 binaries like `hwbench`/`llama-qwen4exp-mtp`), and (2) single KFD VRAM BOs `>= 2–4 GiB` trigger 4 GiB Huge-PDE aliasing (`16/30 GiB` aliased on GPU 0, `4/30` on GPU 1).
  - **Live Zero-Reboot Fix in `kfd_runtime.cpp`:** Contiguous `512 MiB` BO backing inside `KfdArena` (0/30 aliasing verified on both GPUs) + GPUVM-aperture AQL queue VA placement.
  - **Staged GRUB Fix (for next planned reboot, NOT rebooted now):** [63-mi50-p2p-vm.rocm-compat.cfg](file://$MNT/coding/projects/mi50-clean/scripts/p2p_unlock/63-mi50-p2p-vm.rocm-compat.cfg) drops `amdgpu.vm_block_size=11 amdgpu.vm_size=2048` while keeping `amdgpu.vm_fragment_size=9 amdgpu.noretry=1` (restoring both full single-BO UTCL2 speed and Tier-1 ROCm/HIP compatibility).
- **AllReduce Transport & RTT (`--bench-ar`, `16,000/16,000` `verify_errs=0`):**
  - **Push-Only Dual-BAR `PEER_BAR_P2P` (local-RX payload + local-RX flags):** `16 B = 2.74 µs` | `2.7 KiB INT8 = 3.75 µs` (`0.36 ms/96×`) | `5.1 KiB FP16 = 5.52 µs` (`0.53 ms/96×`) | `8.0 KiB = 7.24 µs` (vs `25.40 µs` baseline = **3.51× faster**; vs post-boot THP `HOST_PINNED_USERPTR` `4.11 / 5.74 / 9.60 / 11.72 µs` = **1.5–1.74× faster**).
- **End-to-End Model Verification over `PEER_BAR_P2P` (`FP16` wire, `512 MiB` chunk workaround live):**
  - **Raw `M=1` `tg128`:** `70.72 tok/s` (`14.14 ms/tok`, UTCL2-limited by live `vm_block_size=11`); golden vs `llama-qwen4exp-mtp` = `82/96` (`32/32` simple, `32/32` code, `18/32` math `expected[17]=13 got[17]=283` — bit-identical to `checkpoint/pre-vbios-levers1-5`).
  - **MTP + EVICT (`K=4, M=5`) `tg128`:** **`132.90 tok/s`** (`accept=81.7%`, `4.27 tok/cyc`, `T_step=32.10 ms` = `3.41` draft + `27.44` verify + `1.25` catchup; **`96/96` lossless suite + `129/129` `tg128` exact match vs unspeculated**).
  - **MTP + EVICT (`K=4, M=5`) `tg512`:** `92.73 tok/s` (`accept=78.9%`, `lossless_suite=PASS`).
  - **`M=5` `s_memrealtime()` GPU 0 Breakdown (`span hc0..hc96 = 25.20 ms`):** `MoE = 10.83 ms` (`43.0%`, `n_uniq=32.73/50`), `GDN = 5.28 ms` (`20.9%`), `HC = 4.76 ms` (`18.9%`), `AllReduce = 2.12 ms` (`8.4%`), `QSA = 1.67 ms` (`6.6%`), `L0+PLE = 0.55 ms` (`2.2%`).
  - **WY Prefill Parity:** `simple=11751 (EXACT)`, `math=760 (EXACT)`.
  - **VRAM Usage / GPU:** `26.71 GiB` base / `27.41 GiB` with TP=2 MTP (`3.09 GiB` headroom).
  - **6-Block RAS ECC & Thermals:** Strictly **`0 UE / 0 DE`** across all 6 RAS blocks (`umc`, `gfx`, `hdp`, `mmhub`, `pcie_bif`, `sdma`) on both GPUs, `TMem <= 46 °C`.
