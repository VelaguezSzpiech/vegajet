# Post-V420 Bare-Metal `/dev/kfd` Engine Upgrade Report (Phases 1–5)

**Hardware:** 2× AMD Instinct MI50 32 GB (`gfx906`, `<vbios-image>` `113-D1640200-043`, `did=0x66a0`, 32 GiB BAR0, `PEER_BAR_P2P`, Hynix HBM2 `1080/1140 MHz`, `200 W / 1025 mV` N=2 lock)
**Kernel:** Linux 7.0.0-43-generic (`amdgpu.vm_fragment_size=9` only — removed `vm_block_size=11`, `vm_size=2048`, `noretry=1`)
**Model:** `Qwen3.8-Flash-Next-UD-IQ3_XXS` (48L TP=2, 36 GDN + 12 QSA, 512 routed + 1 shared MoE) + optional `Q4_0` MTP draft (`blk.48`)
**Safety Invariants (all phases):** `512 MiB` BO arena chunks, `4 MiB` upload/download cap, `mlock()` + `2 MiB` VA isolation, `0 B` private spill (`private_seg_size == 0`) on all `.hsaco` targets, ECC ON, `0 UE / 0 DE` across all 6 RAS blocks, `TMem <= 48°C`, `Pwr <= 193 W`, `ZERO_KERNEL_FAULTS`.

---

## Phase-by-Phase Verified Scorecard

| Phase | Commit | Key Engineering Deliverables | Raw `M=1` `tg128` | `--mtp` `tg128` / `tg512` | `pp512` / `pp2048` | Base / MTP VRAM (GiB/GPU) | Parity & Gates |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Phase 1** | `4b653cb` | Clean kernel (`vm_fragment_size=9`), `queue_active` KFD fix (`ZERO_KERNEL_FAULTS`), deterministic 4-WG `hc_inject`, Push-Only Dual-BAR `PEER_BAR_P2P` AR (`2.58 µs` INT8 @ Gen3), 103-dispatch `s_memrealtime()` profile (`1,452 GB/s` 28.5 GiB soak) | **98.31 tok/s** (`10.17 ms/tok`) | — | `~215 tok/s` (M=8 baseline) | `26.71 / —` | `82/96` golden (`32/32` simple, `32/32` code, `18/32` math tiebreak `EXACT`), `0 B` spill, `0 UE/DE` |
| **Phase 2** | `4366300` | Universal `vegajet::quant` repacker: lossless `Q2_0 -> VJ_Q4_DOT8` 8-row swizzled MoE Down (`blk.{8,10,13}`, `3.39×` faster: `0.149 -> 0.044 ms/tok`), `output.weight` `Q6_K -> VJ_Q8_DP4A` (`vj_vocab_q8_dp4a_argmax[_batch]`) | **98.64 tok/s** (`10.14 ms/tok`) | **151.42 / 101.23 tok/s** | `~220 tok/s` | `27.11 / 27.81` | `96/96` + `129/129` MTP lossless, WY-prefill `EXACT`, `0 B` spill (112 kernels), `0 UE/DE` |
| **Phase 3** | `d5748fe` | `M=64` batched prefill (`vj_prefill_ops.hiph`): 1-fence M-WG `hc_ar_norm_prefill`, 192-WG 6-in-1 fused chunked WY/Neumann `gdn_wy_prefill_super` (`C=16`, `0 SOLVE_TRI`), FlashAttention-2 `qsa_gqa_attn_prefill`, 480-WG 16-tok LDS-staged `moe_gu_*_prefill` (`4.6×` faster: `88.88 -> 19.28 ms`), 240-WG Split-E `moe_down_*_prefill` | `88.85 tok/s`* (`11.25 ms/tok`) | — | **606.89 / 529.40 tok/s** (`566.17` FP16 wire) | `27.13 / —` (`3.37` free) | `next_tok=314` (`pp512`), `next_tok=9338` (`pp2048`), `test_quant_repacker` + `test_vj_quant_gpu` PASS, `0 B` spill |
| **Phase 4** | `3519fef` | Boundary-aligned persistent super-kernel optimization (`<18 KB` SQC L1I, `<=64` VGPRs): cacheline-isolated `grid_barrier_n` (`bar[0]`/`bar[16]`, `s_sleep 1`), HC Norm isolated cachelines + 4-burst `HC Down`, non-temporal `glc=1 slc=1` double-buffered `gdn_state` (`GDN Body 2.258 -> 2.140 ms`), overlapped 128th-WG `Top10` eliminating Barrier 5 (`-48` barriers/tok) | **91.62 tok/s*** (`10.92 ms/tok`, `+2.77 tok/s`) | **139.69 / 95.67 tok/s*** | `606.89 / 529.40 tok/s` | `27.13 / 27.82` | `96/96` + `129/129` MTP lossless, WY-prefill `EXACT`, `0 B` spill, `Pwr <= 188 W`, `TMem <= 48°C` |
| **Phase 5** | *(this commit)* | Incremental `amdmemtweak` Hynix sweep gated on 28.5 GiB soak + sustained `tg512` RAS ECC: aggressive `RC=35/RAS=22/RP=12/RCDRD=12/RFC=216` passed GPU 0 (`1080 MHz`, `0 CE`) but caused `+42 CE` on GPU 1 (`1140 MHz`) -> backed off & persisted uniform zero-CE **`--REF 15000 --RFC 280`** into `configs/mi50-autosetup.sh` & `/usr/local/sbin/mi50-autosetup.sh` | **91.82 tok/s*** (`101.14 tok/s` @ Gen3†) | **141.56 / 135.55 tok/s*** (`153.76` code) | **607.77 / 565.30 tok/s** | `27.13 / 27.82` | `96/96` + `129/129` MTP lossless, `tg512 PASS`, WY-prefill `EXACT`, **strictly `0` CE delta**, `0 UE / 0 DE`, `Pwr <= 193 W`, `TMem <= 48°C` |

*\*Note on PCIe Link Speed:* Phases 3–5 benchmarks ran on a boot where `<pci-40>` / `<pci-40>` trained at PCIe Gen1 (`2.5 GT/s`, `--bench-ar` `3.64 / 5.55 / 7.26 µs` vs Gen3 `2.58 / 3.10 / 3.54 µs`), adding ~0.44 ms/tok to 96× P2P AllReduce. On Gen3 (`8.0 GT/s`), `logs/phase5_sweep_ref.log` measured `--REF 15000` at **`101.14 tok/s` (`9.89 ms/tok`)** raw `M=1` even before Phase 4's `-0.33 ms/tok` super-kernel savings (`~104+ tok/s` projected on Gen3).

---

## Persisted HBM2 Timings (`configs/mi50-autosetup.sh` & `/usr/local/sbin/mi50-autosetup.sh`)
```bash
HYNIX_STRAPS=(--RC 38 --RP 13 --FAW 12 --RAS 25 --REF 15000 --RFC 280 --RTP 6 --RRDS 3 --RCDRD 13)
```
- Untouched safety registers: `RRDL=4`, `RRDS=3`, `FAW=12`, `FreqTableUclk/0=350`, `Tvr_memLimit=115`, `MaxVoltageGfx=4100` (`1025 mV`), `200 W` cap.
- `hbm2_arena_soak` (`28.5 GiB/GPU`, `512 MiB` chunks): `GPU[0] = 707.60 GB/s (840.90 GB/s 512M)`, `GPU[1] = 757.80 GB/s (910.39 GB/s 512M)`, Aggregate `1,430.64 GB/s`, `0` CE delta across full soak + `tg128` + `tg512`.
