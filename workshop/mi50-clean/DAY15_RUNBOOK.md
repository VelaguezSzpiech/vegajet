# Day-15 Plug-and-Play Runbook: Scaling `workstation` from `2× MI50` (64 GiB) → `3× MI50` (96 GiB)

- **Clean-Slate Workspace:** `$MNT/coding/projects/mi50-clean/` (self-contained; zero legacy service or path dependencies)
- **Host:** `workstation` — AMD Ryzen Threadripper 1920X (12C/24T, sTR4), Gigabyte `X399 AORUS PRO-CF` (BIOS `F3d`), 64 GiB DDR4 quad-channel (6/8 slots), Ubuntu 24.04.5 LTS, Linux `7.0.0-43-generic`.
- **Verified `N=2` MI50 Baseline:**
  - `card0` / `<pci-45>` (`1002:66a1`): **64-ROP PCB**, VBIOS `113-D1631711-100` (`016.004.000.064.016969`), **Hynix HBM2**, host link **Gen3 x8** (`40:01.3 ↔ <pci-43>`), ACS bridge `<pci-44>`, **per-BDF MCLK override `1080 MHz`** (eliminated `+100 UMC CE/run` seen at `1140 MHz` → verified `0 CE / 0 UE`).
  - `card2` / `<pci-48>` (`1002:66a1`): **64-ROP PCB**, VBIOS `113-D1631711-100` (`016.004.000.064.016969`), **Hynix HBM2**, host link **Gen3 x16** (`40:03.1 ↔ <pci-46>`), ACS bridge `<pci-47>`, **`1140 MHz` MCLK** (`0 CE / 0 UE`).
- **Verified `N=2` Baselines (Compare Against Day-15 `N=3`):**
  - **Tier 1 (`benchmarks/tier1_2x_baseline.json`):** `Ornith-122B-AD-D4` (`hy-v4-flash`: `pp2048 = 563.37 tok/s`, `tg128 = 40.28 tok/s`; `mx-llama-ruquant`: `pp2048 = 447.14 tok/s`, `tg128 = 41.35 tok/s`); `Qwen3.8-27B-UD-Q4_K_XL` (`pp2048 = 364.00 tok/s`, `tg128 = 27.44 tok/s`); peak `TMem = 59.0 °C`.
  - **Tier 2 (`benchmarks/tier2_2x_baseline.json`):** Bare-metal `/dev/kfd` HSA AQL flat `30.5 GiB/GPU` arena (`61.0 GiB` total), `decode_gemv_dp4a_persistent_tp2` (`26 VGPRs`, `0 B` spill), sustained HBM2 BW **`838.54 GB/s` (GPU0 @ 1080 MHz) / `882.25–943.66 GB/s` (GPU1 @ 1140 MHz)**, `HOST_PINNED_USERPTR` AllReduce RTT **`4.89 µs`** (16-elem barrier) / **`25.56 µs`** (4096 FP16 / 8 KiB), real GGUF `Qwen3.8-27B` `blk.0.ssm_out.weight` parity **`cos_sim = 0.9999967`**, **5/5 top-5 exact match**.
  - **Phase 4 Zero-ECC Deterministic Soak (`benchmarks/phase4_soak_tier1.json`, `benchmarks/phase4_soak_tier2.json`):** Both **PASS** — Tier 1 `5/5` bit-exact SHA-256 (`c98bc1dabe3769e8`, peak `TMem = 42.0 °C`, `0 CE / 0 UE` across all 6 RAS blocks), Tier 2 `10/10` bit-exact SHA-256 (`d8b5f92c5a7abd74`, peak `TMem = 37.0 °C`, `0 CE / 0 UE`).
- **Model Root & Toolchain:** `$AI_MODELS -> $MNT/ai-active/LocalAI/models`, rootless TheRock 7.12 at `$MNT/coding/opt/therock-7.12`.
- **Sole Hardware Tune Owner:** `mi50-autosetup.service` (legacy `mi50-power-cap`, `mi50-clock-lock`, `mi50-vrmem-fix` are disabled).

---

## Pre-Installation Hardware & PSU Safety Checklist (BEFORE Seating GPU #3)

1. **PSU & 8-Pin PCIe Cable Rails (CRITICAL):**
   - With `3× MI50 @ 150 W cap` (450 W sustained) + Threadripper 1920X (180 W TDP) + display GPU + drives, use **dedicated, non-daisy-chained 8-pin PCIe cables** on the 1000 W PSU and NEVER raise `MI50_POWER_CAP_W` above `150 W`.
2. **Cooling:** Verify direct blower airflow across GPU #3's passive heatsink (`vifted.service` + `mi50-guard.service` active; target `TMem < 70 °C`).
3. **UEFI BIOS (`X399 AORUS PRO` `F3d`):** Confirm **Above 4G Decoding = Enabled** so `pci=realloc=on` maps three 16 GiB BAR0 windows cleanly.

---

## Step 1: Boot & One-Command Hardware Validation (`N=3` Auto-Detection)

`mi50-autosetup.service` automatically detects `N=3`, enforces VBIOS parity (`exit 42` on mismatch), clears PCIe ACS (`0000`) on all ancestor bridges, applies UPP (`150 W` cap, `MaxVoltageGfx=3700` / 925 mV, `FreqTableUclk/{2,3}=1140 MHz`, keeping `FreqTableUclk/0=350` & `Tvr_memLimit=115` untouched), applies vendor-matched `amdmemtweak` straps (`hynix`: `--RC 38 --RP 13 --FAW 12 --RAS 25 --REF 7500 --RTP 6 --RRDS 3 --RCDRD 13`; `samsung`: `--REF 7500 --FAW 15 --RCDRD 13 --RP 13 --RRDS 3 --RC 38 --RAS 25`), verifies zero ECC errors, and emits `/run/mi50/topology.env` (`MI50_COUNT=3`, `MI50_USABLE_VRAM_GIB=93.8`).

```bash
sudo bash -c '
  systemctl status mi50-autosetup.service --no-pager -l | head -n 35
  cat /run/mi50/topology.env
  amdgpu_top -d | grep -E "PCI \(domain|RenderBackend|VRAM Vendor|pn |ver_str|CPU-Visible"
  /usr/local/sbin/amdmemtweak --current | grep -E "^GPU |Memory:|Timing 1:|Timing 2:|Timing 3:|Timing 4:|Timing 12:"
  for d in /sys/class/drm/card*/device; do
    [ "$(cat $d/vendor 2>/dev/null)" = "0x1002" ] || continue
    echo "$(basename $(readlink -f $d)): vbios=$(cat $d/vbios_version) mclk=$(grep "\*" $d/pp_dpm_mclk) cap=$(cat $d/hwmon/hwmon*/power1_cap) umc=$(tr "\n" " " < $d/ras/umc_err_count)"
  done
'
```

---

## Step 2: If VBIOS Parity Gate Aborts (`exit 42`, `MI50_VBIOS_PARITY=MISMATCH`)

1. **Check GPU #3 PCB ROP Count first (`amdgpu_top -d`):**
   - Original 64-ROP PCB: `RenderBackend (RB): 16 (64 ROPs)`
   - Simplified 60-ROP PCB: `RenderBackend (RB): 15 (60 ROPs)` — **NEVER flash an original 64-ROP ROM onto a 60-ROP PCB!**
2. **Back up EVERY card's ROM before any flash:**
   ```bash
   mkdir -p $MNT/coding/projects/mi50-clean/backups/vbios-day15
   sudo amdvbflash -i
   sudo amdvbflash -s 0 $MNT/coding/projects/mi50-clean/backups/vbios-day15/<vbios-image>
   sudo amdvbflash -s 1 $MNT/coding/projects/mi50-clean/backups/vbios-day15/<vbios-image>
   sudo amdvbflash -s 2 $MNT/coding/projects/mi50-clean/backups/vbios-day15/<vbios-image>
   ```

---

## Step 3: Verify `N=3` Zero-Recompile Scaling (Tier 1 + Tier 2 + Phase 4 Soak)

```bash
# 1. DMA & HBM2 Bandwidth check
/opt/rocm/bin/rocm-bandwidth-test | tee $MNT/coding/projects/mi50-clean/logs/day15_rbt_3x.log

# 2. Tier 1 Dynamic Launcher check (N=3 auto-promotion + rb4 TP=2 pin + vLLM PP=3)
/usr/local/bin/mi50-launch.sh ornith --dry-run
/usr/local/bin/mi50-launch.sh hy4-flash --dry-run
/usr/local/bin/mi50-launch.sh rb4 --dry-run
/usr/local/bin/mi50-launch.sh vllm --heads 32 --kv-heads 8 --dry-run

# 3. Tier 2 Bare-Metal /dev/kfd TP=3 Verification & Benchmark (zero recompile!)
cd $MNT/coding/projects/mi50-clean/kfd-engine
./build/mi50_kfd_bench --hsaco build/mi50_megakernel.hsaco --out $MNT/coding/projects/mi50-clean/benchmarks/tier2_3x_baseline.json
./build/tier2_logit_runner --hsaco build/mi50_megakernel.hsaco --ref-out /tmp/ref3.bin --cand-out /tmp/cand3.bin
python3 $MNT/coding/projects/mi50-clean/scripts/compare_logits.py --ref /tmp/ref3.bin --cand /tmp/cand3.bin --require-top1

# 4. Mandatory 150W Thermal (<70 C TMem) & Deterministic SHA-256 Zero-ECC Soak
python3 $MNT/coding/projects/mi50-clean/scripts/soak_test.py --mode tier2 --iterations 10 --max-tmem 70 --max-cap-w 150 --out $MNT/coding/projects/mi50-clean/benchmarks/day15_3x_soak_tier2.json
python3 $MNT/coding/projects/mi50-clean/scripts/soak_test.py --mode tier1 --iterations 5 --max-tmem 70 --max-cap-w 150 --out $MNT/coding/projects/mi50-clean/benchmarks/day15_3x_soak_tier1.json
```
