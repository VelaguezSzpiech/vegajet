# Day-15 Plug-and-Play Runbook: Scaling `workstation` from `2× MI50` (64 GiB) → `3× MI50` (96 GiB)

- **Host:** `workstation` — AMD Ryzen Threadripper 1920X (12C/24T, sTR4), Gigabyte `X399 AORUS PRO-CF` (BIOS `F3d`), 64 GiB DDR4 quad-channel (6/8 slots, 2×16 + 4×8 GiB), Ubuntu 24.04.5 LTS, Linux `7.0.0-43-generic`.
- **Existing Verified MI50s (`N=2` baseline):**
  - `card1` / `renderD129` / `<pci-45>` (`1002:66a1`): **64-ROP PCB**, VBIOS `113-D1631711-100` (`016.004.000.064.016969`), **Hynix HBM2**, host link **Gen3 x8** (`40:01.3 ↔ <pci-43>`), ACS bridge `<pci-44>`.
  - `card2` / `renderD130` / `<pci-48>` (`1002:66a1`): **64-ROP PCB**, VBIOS `113-D1631711-100` (`016.004.000.064.016969`), **Hynix HBM2**, host link **Gen3 x16** (`40:03.1 ↔ <pci-46>`), ACS bridge `<pci-47>`.
- **Storage & Model Root:** `$AI_MODELS -> $MNT/ai-active/LocalAI/models` (NVMe `nvme2n1p2`), project repos in `$MNT/coding/projects/{mi50-blueprint,mi50-kfd-engine}`, Docker data-root `$MNT/coding/docker`, TheRock 7.12 at `~/therock-7.12 -> $MNT/coding/opt/therock-7.12`.

---

## Pre-Installation Hardware & PSU Safety Checklist (BEFORE Powering On GPU #3)

1. **PSU & 8-Pin PCIe Cable Rails (CRITICAL):**
   - Current PSU is **1000 W** (previously noted as having one daisy-chained 8-pin PCIe cable).
   - At `N=3`: Threadripper 1920X (180 W TDP) + RTX 3070 idle/display (~25–50 W) + `3× MI50 @ 150 W cap` (450 W sustained) + drives/fans (~80 W) ≈ **735–760 W** sustained (with transient spikes).
   - **Rule:** Feed each MI50 from **dedicated, non-daisy-chained 8-pin EPS/PCIe cables** where possible, and NEVER raise `MI50_POWER_CAP_W` above `150 W`.
2. **External Blower Airflow (`vifted.service` + `mi50-guard.service`):**
   - Ensure the 3rd MI50's passive heatsink shroud receives direct airflow from the blower manifold controlled by `vifted.service`.
   - `mi50-guard.service` (`guard.py`) dynamically discovers ALL `1002:66a1` cards at boot and enforces `edge/HBM < 80 °C`, `junction < 90 °C`, `VR < 80 °C`, and `0 UE` RAS checks automatically for `N=3` (keep `TMem < 70 °C` target under 150 W).
3. **BIOS Verification (Gigabyte X399 AORUS PRO `F3d`):**
   - Confirm **Above 4G Decoding = Enabled** (already active for `N=2`; required so Linux `pci=realloc=on` maps three 16 GiB BAR0 apertures cleanly).

---

## Step 1: Boot & Automatic Hardware Validation (`N=3` Auto-Detection)

Power on the machine. `mi50-autosetup.service` runs automatically at boot (`Before=mi50-guard.service vifted.service`):
- Auto-detects `N=3` (`1002:66a0`/`66a1`/`66a3`).
- Runs the **VBIOS Parity Gate** across all 3 cards.
- Dynamically walks each card's PCIe ancestor chain and clears `ACSCtl=0000` (catching `<pci-44>`, `<pci-47>`, and GPU #3's downstream bridge).
- Applies UPP (`SocketPowerLimitAc0/Dc=150`, `MaxVoltageGfx=3700`, `FreqTableUclk/{2,3}=1140`, leaving `FreqTableUclk/0=350` and `Tvr_memLimit=115` untouched).
- Auto-detects GPU #3's HBM2 vendor (`hynix` vs `samsung`) and applies vendor-matched `amdmemtweak` straps:
  - **Hynix:** `--RC 38 --RP 13 --FAW 12 --RAS 25 --REF 7500 --RTP 6 --RRDS 3 --RCDRD 13`
  - **Samsung:** `--REF 7500 --FAW 15 --RCDRD 13 --RP 13 --RRDS 3 --RC 38 --RAS 25`
- Emits `/run/mi50/topology.env` with `MI50_COUNT=3` and `MI50_USABLE_VRAM_GIB=93.8`.

### One-Command Post-Seat Verification
```bash
sudo bash -c '
  systemctl status mi50-autosetup.service mi50-guard.service vifted.service --no-pager -l | head -n 45
  echo "=== TOPOLOGY.ENV ===" && cat /run/mi50/topology.env
  echo "=== AMDGPU_TOP PCB ROP/TMU & VBIOS ===" && amdgpu_top -d | grep -E "PCI \(domain|RenderBackend|VRAM Vendor|pn |ver_str|CPU-Visible"
  echo "=== AMDMEMTWEAK LIVE ===" && /usr/local/sbin/amdmemtweak --current | grep -E "^GPU |Memory:|Timing 1:|Timing 2:|Timing 3:|Timing 4:|Timing 12:"
  echo "=== ECC ZERO CHECK ===" && for d in /sys/class/drm/card*/device; do [ "$(cat $d/vendor 2>/dev/null)" = "0x1002" ] || continue; echo "$(basename $(readlink -f $d)): vbios=$(cat $d/vbios_version) mclk=$(grep "\*" $d/pp_dpm_mclk) cap=$(cat $d/hwmon/hwmon*/power1_cap) umc=$(tr "\n" " " < $d/ras/umc_err_count)"; done
'
```

---

## Step 2: If VBIOS Parity Gate Aborts (`exit 42`, `MI50_VBIOS_PARITY=MISMATCH`)

If GPU #3 arrives with a different VBIOS than `113-D1631711-100`, `mi50-autosetup.service` will safely **refuse to tune** and exit `42`. Follow this strict safety procedure **before** any VBIOS flash:

1. **Verify GPU #3 PCB ROP/TMU Count (`amdgpu_top -d`):**
   - Original 64-ROP PCB: `RenderBackend (RB): 16 (64 ROPs)` (matches existing `<pci-45>` and `<pci-48>`).
   - Simplified 60-ROP PCB: `RenderBackend (RB): 15 (60 ROPs)`.
   - **HARD RULE:** NEVER flash an original 64-ROP ROM (`113-D1631711-100`) onto a simplified 60-ROP PCB!
2. **Back Up EVERY Card's Existing ROM First:**
   ```bash
   mkdir -p $HOME/local-ai/backups/vbios/day15
   # Example with amdvbflash (verify adapter indices with `sudo amdvbflash -i` first!):
   sudo amdvbflash -i
   sudo amdvbflash -s 0 $HOME/local-ai/backups/vbios/day15/<vbios-image>
   sudo amdvbflash -s 1 $HOME/local-ai/backups/vbios/day15/<vbios-image>
   sudo amdvbflash -s 2 $HOME/local-ai/backups/vbios/day15/<vbios-image>
   ```
3. Only after confirming GPU #3 is a **64-ROP PCB** and backups are verified, match VBIOS to `113-D1631711-100` (reference backup: `$HOME/local-ai/backups/vbios/<vbios-image>.bak`), reboot, and re-run Step 1.

---

## Step 3: Verify `N=3` Scaling Across Tier 1 & Tier 2 (Zero Recompilation)

### 3.1 Bandwidth & Topology Check
```bash
/opt/rocm/bin/rocm-bandwidth-test | tee $MNT/coding/projects/mi50-blueprint/logs/day15_rbt_3x.log
```
- Expect `~790–810 GB/s` local HBM2 copy on all 3 cards.
- Note: On X399 with stock 16 GiB BAR0 VBIOS `113-D1631711-100`, `MI50_KFD_P2P_LINKS=0` is expected — Tier 2 automatically engages the zero-copy `HOST_PINNED_USERPTR` coherent bounce mailbox across all 3 GPUs (`AllReduceTransport::kHostPinnedUserptr`). If a future platform/VBIOS exposes `MI50_KFD_P2P_LINKS > 0`, Tier 2 automatically promotes to `PEER_BAR_P2P` with zero code changes.

### 3.2 Tier 1 Dynamic Launcher Verification (`N=3` Auto-Promotion)
```bash
/usr/local/bin/mi50-launch.sh ornith --dry-run    # Auto-promotes to 93.8 GiB budget, --tensor-split 1,1,1, 262K ctx
/usr/local/bin/mi50-launch.sh hy4-flash --dry-run # Auto-promotes quant + keeps Engram strictly --no-mlock (NVMe-mmap)
/usr/local/bin/mi50-launch.sh rb4 --dry-run       # Stays strictly pinned to TP=2 (HIP_VISIBLE_DEVICES=0,1)
/usr/local/bin/mi50-launch.sh vllm --heads 32 --kv-heads 8 --dry-run # Switches to PP=3 across all 3 GPUs
```

### 3.3 Tier 2 Bare-Metal `/dev/kfd` `TP=3` Verification & Benchmark (Zero Recompile!)
```bash
cd $MNT/coding/projects/mi50-kfd-engine
./build/mi50_kfd_bench --hsaco build/mi50_megakernel.hsaco --out benchmarks/tier2_3x_baseline.json
```
- Automatically detects `N=3` from `/sys/class/kfd/kfd/topology/nodes/*/properties`, selects `decode_gemv_dp4a_persistent_tp3` & `allreduce_rtt_bench_tp3`, maps the coherent mailbox across all 3 GPUs, verifies numerical parity (`cosine_sim > 0.9999`, `max_rank_diff < 1e-5`), and logs 3-card HBM2 bandwidth + `TP=3` AllReduce RTT.

### 3.4 Mandatory 150 W Thermal & Deterministic SHA-256 Soak
```bash
python3 $MNT/coding/projects/mi50-kfd-engine/scripts/soak_test.py --mode tier2 --iterations 10 --max-tmem 70 --max-cap-w 150 --out $MNT/coding/projects/mi50-blueprint/benchmarks/day15_3x_soak_tier2.json
python3 $MNT/coding/projects/mi50-kfd-engine/scripts/soak_test.py --mode tier1 --iterations 5 --max-tmem 70 --max-cap-w 150 --out $MNT/coding/projects/mi50-blueprint/benchmarks/day15_3x_soak_tier1.json
```
Pass criteria: `status == "PASS"`, identical SHA-256 across all Tier 1 iterations, `peak_tmem_c < 70.0 °C`, `power1_cap == 150 W`, and **0 CE / 0 UE** ECC errors across all 3 MI50s.
