# Phase 0 Hardware & Environment Audit Report (Updated with Root Phase 1 Diagnostics)

- **Host:** `workstation`
- **Audit Date:** 2026-11-21
- **Detected MI50 Count:** `N = 2` (`<pci-45>`, `<pci-48>`) + 1× NVIDIA display GPU (`<pci-09>`)

---

## 1. Platform, CPU, Memory, NUMA & Kernel

| Attribute | Verified Value | Notes |
| --- | --- | --- |
| **CPU** | AMD Ryzen Threadripper 1920X (12C / 24T) | Zen 1 (`Family 23, Model 1, Stepping 1`), Socket sTR4, 2.2–3.5 GHz, boost enabled |
| **Motherboard / BIOS** | Gigabyte `X399 AORUS PRO-CF`, BIOS `F3d` (`04/22/2024`) | X399 chipset |
| **NUMA Topology** | **1 NUMA node** (`node 0`: CPUs `0–23`, distance `10`) | BIOS in UMA / Distributed mode (`dmesg`: `No NUMA configuration found`); all PCIe devices report `numa_node = -1` |
| **Kernel NUMA Balancing** | `kernel.numa_balancing = 0` | Persisted via `/etc/sysctl.d/99-mi50-dma.conf` |
| **System RAM (Live `dmidecode`)** | **64 GiB DDR4 (quad-channel, 6/8 slots, 16 GiB/channel)** | Ch A DIMM1: 16 GB `CMK32GX4M2B3000C15` (2R); Ch B DIMM1: 16 GB `CMK32GX4M2B3000C15` (2R); Ch C DIMM0/1: 2×8 GB Kingston `KF3200C16D4/8GX` (1R); Ch D DIMM0/1: 2×8 GB Kingston `KF3200C16D4/8GX` (1R). SMBIOS `Speed: Unknown` (mixed 3000/3200 kits run at JEDEC 2133 MT/s, ~46–49 GB/s measured). |
| **OS / Kernel** | Ubuntu `24.04.5 LTS` (Noble), Linux **`7.0.0-43-generic`** | `#43~24.04.1-Ubuntu SMP PREEMPT_DYNAMIC` |
| **Pre-Reboot `/proc/cmdline`** | `ro quiet splash gpu_unlock.targets=<pci-43> pci=realloc=on iommu=pt vt.handoff=7` | `amdgpu.ppfeaturemask=0xffffffff amdgpu.runpm=0` staged in `/etc/default/grub.d/62-mi50-blueprint.cfg` and applied via `update-grub` (pending reboot). |
| **`gpu_unlock.targets` Finding** | `gpu_unlock.targets=<pci-43>` is a **dead BDF** | Verified in `dmesg`: `gpu_unlock: no supported card at "<pci-43>"` (`<pci-43>` is MI50 #1's PCIe switch upstream port `1002:14a0`). Does **not** conflict with `amdgpu` or `mi50-autosetup.service`; left untouched per approval. |

---

## 2. PCIe Slot/BDF Mapping, Link Widths, BARs & ACS / P2P Status

### 2.1 Detected GPUs

| DRM / Render | ROCm / KFD | PCIe BDF | PCI ID / Subsys | Root Complex → Root Port → Switch Path | Actual Host Link | BAR0 Visible / Total VRAM |
| --- | --- | --- | --- | --- | --- | --- |
| `card0` / `renderD128` | N/A (NVIDIA) | `<pci-09>` | `10de:2484` / `10b0:2484` | `0000:00` → `00:01.3` → `<pci-09>` | **Gen3 x8** (idle 2.5 GT/s x8) | RTX 3070 (display outputs) |
| `card1` / `renderD129` | GPU[0] / KFD Node 1 | **`<pci-45>`** | `1002:66a1` (rev `01`) / `1002:0834` | `0000:40` → `40:01.3` → `<pci-43>` → `<pci-44>` → `<pci-45>` | **Gen3 x8 (`8.0 GT/s x8`)** | **16 GiB** (`0x48000000000`) / **32,752 MiB** (`ResizableBAR: Disabled`) |
| `card2` / `renderD130` | GPU[1] / KFD Node 2 | **`<pci-48>`** | `1002:66a1` (rev `01`) / `1002:0834` | `0000:40` → `40:03.1` → `<pci-46>` → `<pci-47>` → `<pci-48>` | **Gen3 x16 (`8.0 GT/s x16`)** | **16 GiB** (`0x48800000000`) / **32,752 MiB** (`ResizableBAR: Disabled`) |

### 2.2 Live Root `lspci -vv` ACS Audit (`logs/phase1_lspci_acs.log`)

| BDF | Device Role | ACS Capability | Live `ACSCtl` (Pre-Autosetup) | Action in `mi50-autosetup.sh` |
| --- | --- | --- | --- | --- |
| `40:01.3`, `40:03.1` | AMD Family 17h PCIe Root Ports | None | N/A | Skipped automatically |
| `<pci-43>`, `<pci-46>` | Vega 20 Switch Upstream Ports (`1002:14a0`) | None | N/A | Skipped automatically |
| **`<pci-44>`, `<pci-47>`** | **Vega 20 Switch Downstream Ports (`1002:14a1`)** | **`[2a0 v1] Access Control Services`** | **`SrcValid+ ReqRedir+ CmpltRedir+ UpstreamFwd+`** | **Cleared (`setpci ECAP_ACS+0x6.w=0000`)** |
| `<pci-45>`, `<pci-48>` | MI50 Endpoints (`1002:66a1`) | `[2a0 v1] Access Control Services` | All bits `-` | Already clear |

### 2.3 Pre-Reboot `rocm-bandwidth-test` Baseline (`logs/phase1_rbt_pre_reboot.log`)

- **Inter-Device Access:** `CPU(0) ↔ GPU1(<pci-45>) = OK`, `CPU(0) ↔ GPU2(<pci-48>) = OK`, **`GPU1 ↔ GPU2 = 0` (No KFD P2P)** (`p2p_links_count = 0` on both GPUs due to 16 GiB half-BAR + Zen 1 X399 root-port topology).
- **Host ↔ GPU1 (`<pci-45>`, Gen3 x8):** Unidir `7.204 / 7.151 GB/s`, Bidir `8.280 GB/s`; Local HBM2 `687.028 GB/s` (at stock 1000 MHz MCLK / stock Hynix timings).
- **Host ↔ GPU2 (`<pci-48>`, Gen3 x16):** Unidir `14.246 / 14.288 GB/s`, Bidir `13.324 GB/s`; Local HBM2 `706.707 GB/s` (at stock 1000 MHz MCLK / stock Hynix timings).

---

## 3. KFD Topology Verification

| Node | Role | `gfx_target_version` | `simd_count` (CUs) | `drm_render_minor` | `location_id` | VRAM (`mem_banks/0`) | `io_links` / `p2p_links` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **0** | CPU (24T) | `0` | `0` | `0` | `0` | `67,289,333,760 B` (62.67 GiB) | `0 / 0` |
| **1** | MI50 (`<pci-45>`) | **`90006`** | `240` (60 CUs) | `129` | `17664` (`0x4500`) | `34,342,961,152 B` (31.98 GiB) | `1` (→0, 8000 MB/s) / **`0`** |
| **2** | MI50 (`<pci-48>`) | **`90006`** | `240` (60 CUs) | `130` | `18432` (`0x4800`) | `34,342,961,152 B` (31.98 GiB) | `1` (→0, 16000 MB/s) / **`0`** |

---

## 4. Per-Card PCB ROP/TMU (`amdgpu_top` + DRM), VBIOS, ECC & HBM2

Verified via **both** DRM `AMDGPU_INFO_DEV_INFO` ioctl and **`amdgpu_top v0.11.5`** (`logs/phase1_amdgpu_top_dump.log`):

| Metric | `card1` (`<pci-45>`, `renderD129`) | `card2` (`<pci-48>`, `renderD130`) |
| --- | --- | --- |
| **Unique ID** | `215628c173497dd3` | `<machine-id>` |
| **VBIOS Version** | `113-D1631711-100` | `113-D1631711-100` (parity OK) |
| **PCB ROP / TMU / CU** | **64 ROPs** (`16 RBs`), **240 TMUs**, **60 CUs** (`15 CU/SA × 4 SA`) | **64 ROPs** (`16 RBs`), **240 TMUs**, **60 CUs** (`15 CU/SA × 4 SA`) |
| **PCB Classification** | **Original 64-ROP PCB** | **Original 64-ROP PCB** |
| **HBM2 Vendor** | **`hynix`** | **`hynix`** |
| **Stock HBM2 Timings (`amdmemtweak`)** | `CL=24 RAS=29 RCDRD=16 RCDWR=14 RC=45 RP=16 RRDS=4 RRDL=4 RTP=7 FAW=16 REF=3900 RFC=350` | Identical |
| **ECC / RAS Status** | **ENABLED** (`0xe7f7f`), **0 CE / 0 UE / 0 bad pages** | **ENABLED** (`0xe7f7f`), **0 CE / 0 UE / 0 bad pages** |
| **Existing VBIOS Backup** | `$HOME/local-ai/backups/vbios/<vbios-image>.bak` | Per-card backups mandatory before any future flash |

---

## 5. Exact `upp` PowerPlay Field Paths & Phase 1 Targets

Verified via `/usr/local/bin/upp` (symlink to `$HOME/.local/share/pipx/venvs/upp/bin/upp`):
- Both cards share identical stock `pp_table` (1,730 B, SHA-256 `26ccc80209352c0d8c8d0318904f2e697a58e00454ec221325f440d12ffcc48a`, exact root casing **`smcPPTable/...`**).

| Parameter | Exact `upp` Path | Stock Value | Phase 1 Target |
| --- | --- | --- | --- |
| **Power Limits** | `smcPPTable/SocketPowerLimitAc0`, `smcPPTable/SocketPowerLimitDc`, `SmallPowerLimit1`, `SmallPowerLimit2`, `BoostPowerLimit` | `225` W | **`150` W** |
| **UCLK State 0 (IDLE)** | `smcPPTable/FreqTableUclk/0` | `350` MHz | **`350` MHz (NEVER MODIFY)** |
| **UCLK State 1** | `smcPPTable/FreqTableUclk/1` | `800` MHz | `800` MHz (untouched) |
| **UCLK States 2 & 3** | `smcPPTable/FreqTableUclk/2`, `smcPPTable/FreqTableUclk/3` | `1000` MHz | **`1140` MHz** |
| **Max GFX Voltage** | `smcPPTable/MaxVoltageGfx` | `4550` (1137.5 mV) | **`3700` (925 mV)** |
| **Hidden VR Mem Limit** | `smcPPTable/Tvr_memLimit` | `115` °C | **`115` °C (stock; untouched per approval)** |

---

## 6. Storage, ROCm, Docker & Existing Service Compatibility

- **Project Repo:** `$MNT/coding/projects/mi50-blueprint`
- **`/models` Symlink:** `$AI_MODELS -> $MNT/ai-active/LocalAI/models` (208 GiB free on `nvme2n1p2`)
- **ROCm / Tools:** `/opt/rocm` (6.4.1), `/opt/rocm/bin/rocm-bandwidth-test` (installed), `amdgpu_top v0.11.5` (installed), `/usr/local/sbin/amdmemtweak` (patched for Vega 20 PCI IDs `0x66a0–0x66a7` and installed), `/usr/local/bin/upp` (symlinked).
- **Service Compatibility Audit (`guard.py` verified):**
  - `mi50-guard.service` is strictly **read-only** on GPU sysfs/hwmon/RAS — it will NOT overwrite `mi50-autosetup.service` power/clock settings.
  - `mi50-autosetup.service` is ordered **`Before=mi50-guard.service mi50-power-cap.service mi50-clock-lock.service vifted.service coolercontrold.service`** so `pp_table` writes occur safely before any sensor reader starts (preventing the `G-SF-12` kernel crash).
  - `mi50-vrmem-fix.service` (currently failed, single-card only, raises `Tvr_memLimit` to 135) must be **disabled** so it cannot conflict with `mi50-autosetup.service` or raise `Tvr_memLimit` above stock.
