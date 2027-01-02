# workstation — 3× MI50 inference workstation: system setup

> **CURRENT RIG STATE — 2026-12-11 (supersedes every older cap / clock / bandwidth / temperature figure below).**
> 1200 W PSU · **200 W per MI50** on all three cards (`/etc/workstation/gpu-power.conf`; never propose 150 W) ·
> HBM2 **1140 MHz on all three cards** (<pci-45> raised from 1000 MHz on 2026-12-11; the replacement card, uid
> `<machine-id>`) · `MaxVoltageGfx` 4100 (1025 mV) all cards · stock HBM timings · `amdgpu.cwsr_enable=0` ·
> card <pci-48> (uid `<machine-id>`) VrMem1 fix: `Tvr_memLimit` 135 + `pp_features` 0x18c0e2ff, `mi50-vrmem1-watch`
> trips at raw ≥ 128 · **agent / harness HBM (TMem) hard stop 75 °C** (5 °C under mi50-guard's kill at 80 °C HBM /
> edge / VR and 90 °C junction; firmware HBM limit 94 °C) · **0 UE / 0 DE** required.
> **Warm bandwidth** (30 s heat soak, TMem 65–69 °C): HBM read **841.3–841.9 / 840.8–841.5 / 839.7–841.2 GB/s**
> (0c / 45 / 48) = **2.52 TB/s**, TP=3 split 33.38 / 33.33 / 33.29 %. P2P write (peer-BAR, verified): 0c↔48
> **12.98 GB/s** each way; every pair with 45 **6.84–6.88 GB/s** (its Gen3 ×8 slot). Details: `RIG-POLICY.md`.


Snapshot: **2026-11-26** (boot `e8475f6a`, kernel 7.0.0-44). Live values were read from sysfs, efivars, dmidecode and
systemd at writing time. Anything marked *unverified* was not re-checked live.

Companion document: `vegajet-status-2026-11-26.md` (engine, results, open work).
Changelog and findings (every change, in order, with rollback): `mi50-changelog-and-findings-2026-11-26.md`.

---

## 1. Hardware

| Component | Detail |
|---|---|
| Motherboard | Gigabyte X399 AORUS PRO (DMI: X399 AORUS PRO-CF), BIOS **F3d** (2024-04-22) |
| CPU | AMD Ryzen Threadripper 1920X, 12C/24T, 2.2–3.5 GHz, boost on |
| RAM | 64 GB (2× 16 GB + 4× 8 GB), DDR4-3000 via XMP Profile 1; 1 NUMA node |
| Display GPU | NVIDIA GeForce RTX 3070 at `<pci-09>`, driver 615.71.09, power limit 240 W (default); drives the displays |
| Compute GPUs | 3× AMD Radeon Instinct MI50 32 GB (Vega 20, gfx906, 60 CU, 64 ROP, HBM2 Hynix) — see §2 |
| PSU | 1000 W (user-reported; one daisy-chained PCIe cable fed both 8-pin connectors in an earlier configuration) |
| Storage | see §9 |

### PCIe slot map (X399 AORUS PRO, top to bottom)
PCIEX16_1 (Gen3 x16), PCIEX8_1 (Gen3 x8), PCIEX4 (Gen2 x4 chipset), PCIEX16_2 (Gen3 x16), PCIEX8_2 (Gen3 x8).
Printed board labels are authoritative; SMBIOS slot numbers do not match them.

---

## 2. MI50 cards

**Identify cards by `unique_id` (sysfs), never by BDF.** Cards move between slots and BDFs change.

| Current BDF | drm card / render | KFD node | unique_id | Serial | PCI rev | Host link | Notes |
|---|---|---|---|---|---|---|---|
| `<pci-0c>` | card1 / renderD128 | 1 | `<machine-id>` | <machine-id> | 02 | Gen3 **x16** (root 00:03.1) | Old card (was at <pci-48> until 2026-11-26). Clean. |
| `<pci-45>` | card0 / renderD130 | 2 | `215628c173497dd3` | 692122000009 | 02 | Gen3 **x8** (root 40:01.3) | Old card. **HBM throws correctable ECC** under streaming (see §2.3). |
| `<pci-48>` | card3 / renderD131 | 3 | `<machine-id>` | <machine-id> | 01 | Gen3 **x16** (root 40:03.1) | **New card**, installed 2026-11-26. Clean. |

Each MI50 sits behind its own on-board PCIe switch (upstream ports 0a/0b, 43/44, 46/47). The endpoint reports
16 GT/s x16 to that switch; the real host link is the root port's (Gen3).

### 2.1 VBIOS (firmware) — all three cards now identical

| Item | Value |
|---|---|
| Running VBIOS | **113-D1631700-111** (version 016.004.000.056.013522), image `~/local-ai/vbios-staging/<vbios-image>` (512 KiB, md5 `06f5ba8a…`) |
| 1 MiB readback (all three cards) | md5 `470f479cc20160db3377c7b9e117fed5` |
| Effect | Full 32 GiB BAR0 (visible VRAM = VRAM) → full KFD P2P |
| Original stock VBIOS | 113-D1631711-100 (016.004.000.064.016969), md5 `bfb88a64…`, 16 GiB BAR0, no inbound P2P |

Flash history:
- **2026-11-22**: old pair (then 45 + 48) flashed from stock D1631711-100 to V420 ROM 113-D1640200-043 (32 GB ReBAR,
  P2P) with `mi50-clean/scripts/p2p_unlock/flash_dual_mi50.sh`.
- **2026-11-24**: old pair re-flashed to **113-D1631700-111** (`<vbios-image>`); readbacks in `backups/vbios/post_274474_20261124/`.
- **2026-11-26**: new card `<pci-48>` (adapter 2) flashed stock D1631711-100 → D1631700-111 with
  `~/local-ai/vbios-staging/flash_48_3gpu.sh` (RSA verify PASS, SSID 0834 and device ID 66A1 unchanged, readback
  byte-identical to the other two). 64 ROP / 60 CU verified with `amdgpu_top` before flashing.

Backups (`~/local-ai/backups/vbios/`):
- `<vbios-image>.bak` — stock image (shared by all three cards; per-card dumps identical).
- `pre_p2p_20261122/` — per-adapter stock dumps + V420 readbacks.
- `post_274474_20261124/` — D1631700-111 readbacks of the old pair.
- `pre_3gpu_48_20261126T160838/` — new card stock dump (read twice, identical), live 0c/45 dumps, post-flash
  readback, flash log. **Rollback for <pci-48>** = flash `<vbios-image>` to amdvbflash adapter 2.
- Tool: `~/local-ai/vbios-staging/amdvbflash/amdvbflash` (v4.71). Adapter order follows bus: 0 = 0c, 1 = 45, 2 = 48.

### 2.2 Power, voltage, clocks (applied at boot by `mi50-autosetup`)

| Setting | <pci-0c> | <pci-45> | <pci-48> |
|---|---|---|---|
| `power1_cap` (policy, `/etc/workstation/gpu-power.conf`) | **200 W** | **200 W** | **200 W** |
| pp_table PowerLimits (AC0/DC/Small1/Small2/Boost) | 200 | 200 | 200 |
| pp_table `MaxVoltageGfx` | 4100 (1,025 mV) | 4100 (1,025 mV) | 4100 (1,025 mV) |
| HBM2 MCLK (Uclk/2,3) | **1140 MHz** | **1140 MHz** (2026-12-11; was 1000) | **1140 MHz** |
| Uclk/0 | 350 MHz (never modified) | 350 | 350 |
| HBM2 timings | stock VBIOS (`MI50_HBM_STRAPS=0`) | stock VBIOS | stock VBIOS |
| `Tvr_memLimit` | 115 °C (stock) | 115 | **135** (VrMem1 fix, uid <machine-id>; `pp_features` 0x18c0e2ff) |
| DPM performance level | `high` | `high` | `high` |
| GFX clock range | up to 1725 MHz (DPM 8) | same | same |

Policy history: 100 W → 200 W (2026-11-11) → 150 W (2026-11-11) → 175 W sprints (2026-11-26 overnight, 2 cards)
→ 150 W hard maximum per card with 3 cards (2026-11-26) → 175 W per card (owner, 2026-12-04) → **200 W per card on the 1200 W PSU (owner, 2026-12-05)**, value in
`/etc/workstation/gpu-power.conf`, changed only with `sudo mi50-power-policy <W> [--psu <W>]`. **Done: 1200 W PSU installed, 200 W applied
(2026-12-05); docs updated 2026-12-11.** Never use `--resetpoweroverdrive` (restores 225 W).
After a GPU reset or reboot the driver default is 225 W until `mi50-autosetup` runs.

#### TODO (Planned — Not Yet Implemented): 200 W MI50s + 150 W RTX 3070 + Dynamic 1000 W PSU Governor
Superseded in part 2026-12-05: the 1200 W PSU is installed and the MI50s run at 200 W per card (see above). The governor ideas below remain optional:
- **Per-GPU target caps:**
  - **RTX 3070 (`<pci-09>`)**: cap at **150 W** (`nvidia-smi -pl 150`, persisted at boot; down from 240 W default).
  - **3× MI50**: raise cap from `150 W` → **200 W** per card (or `175–180 W` intermediate step on the Thermaltake 1000 W Gold PSU for extra transient margin). Requires updating the `N >= 3` 150 W ceiling in `/usr/local/sbin/mi50-autosetup.sh`, `/usr/local/sbin/mi50-power-cap`, `~/.local/bin/gpuq`, and `arm.py`, and verifying PCIe 8-pin cabling (avoid daisy-chaining high-draw cards on one cable).
- **Continuous total-wattage monitor & automatic down-watting (1000 W PSU guardrail):**
  - Continuously measure live power draw across **all 4 GPUs** (3× MI50 `hwmon/power1_input` + RTX 3070 NVML/`nvidia-smi`) plus CPU power + ~70 W board/RAM/NVMe/fans overhead (inside `mi50-guard` or a fast companion governor daemon).
  - **Never exceed 1000 W total system draw:** if aggregate power approaches/hits the 1000 W budget (use a conservative hysteresis trigger, e.g., ~900–950 W to absorb sub-second GPU spikes), **do not shut down / kill workloads** — instead **immediately down-watt all GPUs live** via `hwmon/power1_cap` (drop MI50s straight to **100–150 W max**) and `nvidia-smi -pl` (drop RTX 3070 to ~100–125 W).
  - Restore 200 W / 150 W caps only after sustained headroom returns (hysteresis cooldown).
  - *Implementation note:* Set `pp_table` power limits to `200 W` at boot (at `kfd=0`), then modulate runtime limits strictly via `hwmon/power1_cap` (never live `pp_table` writes while sensors are active — G-SF-12).

Undervolt history: 975 mV (MaxVoltageGfx 3900) on 2026-11-26 produced a GPU1 UMC uncorrectable error + ATHUB
fault within ~2 min (together with tightened straps). 990 mV (3960) was tested on the old pair. Current: 1,025 mV.
The autosetup default for ≥3 cards would be 3700 (925 mV); it is **overridden to 4100** by the drop-in.

### 2.3 Memory health (RAS ECC)

All six RAS blocks (umc, gfx, hdp, mmhub, pcie_bif, sdma) are enabled (feature mask `0xe7f7f`). Bad pages: 0 on all.

- `<pci-0c>` and `<pci-48>`: **0 UE / 0 DE / 0 CE** through every soak and VegaJet run on 2026-11-26.
- `<pci-45>`: **0 UE / 0 DE**, but a steady **~+10 correctable (CE) per HBM soak run** at both 1080 and 1000 MHz,
  stock timings, 150 W (40 CE this boot). It is the same physical card that logged CE storms (+300–550 per long
  prefill, up to ~1,200 per boot) in the 2-card VegaJet era. Treat it as a card/HBM weakness, not a clock issue.
  It is excluded from TP=2 work.

### 2.4 Topology and P2P

- KFD P2P: **6/6 directed links** (flags 3) after the <pci-48> flash. Before, 48 had a 16 GiB BAR and no inbound links.
- ACS is cleared on switch ports 0b, 44, 47 at boot by `mi50-autosetup` (was `0x001d`).
- Measured peer copy bandwidth (hipMemcpyPeer, 256 MiB): 0c↔48 **14.2 GB/s** each way; 0c↔45 and 45↔48 **7.1 GB/s**
  (45 is on a Gen3 x8 host link). 4-byte round trip incl. HIP overhead ≈ 36 µs.
- HBM2 streaming (fixed `hbm2_arena_soak`, MLP=1, not peak): 0c @1140 ≈ 862 / 837 GB/s (512 MiB / 28.5 GiB);
  45 @1000 ≈ 769 / 745 GB/s; 48 @1140 ≈ 830–841 GB/s full arena (was ≈ 747 at 1000). VegaJet `doctor --bench` (48 at 1000): 0c 842.9, 48 747.9 GB/s.

---

## 3. BIOS (Gigabyte X399 AORUS PRO, F3d) — live values 2026-11-26

Settings are read/written from Linux through efivars with the `bios-settings` skill
(`~/.claude/skills/bios-settings/`, dumps in `~/local-ai/bios-x399-f3d/`, backups in `~/local-ai/backups/efivars-*`).

| Setting | Store / offset | Live value |
|---|---|---|
| Initial Display Output | Setup 0x34 | `0x00010300` = **PCIe 5 slot** (RTX 3070 is boot VGA; changed 2026-11-24, applied) |
| Above 4G Decoding | Setup 0x37A | **Enabled** (required for 32 GiB BARs) |
| Re-Size BAR Support | Setup 0x37B | Auto |
| CSM Support | Setup 0x33C | Enabled |
| Video OPROM | Setup 0x345 | Legacy Only |
| PCIe Slot Configuration | Setup 0x336 | **Gen3** |
| ASPM Support | Setup 0x388 | Disabled |
| IOMMU | Setup 0x3B2 | Auto |
| SB Clock Spread Spectrum | Setup 0xAD | Disabled |
| Extreme Memory Profile | Setup 0x142 | Profile 1 |
| Memory Clock Speed | AmdSetup 0x98 | 45 = 1500 MHz (DDR4-3000) |
| Global C-state Control | Setup 0x13D / AmdSetup 0x06 | Auto / Disabled (CBS byte; effect unconfirmed) |
| Memory interleaving | AmdSetup 0x8D | Channel (byte kept, **no effect** — still 1 NUMA node; needs setup UI) |

Known behaviour: `Setup` bytes written from Linux take effect after reboot; `AmdSetup` (CBS) memory bytes generally
do not. A CMOS clear resets Above 4G Decoding to Disabled — re-enable it or the MI50s lose their large BARs.

---

## 4. Operating system, kernel, drivers

| Item | Value |
|---|---|
| OS | Ubuntu 24.04.5 LTS |
| Kernel | 7.0.0-44-generic |
| amdgpu | in-kernel, KFD; `cwsr_enable=0` (since 2026-12-11), `noretry=-1` (default) |
| NVIDIA | 615.71.09 |
| ROCm (host) | `/opt/rocm` → **rocm-6.4.1** (system HIP, rocBLAS needs the gfx906 Tensile sideload, see skill) |
| ROCm (VegaJet builds) | TheRock 7.12 at `$MNT/coding/opt/therock-7.12` (hipcc, LLVM 22) — VegaJet's VGPR gate is exact for 7.x LLVM |
| Microcode | `amd64-microcode` module blacklisted (`/etc/modprobe.d/amd64-microcode-blacklist.conf`, distro default) |
| Docker | data-root `$MNT/coding/docker`; running: `searxng` only |

Kernel command line (`/etc/default/grub` + `/etc/default/grub.d/6x-mi50-*.cfg`):
```
quiet splash gpu_unlock.targets=<pci-43> pci=realloc=on iommu=pt
amdgpu.ppfeaturemask=0xfffffffb amdgpu.runpm=0 amdgpu.vm_fragment_size=9
```
- `pci=realloc=on` (60-mi50-pci-realloc.cfg): lets the kernel assign 32 GiB BARs.
- `iommu=pt` (61): pass-through for P2P.
- `ppfeaturemask=0xfffffffb runpm=0` (62): overdrive/pp_table writes allowed, no runtime PM.
- `vm_fragment_size=9` (63): 2 MiB VM fragments.
- `gpu_unlock.targets=<pci-43>`: **inactive leftover** — an out-of-tree NVIDIA Ampere unlock module pointed at
  a dead BDF (dmesg: "no supported card"). It does nothing for the MI50s. Not changed by request.
- Set 2026-12-11: `amdgpu.cwsr_enable=0` (`/etc/default/grub.d/64-mi50-cwsr.cfg`).

---

## 5. CPU tuning

| Item | Value |
|---|---|
| Governor | `performance` (`cpu-performance.service`, enabled) |
| Driver | acpi-cpufreq, range 2.2–3.5 GHz, boost on |
| PBO / curve / voltage | none (not supported from Linux on this board; BIOS work only) |
| Temperature | Use **Tdie**. On this CPU Tctl = Tdie + 27 °C. `Tccd1` is not a validated physical temperature. |

---

## 6. Cooling and fans

| Fan | Header | Owner | Notes |
|---|---|---|---|
| CPU cooler | it8686 pwm1/fan1 | BIOS auto / vifted | `fan-quiet.service` is **disabled** |
| Case fan bank | it8686 pwm5/fan5 | vifted | single tach for several fans; reads 0 RPM at 10 % (pwm5 = 26), probably stalled at that minimum |
| **MI50 blower** (all three cards share the airflow; curve and safety floor cover all 3 cards) | **it8686 pwm4/fan4** | **`vifted.service`** (Vifte live fan control with X399 airflow protection) | ~2,000–2,200 RPM idle at the current curve. Cold start needs ≥ ~20 % duty for 5–10 s; below ~20 % it stalls. |
| former MI50 header | it8792 pwm2 | firmware (EC overwrites writes) | unused |

- `coolercontrold` (CoolerControl 4.3.1, profile "MI50 blower quiet", 46 % floor) is **installed but inactive/disabled**;
  vifted owns pwm4. **Never run two writers on pwm4** (`mi50-fan-curve.service` is disabled for the same reason).
- vifted falls back to full airflow when the guard latch `~/local-ai/run/TRIPPED` exists.
- **3-card coverage (fixed and verified 2026-11-26, user-approved):** vifte numbers amdgpu chips by device path, so
  `/gpu-amd/0` = <pci-0c>, `/gpu-amd/1` = <pci-45>, `/gpu-amd/2` = <pci-48>. Before the fix the blower curve's
  "MI50 hottest junction" mix read only 0c + 45 (the new card **48 was missing**), and the daemon's hard safety floor
  (`/opt/vifte/vifte/live_safety.py` `BDFS`: HBM minimum-airflow curve, 82 °C junction / 76 °C VR emergency) read only
  45 + 48 (**0c was missing**). Now: the mix reads all three junctions (`/var/lib/vifte/Configurations/Live cooling.json`),
  `BDFS` lists all three, and the startup sensor wait (`/etc/systemd/system/vifted.service.d/sensor-ready.conf`) waits
  for all three. Backups: `*.pre-3gpu-20261126-170934`. Script: `~/local-ai/scripts/vifte_add_third_mi50.py`.
  Verified per mechanism: (1) heating one card at a time (solo HBM soak, gpuq) drove the blower 49 % → **100 %** for each
  of 48, 0c and 45 — that is the `live_safety.py` HBM floor (HBM ≥ 55 °C ⇒ 100 %), so it proves the floor covers all
  three, including 0c (log `mi50-clean/logs/blower_react_20261126.csv`); (2) the junction-curve mix was read from
  vifted's socket during a 48-only soak: mix value = 48's junction (46–47 °C vs 36–37 °C on the others) and the
  curve command rose accordingly (log `mi50-clean/logs/phase2_48_1080.csv`), so 48 steers the curve.
  `gpu-slots.json` placement labels are cosmetic and accept only Top/Bottom; 0c has no label (physical slot not recorded).
- hwmon numbering changes between boots: resolve by chip name (it8686, it8792, k10temp, amdgpu) or PCI path.
- MI50 temperatures to watch: edge, junction, HBM (TMem), VR_GFX, VR_SOC, VR_MEM (gpu_metrics v1.0: six uint16 at
  byte offset 16). Under a 150 W HBM soak: TMem 55–59 °C, VR_MEM ≤ 36 °C.

---

## 7. Custom services and scripts (system)

| Unit / script | State | Purpose |
|---|---|---|
| `mi50-autosetup.service` → `/usr/local/sbin/mi50-autosetup.sh` | **enabled**, exit 0 this boot | At boot, for N = 2 or 3 MI50s: VBIOS parity gate (exit 42 on mismatch), clear ACS on switch ports, write pp_table (power limits, MaxVoltageGfx, Uclk/2,3), set `power1_cap` and DPM high, optional HBM2 straps via `amdmemtweak`, write `/run/mi50/topology.env`. **N ≥ 3 → hard ceiling 150 W** (added 2026-11-26). New switch `MI50_HBM_STRAPS=0` skips straps. |
| drop-in `/etc/systemd/system/mi50-autosetup.service.d/10-first-3card-boot.conf` | active | `MI50_MAX_VOLTAGE_GFX=4100`, `MI50_VMAX_BDF_OVERRIDES=<pci-0c>=3960,<pci-48>=3960`, `MI50_HBM_STRAPS=0`, `MI50_MCLK_BDF_OVERRIDES=<pci-45>=1000,<pci-48>=1140` (0c uses the 1140 MHz default) |
| `mi50-guard.service` → `~/local-ai/scripts/guard.py` | **enabled** | 1 s telemetry for all MI50s (`run/log.csv` = first card by BDF = 0c; `run/log-<bdf>.csv` for others); trips `run/TRIPPED` on VR ≥ 80 °C, edge/HBM ≥ 80 °C, junction ≥ 90 °C, blower < 300 RPM for 3 s, telemetry loss, fatal RAS. `EXPECTED_BDFS` = 0c, 45, 48 (2026-11-26). |
| `vifted.service` / `vifte-guard-view` | **enabled** | Fan control (see §6). Covers all three MI50s since 2026-11-26 (curve mix, safety floor, startup wait). |
| `mi50-power-cap.service` → `/usr/local/sbin/mi50-power-cap` | disabled (autosetup sets caps) | Reads the policy from gpu-power.conf (200 W). (SUPERSEDED: default 150 W.) |
| `mi50-vrmem1-watch.service` → `~/local-ai/scripts/vrmem1_watch.py` | **enabled, running** (2026-12-11) | bpftrace read of hidden VrMem1 (SMU metrics +50); handles mapped to cards by sysfs unique_id; trips the guard latch at raw ≥ 128 on uid <machine-id> only (idles ~108–111; the other cards read ~37). |
| `mi50-vrmem-fix.service` | disabled | pp_table VR memory fix (single-card era). Leave disabled. |
| `mi50-fan-curve.service` | disabled | Old pwm4 writer. Never alongside vifted/CoolerControl. |
| `mi50-clock-lock.service` | disabled | Clock lock helper. |
| `mi50-postboot-resume.service` → `mi50-clean/scripts/p2p_unlock/postboot_verify_p2p.sh` | disabled | Runs benchmarks + headless agent resume — keep disabled. Now checks 3 cards / 6 links / full BARs. |
| `cpu-performance.service` | enabled | CPU governor. |
| `fan-quiet.service` | disabled | Old CPU/case curve. |
| `coolercontrold.service` | disabled | See §6. |
| `machine-layout.timer` | enabled | Refreshes `/var/lib/machine-layout/state.md`. |
| `~/.local/bin/gpuq` | tool | **GPU broker**: one window at a time for all MI50s (`gpuq run --purpose … --max-sec … -- cmd`). Expects 3 MI50s (`GPUQ_EXPECTED_MI50`, 2026-11-26), policy cap from gpu-power.conf (200 W). Its `_finish` StateLock TimeoutError is harmless. |
| `~/.local/bin/sysmon-panel` | tool | Desktop system monitor. |

User units: `strata-flash-next` **disabled** 2026-11-26 (was crash-looping, 199 restarts); `strata-coder`,
`strata-dsv41` disabled; `hex` running (uses the RTX 3070 only).

Backups of edited files carry the suffix `.bak-3gpu-20261126-160554` or `.bak-straps-*` next to the original.

---

## 8. Display-GPU isolation

- RTX 3070 (renderD129) carries Xorg, gnome-shell, hex, kitty, browsers. No process holds `/dev/kfd` when idle.
- Hermes, Helium and 1Password open MI50 render nodes because Mesa enumerates them (no compute, ~20 MiB VRAM).

---

## 9. Storage

| Mount | Device | Use |
|---|---|---|
| `/` | system disk (915 GB) | OS |
| `$MNT/ai-active` (`~/AI`) | INTENSO AI-Active 500 GB, NTFS (nvme1n1p2) | Active models, `LocalAI/models` (Ornith-122B GGUF). **Not auto-mounted after reboot**: `sudo mount -o ro $MNT/ai-active` |
| `$MNT/ai-test` (`~/AI-test`) | Hitachi AI-Test 750 GB, NTFS | Test/downloaded models (not mounted at writing time) |
| `$MNT/coding` (`~/code`) | SK hynix 250 GB, ext4 | Projects (`projects/`), Docker data-root, TheRock 7.12 (`opt/`) |
| `$MNT/d`, `$MNT/e`, `$MNT/g`, `$MNT/h` | Windows data drives | — |

---

## 10. Safety rules that apply to all GPU work

1. All GPU load goes through `gpuq run` (bounded window). Read-only sysfs inspection needs no window.
2. 200 W per card (policy file), never higher; HBM hard stop 75 °C for agents/harnesses (guard kills at 80 °C); 0 UE / 0 DE.
3. Write pp_table only with `/dev/kfd` idle (`kfd=0`) and `mi50-guard` stopped around the write (G-SF-12).
4. Never SIGKILL a KFD process with work in flight; drain (SIGINT) first. A killed engine has caused the KFD
   trap-handler fault at `0x0000ffffffbf0000` and a failed BACO reset that needed a reboot.
5. `run/TRIPPED` (guard latch): **owner grant 2026-12-06 — the VegaJet agent (Hermes profile `vegajet`) may clear
   the latch itself under any circumstances, with full autonomy and without asking, including repeat trips.**
   Procedure: `sudo mv ~/local-ai/run/TRIPPED ~/local-ai/run/TRIPPED.cleared-<YYYYmmdd-HHMM>-<reason>`, confirm
   `run/heartbeat` is current, and confirm the blower (it8686 pwm3 / fan3) drops from full speed back to vifted's
   curve (a latched guard keeps the fans at maximum). Record the cause in the status report.
6. VBIOS flashes, BAR/BIOS changes, voltage and strap changes need explicit user approval.
