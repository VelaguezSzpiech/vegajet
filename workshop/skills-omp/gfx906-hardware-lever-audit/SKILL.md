---
name: gfx906-hardware-lever-audit
description: "Answer \"can we make the MI50 box faster with hardware settings, firmware or drivers\" without re-deriving it: audit what is already tuned, then rank the levers that actually exist"
---

# gfx906 hardware-lever audit

Use when asked whether clocks, BIOS, firmware, drivers or any hardware setting can make the MI50 box decode or prefill faster.

## 1. Audit what is already tuned before proposing anything

```bash
systemctl is-active mi50-clock-lock mi50-power-cap mi50-vrmem-fix vifted mi50-guard coolercontrold
for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name)" = it8686 ] && echo "pwm4=$(cat $h/pwm4) fan4=$(cat $h/fan4_input)"; done
cat /sys/class/drm/card*/device/hwmon/hwmon*/power1_cap
```

Known state on this box (2026-11-14): clocks pinned high by `mi50-clock-lock`, cap 150 W by `mi50-power-cap`, VRM fix by `mi50-vrmem-fix`, blower owned by **`vifted`** (CoolerControl inactive — do not call the fan unmanaged), thermals by `mi50-guard`. pwm4 is live-controlled (observed 74–165 within minutes), so no fixed duty is a stable fact.

## 2. Check the knobs that could exist

```bash
cat /sys/class/drm/card0/device/pp_od_clk_voltage          # empty => no supported OD interface
cat /sys/class/drm/card0/device/pp_dpm_mclk | tail -1      # 1000 MHz is the top DPM state
cat /sys/module/amdgpu/parameters/ppfeaturemask            # bit 14 (0x4000) off => OD disabled
# host PCIe width: read the SWITCH UPSTREAM port, not the GPU endpoint
for p in <pci-43> <pci-46>; do echo "$p $(cat /sys/bus/pci/devices/$p/current_link_width)x"; done
ls /sys/kernel/iommu_groups | wc -l                        # >0 => iommu=pt is the one untried knob
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
sudo dmidecode -t 17 | grep -E "Locator:|Size:|Speed:|Rank"
```

## 3. Dead ends — state them and move on

- **VBIOS/firmware flash**: no validated backup or rollback; not authorized.
- **Newer ROCm/driver**: gfx906 dropped upstream; 6.4.x is the last stack with its kernels.
- **ECC off**: HBM2 ECC is side-band; no bandwidth to reclaim, and card 45 logs corrected errors.
- **Environment variables**: 19 tested on a 4-die gfx906 box all landed within 0.8 % (GPU_MAX_HW_QUEUES, HSA_ENABLE_SDMA, host C-states).
- **Host RAM**: measured 46–49 GB/s because two mixed kits (2×16 GB + 4×8 GB) and six DIMMs on X399 force a JEDEC fallback; SMBIOS reports speed Unknown. XMP cannot apply across kits. Only matters for CPU-offload paths.

## 4. Levers that do exist, ranked

1. **PCIe link width — card 45 is at Gen3 x8, card 48 at x16.** Measured 2026-11-14: `<pci-43>` reports `LnkSta 8GT/s x8 (downgraded)`, `current_link_width 8`; `<pci-46>` reports x16. The GPU endpoint and its internal bridge always read 16GT/s x16 — that is the card's internal link, not the host. **Magnitude matters: in layer split only one activation tensor crosses per batch (2048×3072×2 B = 12.58 MB → ~0.8 ms difference on a 6.8 s prefill = ~0.01 %), so the x8 link is immaterial for layer-split prefill and irrelevant to decode.** It matters for **tensor split** (per-layer allreduce), **CPU-expert/offload paths**, and **weight loading**. Fix = move the card to a true CPU x16 connector (or drop a x8 riser), then re-read `current_link_width`. Verify by slot, never by printed label.
2. **MTP draft depth** — n-max 2 is optimal on MI50; 3 is ~3 % slower, 6 is −16 %, and acceptance collapses at ≥4. Config-only, free.
3. **Engine env flags** — `GGML_CUDA_IQ_MOE_FAST=1` measured +18 % on MoE expert kernels (peer run 2026-11-14); check `strings libggml-hip.so.0 | grep IQ_MOE_FAST` before promising it (our build: absent).
4. **Memory clock via pp_table** — no supported OD interface, but `~/local-ai/staging/mclk/` stages runtime pp_table variants at 1050/1100/1150/1180 MHz (4 bytes: `FreqTableUclk[2..3]`) with apply/revert, ECC/parity/thermal gates. 1100 was applied 2026-11-13 and reverted after a junction-90 trip, **with no throughput result recorded**. Community reference (4× MI50): +11 % at 1180 MHz, confounded by a power change. Unsupported, approval-gated, risky on a card that already logs corrected errors.
5. **KV cache type at depth** — f16 vs q8_0/int8 is engine-specific and contradictory across references; one 32K A/B settles it (18–39 % either way).
6. **Power cap** — 170 W is within 3 % of 200 W, 150 W costs ~5–8 %; a 200 W test on this box failed at ~302 s and its authorization is consumed, so a raise needs fresh explicit approval.
7. **`iommu=pt`** — 1–3 %, mostly prefill/offload, needs reboot.

## 5. Never quote these without their kernel

Datasheet 1 TB/s is not available bandwidth. Measured on this box 2026-11-14 with a plain float4 read loop (`tools/hwbench/hbm`): **read 772.9 / 774.5 GB/s, copy 745.2 / 743.8 GB/s** — 75 % of the datasheet figure. A better-tuned probe (Strata microbench) reaches 849.5 GB/s contiguous, 743.6 fused, 466.1 as split launches; stock llama.cpp q8_0 matvec is 409.9 and a tuned fork's end-to-end dense decode is 677. Say which kernel produced any GB/s figure, and never present 677 as stock.

## 6. Report shape

A table of lever / measured effect / cost / verdict, then one line naming the biggest remaining loss. If the answer is "the hardware is already at its limit", say so and point at model shape (active params) instead of inventing a tweak.
