# New MI50 at <pci-45> — acceptance test, 2026-12-04

> **CURRENT RIG STATE — 2026-12-11:** 1200 W PSU; 200 W per MI50; 1140 MHz HBM on all cards; MaxVoltageGfx 4100 and stock HBM timings. Agent/harness HBM hard stop 75 °C; guard kill 80 °C HBM/edge/VR and 90 °C junction; 0 UE/DE. Warm HBM read 841.3–841.9 / 840.8–841.5 / 839.7–841.2 GB/s (0c/45/48), TP=3 33.38/33.33/33.29%. Older conflicting policy and rig-state statements below are historical and superseded; see `$HOME/local-ai/RIG-POLICY.md`.

Replaced the CE-prone card (serial 692122000009) in PCIEX8_1 (root 40:01.3, Gen3 x8).

| Item | Value |
|---|---|
| Serial | <machine-id> |
| KFD unique_id (decimal) | 2402266886663929299 (KFD node 2, scan position 1) |
| VBIOS | **113-D1631711-100 (stock)**: 16 GiB BAR, no inbound P2P; other two cards run 113-D1631700-111 |
| Host link | Gen3 x8 (8.0 GT/s) |
| VRAM | 32752 MiB, MEM + SRAM ECC active, RAS mask 0xe7f7f |

## Consequences of the stock VBIOS
- `mi50-autosetup` exits 42 at boot (VBIOS parity check) → caps came up at 225 W, ACS/clock/strap tuning skipped.
  Caps restored manually with `sudo /usr/local/sbin/mi50-power-cap 150` (readback 150000000 µW on all three).
  Must be redone after every reboot until the card is flashed.
- KFD p2p_links incomplete → VegaJet TP across this card unavailable until flashed. Flash is pending owner approval.

## VRAM pattern test (vmemtest, HIP/ROCm 6.4.1, gpuq 1-card lease on card 1)
- Tool: `~/.hermes/profiles/vegajet/cache/scratch/memtest/vmemtest.hip` (9 patterns: address, ~address, two
  checkerboards, walking 1/0, all-0, all-1, splitmix random; on-device write then verify of every 64-bit word).
- Coverage: 126 × 256 MiB = 31.50 GiB (98.5 % of VRAM).
- Smoke 60 s: 67 passes, 0 mismatches.
- Full 1680 s: **1877 passes × 9 patterns, 0 mismatched words**, avg 680 GB/s.
- RAS before/after (umc, gfx, mmhub, sdma, hdp, pcie_bif): **0 UE / 0 CE / 0 DE, 0 bad pages**; gpuq ceDelta {}.
- Thermals at 150 W, MCLK 1000 MHz stock: edge 63, junction 72, HBM 72 °C at end; power 146–154 W.
- Logs: `/data/vegajet/newcard-1204/{smoke,full}/`.

Verdict: HBM clean under full-arena streaming at stock clocks. Not yet tested: 1140 MHz MCLK, strapped timings,
real VegaJet/llama.cpp multi-card load.

## VBIOS flash (user-approved, 2026-12-04 10:04Z)
- Script `~/local-ai/vbios-staging/flash_45_newcard.sh`, run in an exclusive gpuq window (9.2 s, clean).
- Stock ROM read twice, identical, md5 `bfb88a64…` = the original stock image; backup + log in
  `~/local-ai/backups/vbios/pre_newcard45_20261204T110410/`. Rollback = flash `<vbios-image>` to amdvbflash adapter 1.
- 113-D1631711-100 → **113-D1631700-111**, RSA verify PASS, SSID 0834 / device 66A1 unchanged, readback md5
  `470f479c…` = the other two cards. **Active only after the next reboot.**
- After that reboot `mi50-autosetup` should pass VBIOS parity. The drop-in's per-BDF overrides for <pci-45>
  (MCLK 1000 MHz, 1025 mV, stock timings) were written for the OLD card and now apply to the new one. That is
  conservative and stays until the new card is characterised at 1140 MHz.
- Post-reboot checks: `amdvbflash -i`, BAR = 32 GiB in dmesg, KFD p2p_links 6/6, autosetup exit 0, caps 150 W.

Note for gpuq subset leases: gpuq exports both `ROCR_VISIBLE_DEVICES=N` and `HIP_VISIBLE_DEVICES=N`; HIP applies
both filters, so a HIP program sees zero devices. Unset `HIP_VISIBLE_DEVICES` and use device 0.

## Addendum 2026-12-11 — characterised at 1140 MHz
Owner raised <pci-45> (uid `<machine-id>`, serial <machine-id>) to the 1140 MHz default
(`/etc/systemd/system/mi50-autosetup.service.d/10-first-3card-boot.conf`, `.bak-20261211-card45-1000` kept; staged in
`~/local-ai/staged/card45-mclk1140-20261211/`). Boot 2026-12-11 19:27: `uclk2=1140MHz` verified. Warm calibration
(30 s heat soak, TMem 65 °C on this card): HBM read 841.5 / 840.8 GB/s (was 743.8 at 1000 MHz), RAS 0 UE / 0 CE / 0 DE
before and after. The x8 slot still caps its P2P at ~6.9 GB/s.
