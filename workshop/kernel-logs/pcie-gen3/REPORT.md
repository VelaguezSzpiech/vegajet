# PCIe Gen1 since V420: read-only evidence (2026-11-23)

Evidence files are in this directory; per-claim sources: boots-key-table.md, topology-and-hops.md,
driver-source-analysis.md, reboot-preparation.md, proposal-*.md, p2p-under-load-20261123/, rom/.

## Which link is slow
- Physical slot links: 40:01.3 <-> <pci-43> (GPU 0, x8) and 40:03.1 <-> <pci-46> (GPU 1, x16), both 2.5 GT/s.
  GPU-internal links (43->44->45, 46->47->48) run 16 GT/s x16. Both BAR0 are 32 GB. All AER counters 0.
- The kernel names the root port as limiting only because ties go to the most upstream device.
- Under load (p2p-under-load-20261123/): every sample 2.5 GT/s on both sides of both links; verified 4 GiB
  peer copy 1.61 GB/s in each direction, 0 mismatches; FP16 AllReduce 19.47 us (73e0558 kernel).

## Boots
- Flash: amdvbflash -p 0 / -p 1 with <vbios-image> at 2026-11-22 19:33:11 / 19:33:15, reboot 19:33:44.
- Gen1 is already present ~0.33 s into every Gen1 boot: before amdgpu (~10 s) and before the MI50 autosetup
  pp_table upload (~16-20 s). Neither caused it. The mechanism during POST is open.
- The one Gen3 boot on V420 (21:13, boot -4) followed a logged `reboot` with a 37 s gap, the shortest seen.
  Gen1 boots followed: first POST of the new ROM, an abrupt end of the previous boot, a clean reboot with a
  6-minute gap, or a reboot through firmware setup (current boot).
- Not the difference: enumeration order/timing, AER, autosetup timing, the cmdline change at 21:13, gpu_unlock.

## Driver (mainline v7.0 source; Ubuntu 7.0.x may differ slightly)
- amdgpu skips the card's internal bridges and uses the ROOT PORT as physical partner. It reads that port's
  CAPABILITY (Gen3, x8 for GPU 0, x16 for GPU 1), not the negotiated speed. pp_dpm_pcie matches: level 0
  2.5 GT/s (current), level 1 8.0 GT/s.
- Clearing PP_PCIE_DPM_MASK (0x4) stops the SMU switching link speed and sets every level to Gen3. It cannot
  change what POST trains; it only helps if the SMU actively retrains, which is doubtful.
- No "OverridePcieParameters" / "Disable DPM LINK" failures in any journal.

## ROM (rom/)
- Stock (both cards identical): 113-D1631711-100, legacy image only, device 66a1, no GOP.
  V420: 113-D1640200-043, device 66a0, VGA class, UEFI GOP 2.06.
- PowerPlay PCIe table identical: PcieGenSpeed 0/3, PcieLaneCount 6/6, LclkFreq 80/773 MHz.
- Only link-relevant PowerPlay difference: FeaturesToRun bit 8 (link DPM) off in stock, on in V420.
- ASIC_Init and the other init command tables are byte-identical. The signed power-on region
  (0x30000-0x7FFFF, bootloader + GPUINIT stages) differs and could not be decoded. Under V420 the platform
  UEFI runs the GOP on both cards every boot.
- No flashable correction: the PowerPlay table is inside the signed region.

## Effect on the planned mask test
- Running mask 0xffffffff; grub.cfg carries 0xfffffffb. The next reboot is a CHANGED-mask boot unless the mask
  is edited back for that boot.
- Since Gen1 exists before the driver loads, the mask cannot explain it; it can only matter after driver init.
- Decisive observation: pci:pcie_link_event (available) at enumeration for 40:01.3 and 40:03.1. Speed 22 then a
  drop to 20 = something lowered it after boot, with a timestamp. 20 at ADD_BUS = POST trained Gen1.
- If still Gen1: one cold boot with option-ROM/GOP launch disabled for the two MI50 slots separates the GOP
  path from the signed power-on stage.

## Not determinable read-only
POST/VBIOS behaviour during link training; whether 21:13 stayed Gen3 all session; why -2 -> -1 took 6 minutes;
SMU behaviour with link DPM off.

## Same-mask warm boot, 2026-11-23 22:37 (boot 83777ffa, mask 0xffffffff, pci:pcie_link_event traced)
Files: trace-boot-20261123T2238.txt, trace-buffer-20261123T2238.txt, snapshots/20261123T2237*.txt,
~/local-ai/results/vegajet-runs/run-c2_p2p + c2_link_samples.log.
- Previous boot ended with a scheduled `shutdown -r` at 22:36:41; this boot's journal starts 22:37:18 (37 s gap, the same gap
  as the one Gen3 boot on 2026-11-22). Result: still Gen1. A short clean warm reboot is therefore NOT sufficient.
- Enumeration (0.340 s / 0.342 s): root ports <pci-40> and <pci-40> report ADD_BUS cur_bus_speed 20 (2.5 GT/s),
  max 22, status DLLLA|LBMS. POST handed the links over at Gen1 with the bandwidth-management bit already set
  (a speed change happened before Linux).
- After amdgpu loads (first event 10.75 s on GPU 0's port, 11.57 s on GPU 1's): 12 pairs of BWCTRL_IRQ events per port:
  speed 22 (8 GT/s) with LT (link training) set, then speed 20 about 22 ms later. Last pair at 15.84 s (GPU 0) and 18.34 s
  (GPU 1), the same instants autosetup commits each card's pp_table. So something (driver/SMU link-speed request) asks for
  8 GT/s 12 times per card and every attempt falls back to 2.5 GT/s within ~22 ms.
- Snapshots: 2.5 GT/s on both physical links at 6.7 s (before amdgpu), 12.2 s (amdgpu bound, before autosetup) and 20.0 s
  (after autosetup). Under the verified transfer: 58/58 samples 2.5 GT/s x8 / x16; 4 GiB each way at 1.61 GB/s, 0 mismatches
  (identical to the pre-reboot 1.61 GB/s). FP16 AllReduce 11.76 us.
- Reading: the request for Gen3 exists and is acted on; the link does not hold 8 GT/s. That points at Gen3 training /
  equalization between the root port and the card's upstream port under V420, not at the driver's choice of speed and not at
  the PowerPlay mask. The 0xfffffffb boot can only remove the repeated attempts; it is not expected to produce Gen3.

## 2026-11-24 addendum: BIOS settings ruled out
Root ports target 8 GT/s with equalization complete, so the firmware does not cap the links; they enumerate at 2.5 and
idle at 5.0 GT/s on the 0xfffffffb-mask boots (speed under load not measured). Moving Initial Display Output to the
RTX 3070 (boot VGA no longer an MI50) changed nothing. F3d has no PSPP / Early Link Speed option. Details, offsets and
the current BIOS state: ~/local-ai/bios-x399-f3d/README.md.
