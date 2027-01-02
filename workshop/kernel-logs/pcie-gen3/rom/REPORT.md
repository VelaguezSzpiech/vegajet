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
