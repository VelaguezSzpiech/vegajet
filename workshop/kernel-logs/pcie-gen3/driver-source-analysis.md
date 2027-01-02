# amdgpu / PCI source analysis (task 4)

Source used: mainline v7.0 files downloaded to src-v7.0/ (git.kernel.org plain, tag v7.0). The installed
kernel is Ubuntu 7.0.0-43 (7.0.14 stable plus Ubuntu patches); no linux-source package or amdgpu DKMS tree is
installed (/usr/src has headers only), so small stable-branch differences are possible. Line numbers refer to
the v7.0 files.

## Call path
amdgpu_device_init() -> amdgpu_device_get_pcie_info(adev) (amdgpu_device.c:4579) fills
adev->pm.pcie_gen_mask / pcie_mlw_mask once, at driver probe. Later, vega20 hwmgr EnableDPMTasks
(vega20_hwmgr.c:~1700-1730) runs vega20_set_allowed_featuresmask -> init_smc_table -> btc ->
enable_all_smu_features -> **vega20_override_pcie_parameters()** (vega20_hwmgr.c:840). The same EnableDPMTasks
path runs again when a new pp_table is written via sysfs (the autosetup upp write), so the override also runs
then.

## amdgpu_device_get_pcie_info (amdgpu_device.c:6707)
- amdgpu.pcie_gen_cap / pcie_lane_cap are 0 here (running-cmdline-and-params.txt), so the masks get computed.
- amdgpu_device_partner_bandwidth() (6633): if amdgpu_device_pcie_dynamic_switching_supported() (2005: false
  only on Intel CPUs; true on this Threadripper), it walks pci_upstream_bridge() and **skips every bridge with
  vendor 0x1002 (ATI)**, i.e. the Vega20-internal SWDS <pci-44>/<pci-47> and SWUS <pci-43>/<pci-46>, and takes the first
  non-ATI bridge: **root port 40:01.3 (GPU0) / 40:03.1 (GPU1)**. It calls pcie_get_speed_cap()/pcie_get_width_cap()
  on it. These read LnkCap2/LnkCap, which are **capabilities, not the negotiated speed**: 8.0 GT/s, x8 (40:01.3) / x16 (40:03.1).
  The negotiated speed (pcie_bandwidth_available, i.e. LnkSta) would only be used in the else-branch, which
  applies to Intel hosts.
- amdgpu_device_gpu_bandwidth() (6670): ASIC caps from the top-most ATI bridge (<pci-43>/<pci-46>): 16 GT/s x16.
- Result: pcie_gen_mask = ASIC GEN1-4 | platform GEN1-3; pcie_mlw_mask platform = up to x8 (GPU0) / x16 (GPU1).
  **The current Gen1 link state at driver init has no effect.** The driver derives Gen3 either way. This
  matches pp_dpm_pcie: level 1 = 8.0GT/s x8 (card1) and 8.0GT/s x16 (card3).

## vega20_override_pcie_parameters (vega20_hwmgr.c:840)
- pcie_gen = 2 (Gen3) from CAIL_PCIE_LINK_SPEED_SUPPORT_GEN3; pcie_width = 4 (x8) for GPU0, 6 (x16) for GPU1.
- For each of NUM_LINK_LEVELS (2) where the pptable's PcieGenSpeed/PcieLaneCount exceeds this, sends
  PPSMC_MSG_OverridePcieParameters with arg (level<<16)|(gen<<8)|width, e.g. level 1 -> Gen3 x8/x16.
  On failure it logs "[OverridePcieParameters] Attempt to override pcie params failed!".
- If PP_PCIE_DPM_MASK (0x4) is cleared from ppfeaturemask:
  - vega20_hwmgr.c:103: FEATURE_DPM_LINK is added to disallowed_features (the SMU is not allowed to run link DPM);
  - vega20_hwmgr.c:173: pcie_dpm_key_disabled = 1, so the override sends OverridePcieParameters for **every**
    level with the highest gen/width (level 0 becomes Gen3 x8/x16 as well), then
    vega20_enable_smc_features(false, DPM_LINK) ("Attempt to Disable DPM LINK Failed!" on error) and marks
    DPM_LINK unsupported. pp_dpm_pcie would then show both levels as 8.0GT/s.
- Journal check (all boots since 2026-11-12, journal-override-pcie-failures.txt): **0** hits for
  OverridePcieParameters / Disable DPM LINK / EnableDPMTasks failures.

## Can clearing 0x4 change the physical link?
Only indirectly. The driver never retrains the slot link itself. It only tells the SMU which gen/width each
link-DPM level may use, and with 0x4 cleared it turns SMU link DPM off. Expected effects:
1. If the SMU itself drops the link to Gen1 (DPM level 0 = 2.5GT/s at idle, as pp_dpm_pcie shows now), clearing
   0x4 removes that downshift and pins the SMU's notion of the link at Gen3. Clearing 0x4 can plausibly fix this case.
2. If the link already comes out of POST at Gen1 (which the 0.33 s enumeration lines prove for every V420 Gen1
   boot), clearing 0x4 only helps if the SMU actively requests a speed change to Gen3 when the override or
   feature-disable message arrives. Whether vega20 SMU firmware does that with DPM_LINK disabled is closed
   firmware behaviour and cannot be read from the source. The earlier result (manual pp_dpm_pcie level 1 did
   not raise the link) suggests the SMU-initiated upshift is not working on this VBIOS/board, so this case is
   doubtful.
Clearing 0x4 cannot influence what the system firmware/VBIOS trains at POST, which is when the Gen1 state is
first seen.

## pcie_report_downtraining / "limited by" (pci.c:5921, 6080)
Printed from pci_device_add during enumeration. pcie_bandwidth_available reads **LnkSta** (current speed) of
the device and every upstream bridge at that moment. On ties the most upstream device is named (the root port).

## Tracepoint
pci:pcie_link_event exists on this kernel (trace-pcie-link-event-availability.txt). It fires from
__pcie_update_link_speed() (pci.h:642) with reason enum (pci.h:634): 0 PCIE_LINK_RETRAIN, 1 PCIE_ADD_BUS,
2 PCIE_BWCTRL_ENABLE, 3 PCIE_BWCTRL_IRQ, 4 PCIE_HOTPLUG. Call sites: probe.c:920 (ADD_BUS at enumeration),
bwctrl.c:202 (ENABLE at port probe), bwctrl.c:237 (IRQ on LBMS/LABS, i.e. any autonomous or managed speed change
while bwctrl is active; the root ports have BWInt+ AutBWInt+), pci.c:4587 (RETRAIN).
