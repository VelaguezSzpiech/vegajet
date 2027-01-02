# Reboot preparation (task 3), nothing changed

Sources: running-cmdline-and-params.txt, grub-staged-vs-running.txt, efi-bootnext-osindications.txt,
trace-pcie-link-event-availability.txt, units-cat.txt.

- Running /proc/cmdline: `... gpu_unlock.targets=<pci-43> pci=realloc=on iommu=pt amdgpu.ppfeaturemask=0xffffffff
  amdgpu.runpm=0 amdgpu.vm_fragment_size=9 vt.handoff=7`; /sys/module/amdgpu/parameters/ppfeaturemask = 0xffffffff.
- Staged: /etc/default/grub.d/62-mi50-blueprint.cfg (mtime 11-23 20:01) = `amdgpu.ppfeaturemask=0xfffffffb amdgpu.runpm=0`;
  /boot/grub/grub.cfg (regenerated 11-23 20:01:51) default entry (line 159) and advanced entries carry
  **0xfffffffb**. GRUB_DEFAULT=0, no BootNext.
  => The next reboot is a mask-change test (PP_PCIE_DPM_MASK cleared), not a same-mask warm-boot test.
  To make it a pure same-mask warm-boot test, change 0xfffffffb back to 0xffffffff in the GRUB `e` edit
  for that one boot.
- vm_fragment_size=9 is present (running and staged). No vm_block_size / vm_size / noretry in the running cmdline
  (module params show -1 = default) or in grub.cfg.
- One-shot boot-to-firmware: efibootmgr shows no BootNext (BootCurrent 0001, BootOrder 0001,...).
  OsIndications = attr 07000000 + value 00 00 00 00 00 00 00 00, so EFI_OS_INDICATIONS_BOOT_TO_FW_UI (bit 0) is clear.
  logind RebootToFirmwareSetup = false. (bootctl is not installed.) The flag set in boot -1 was consumed by
  the -1 -> 0 reboot.
- pci:pcie_link_event: AVAILABLE, see proposal-trace-pcie-link-event.md.
- Service ordering and the proposed checkpoint snapshot units: proposal-link-snapshot-units.md (+ proposal-link-snapshot.sh).
