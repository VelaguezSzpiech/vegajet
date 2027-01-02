# Boot-by-boot comparison (task 1)

Sources: boots-list.txt, limited-by-all-boots.txt, boots-summary-raw.txt, shutdown-types.txt,
sudo-commands-per-boot.txt, autosetup-journal-per-boot.txt, amdgpu-first-init-timestamps.txt,
kernel-boot<idx>-<id>.log (full `journalctl -k -b <id> -o short-monotonic`).

All boots: kernel 7.0.0-43-generic (Ubuntu 7.0.0-43.43~24.04.1, 7.0.14). GPU BDFs <pci-45> (GPU0) and
<pci-48> (GPU1) in every boot. The kernel names the ROOT PORT as the limiting device in every boot:
40:01.3 for <pci-43>/<pci-45> and 40:03.1 for <pci-46>/<pci-48>. "limited by" lines are printed at
~0.322-0.339 s monotonic, i.e. during PCI enumeration, ~9.7-13 s BEFORE amdgpu loads.

| idx | boot id | start (CET) | link at enum (0.33 s) | how previous boot ended | power-off gap | cmdline vs current | amdgpu first line | autosetup pp_table writes |
|---|---|---|---|---|---|---|---|---|
| -9 | bfc31217f0724551b323440ce019a10b | 11-22 02:02:42 | 8.0 GT/s (old VBIOS 113-D1631711-100) | n/a | n/a | no vm_* params | 13.307 s | yes |
| -8 | 2650128c8afa4f0ab66f491d58b4476a | 11-22 19:34:43 | **2.5 GT/s** (first V420 boot, 113-D1640200-043) | clean `reboot` 19:33:44-52, flash at 19:33:11-20 | 51 s | + vm_block_size=11 vm_size=2048 noretry=1 | 10.221 s | 16.29 / 18.76 s |
| -7 | 9f630cfdac214f228cae8963b54632ca | 11-22 20:14:44 | 2.5 | abrupt end of -8 at 20:02:03 (no shutdown logged) | >=12 m | same as -8 | 13.405 s | yes |
| -6 | 6cfc67e7153d46e3914a6712192f5ef6 | 11-22 20:51:43 | 2.5 | abrupt (guard trip "telemetry loss" 20:45:20) | >=6 m | same as -8 | 11.044 s | yes |
| -5 | 8e0ac32303824b4390dbe0ac9524230d | 11-22 21:03:48 | 2.5 | abrupt end of -6 at 21:01:33 | >=2 m 15 s | same as -8 | 10.893 s | 16.96 / 19.47 s |
| **-4** | **86f37906f51d440ea1a0cb8477bc0c4a** | **11-22 21:13:23** | **8.0 GT/s** | **clean `reboot` (reboot.target) 21:12:43-46** | **37 s (shortest seen)** | identical to current (vm_fragment_size=9 only) | 9.986 s | 15.85 / 18.28 s |
| -3 | 7b9159ceed3a4c90875f4870f4bd995a | 11-23 02:06:36 | 2.5 | abrupt end of -4 at 02:01:27 after 4 h 48 m (amdmemtweak REF/RFC experiments during -4) | >=5 m 09 s | same as current but no vt.handoff | 10.614 s | none: journal ends at 12.65 s (died during autosetup) |
| -2 | 83cdbeca22d94d37a10fd37ac4808214 | 11-23 13:59:00 | 2.5 | abrupt end of -3 | ~12 h (cold) | current | 10.248 s | yes |
| -1 | 5e662b0ecb2d4a22bef66b050ab62a4b | 11-23 19:21:05 | 2.5 | clean `reboot` 19:14:51-59 | 6 m 06 s (long for a warm reboot; cause unknown) | current | 10.251 s | yes |
| 0 | 48a35097f7ff43d285e26d818ba3750f | 11-23 19:47:49 | 2.5 | clean `reboot` 19:39:19-24 **via firmware setup** (`SetRebootToFirmwareSetup true` issued in -1) | 8 m 25 s | current | 10.307 s | 16.28 / 18.75 s |

Earlier boots -37..-10 (11-12 .. 11-22 02:01, old VBIOS) were 8.0 GT/s at enumeration regardless of how they
started (limited-by-all-boots.txt covers -16..-9).

## Differences of the 21:13 boot (-4) vs its Gen1 neighbours (-5 before, -3 after)
- Only boot under V420 that followed a clean, fast warm reboot (37 s, no firmware-setup detour, no hard
  reset). -5 started after an abrupt end; -3 started after an abrupt end of -4; -1 followed a clean reboot but
  with an unexplained 6-minute gap; 0 went through firmware setup; -8 was the first POST of the new VBIOS.
- Previous boot (-5) had no pp_dpm_pcie/force_performance_level writes, no amdmemtweak, no GPU workload logged
  in sudo (docker rm, grub edit, update-grub only); it was up 9 minutes, autosetup completed normally.
- Cmdline: -4 dropped vm_block_size=11 vm_size=2048 noretry=1. NOT decisive: -3, -2, -1, 0 use the same
  (or same-minus-vt.handoff) cmdline and are Gen1. Also irrelevant in principle: the speed is already 8.0 at
  0.33 s, before any amdgpu parameter is consumed.
- PCI enumeration order/timing: identical (normalized diff of PCI/amdgpu lines differs only in the bandwidth
  lines, nvme probe order and the vm-size line).
- AER/link messages: none in any of these boots (no AER, no "PCIe Bus Error", no bwctrl messages).
- MI50 autosetup / pp_table upload: ran at ~10-21 s in -5, -4 and 0 with identical messages; in -3 it started
  (10.99 s) but the journal stops at 12.65 s. It always runs ~10 s after the speed was already decided.
- gpu_unlock (NVIDIA "Ampere pre-driver unlock" DKMS module, targets=<pci-43>) loads from initramfs at
  ~0.81 s in every boot, after enumeration, and only prints "no supported card"; no link writes in its source
  (/usr/src/gpu-unlock-2.0.0/main.c). Same in Gen1 and Gen3 boots.
- GPU0 VBIOS is "Fetched from platform" (system firmware ran/shadowed its option ROM) in every V420 boot,
  including the Gen3 one; pre-flash it was "Fetched from ROM BAR" (vbios-version-per-boot.txt).

## Flash time (confirmed from journal; no separate flash log file exists)
flash-journal-entries.txt: backup read 18:21:34-35; `amdvbflash -f -fp -fs -fa -fv -p 0/1 <vbios-image>` at
19:33:11 and 19:33:15; readback 19:33:19-20; `reboot` 19:33:44. ROMs: ~/local-ai/backups/vbios/pre_p2p_20261122/.
