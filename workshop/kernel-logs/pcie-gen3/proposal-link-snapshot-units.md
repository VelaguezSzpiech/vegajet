# PROPOSAL ONLY (not installed): checkpoint units for proposal-link-snapshot.sh

## Current boot ordering (units-cat.txt, units-list.txt, autosetup-journal-per-boot.txt, critical-chain-autosetup.txt)
- PCI enumeration: kernel, ~0.32-0.34 s ("limited by" lines). gpu_unlock (initramfs) ~0.81 s, no effect.
- amdgpu: not in initramfs; loads after the root fs is mounted, at ~10.0-10.9 s (13.3 s in -9/-7). "Virtual CRAT"
  / "enabling device" is the first amdgpu line.
- mi50-autosetup.service (oneshot, /usr/local/sbin/mi50-autosetup.sh; After=systemd-modules-load local-fs;
  Before=mi50-guard, mi50-power-cap, mi50-clock-lock, vifted, coolercontrold, display-manager): starts ~10-11 s,
  waits for DRM/hwmon/pp_table nodes, logs host_link widths ~14.5-15.5 s, clears ACSCtl on <pci-44>/<pci-47> via
  setpci, writes the pp_table with upp (card1 ~16 s, card3 ~18.5 s, each verified ~1.5 s later; this re-runs
  the vega20 EnableDPMTasks path and therefore vega20_override_pcie_parameters), then runs amdmemtweak HBM2
  straps; finishes ~20-21 s.
- mi50-guard.service: After=multi-user.target, python guard.py --interval 1 (telemetry reader).
- vifted.service: After=systemd-modules-load (+ drop-ins), ordered after autosetup by autosetup's Before=;
  ExecStartPre waits for hwmon temp2_input of both GPUs.
- mi50-vrmem1-watch.service is also enabled (not inspected in detail).

## Checkpoint 1: early (pre-amdgpu)
/etc/systemd/system/pcie-snap-early.service
```
[Unit]
Description=PCIe link snapshot (early, before udev coldplug loads amdgpu)
DefaultDependencies=no
After=systemd-journald.service
Before=systemd-udev-trigger.service sysinit.target
[Service]
Type=oneshot
ExecStart=/usr/local/sbin/pcie-link-snapshot.sh early
[Install]
WantedBy=sysinit.target
```
The script records amdgpu_loaded=yes/no, so a snapshot taken after amdgpu by accident is easy to spot. The kernel's
own "limited by" lines (and ADD_BUS events if the tracepoint is enabled) remain the earliest record (0.33 s).

## Checkpoint 2: after amdgpu init, before autosetup
/etc/systemd/system/pcie-snap-pre-autosetup.service
```
[Unit]
Description=PCIe link snapshot (amdgpu bound, before MI50 autosetup pp_table upload)
After=systemd-modules-load.service local-fs.target
Before=mi50-autosetup.service
[Service]
Type=oneshot
TimeoutStartSec=60
ExecStartPre=/bin/sh -c 'for i in $(seq 1 100); do [ -r /sys/bus/pci/devices/<pci-45>/pp_dpm_pcie ] && [ -r /sys/bus/pci/devices/<pci-48>/pp_dpm_pcie ] && exit 0; sleep 0.3; done; exit 0'
ExecStart=/usr/local/sbin/pcie-link-snapshot.sh post-amdgpu-pre-autosetup
[Install]
WantedBy=multi-user.target
```
Ordering allows this: autosetup has no Requires on it and has to wait for the same nodes anyway. This unit
delays autosetup by at most the wait time.

## Checkpoint 3: after autosetup
/etc/systemd/system/pcie-snap-post-autosetup.service
```
[Unit]
Description=PCIe link snapshot (after MI50 autosetup)
After=mi50-autosetup.service
[Service]
Type=oneshot
ExecStart=/usr/local/sbin/pcie-link-snapshot.sh post-autosetup
[Install]
WantedBy=multi-user.target
```

## Checkpoint 4: during sustained P2P traffic
Manual: run `sudo /usr/local/sbin/pcie-link-snapshot.sh p2p-load` ~30 s into a sustained P2P/all-reduce run
(owner of the GPU lock starts the workload; the snapshot only reads config space and pp_dpm_pcie once).

## Install (later, when approved)
Copy proposal-link-snapshot.sh to /usr/local/sbin/pcie-link-snapshot.sh (0755), create the three units,
`systemctl daemon-reload && systemctl enable pcie-snap-early pcie-snap-pre-autosetup pcie-snap-post-autosetup`.
Remove the same way after the test.
