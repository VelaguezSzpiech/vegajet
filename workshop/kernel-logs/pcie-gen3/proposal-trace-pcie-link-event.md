# PROPOSAL ONLY (not applied): one-boot pci:pcie_link_event capture

Availability (trace-pcie-link-event-availability.txt): `pci:pcie_link_event` is in
/sys/kernel/tracing/available_events, its format file exists (ID 1404), the symbols are in
System.map-7.0.0-43-generic, and CONFIG_EVENT_TRACING=y, CONFIG_BOOTTIME_TRACING=y. Boot-time enabling with
`trace_event=` happens at early_initcall time, before PCI enumeration (subsys/fs initcalls), so the
PCIE_ADD_BUS event for the root-port buses at ~0.33 s is captured.

## The one-boot change
GRUB menu shows for 3 s (GRUB_TIMEOUT_STYLE=menu, GRUB_TIMEOUT=3). For one boot only, without touching any file:
press `e` on the first entry and append to the `linux` line:

    trace_event=pci:pcie_link_event tp_printk trace_buf_size=1M

then Ctrl-X. `tp_printk` also sends every event to the kernel log, so it lands in the journal
(`journalctl -k -b`) with monotonic timestamps and survives the next reboot even if nobody reads the ring
buffer. The event is rare: one per bus at enumeration, one per bwctrl enable, and one per speed change.

Alternative if GRUB editing is impractical (needs a file write plus update-grub, so the user has to approve it):
/etc/default/grub.d/64-pcie-link-trace.cfg containing
`GRUB_CMDLINE_LINUX_DEFAULT="${GRUB_CMDLINE_LINUX_DEFAULT} trace_event=pci:pcie_link_event tp_printk trace_buf_size=1M"`,
then update-grub. Delete the file and run update-grub again after the test boot.

Note: grub.cfg already stages amdgpu.ppfeaturemask=0xfffffffb (running: 0xffffffff), so the next normal boot is
ALSO a mask-change test. The tracepoint is observe-only and can share that boot. If the GRUB `e` route is used,
the line being edited already contains 0xfffffffb. To keep the mask constant, change it back to 0xffffffff in
the same edit.

## Saving after boot (read-only)
    sudo journalctl -k -b -o short-monotonic | grep -E 'pcie_link_event|limited by|amdgpu 0000:4[58]:00.0: (enabling|\[drm\] ATOM)' > ~/local-ai/pcie-gen3-evidence/trace-boot-$(date +%Y%m%dT%H%M).txt
    sudo cat /sys/kernel/tracing/trace > ~/local-ai/pcie-gen3-evidence/trace-buffer-$(date +%Y%m%dT%H%M).txt   # plain read; do not read trace_pipe (it consumes events)

## Decoding (running kernel's definitions)
Print format: `<port_name> type:%d, reason:%d, cur_bus_speed:%d, max_bus_speed:%d, width:%u, flit_mode:%u, status:<flags>`
- port_name: name of the bus's bridge device (e.g. <pci-40> = GPU0 slot root port, <pci-40> = GPU1 slot,
  <pci-43> / <pci-46> for the SWUS side if reported).
- type (include/uapi/linux/pci_regs.h, PCI_EXP_TYPE_*): 4 = Root Port, 5 = Upstream switch port, 6 = Downstream switch port.
- reason (drivers/pci/pci.h:634 `enum pcie_link_change_reason`, from src-v7.0/drivers_pci_pci.h; not shipped in
  the headers package): 0 PCIE_LINK_RETRAIN, 1 PCIE_ADD_BUS, 2 PCIE_BWCTRL_ENABLE, 3 PCIE_BWCTRL_IRQ, 4 PCIE_HOTPLUG.
- cur_bus_speed / max_bus_speed (include/linux/pci.h `enum pci_bus_speed`, from
  /usr/src/linux-hwe-7.0-headers-7.0.0-43/include/linux/pci.h, printed as decimal):
  20 (0x14) = 2.5 GT/s, 21 = 5.0, **22 (0x16) = 8.0 GT/s**, 23 = 16.0, 24 = 32.0, 255 = unknown.
- width: negotiated lanes (LnkSta NLW).
- status flags (LnkSta bits): LT = 0x0800 link training, DLLLA = 0x2000 DL active, LBMS = 0x4000 bandwidth
  management status (speed/width changed by software-directed retrain or reliability downshift), LABS = 0x8000
  autonomous bandwidth change.
Reference: https://kernel.org/doc/html/v7.0/trace/events-pci.html

## How to read the result
- ADD_BUS (reason 1) on 40:01.3/40:03.1 with cur_bus_speed 20 means POST left the link at Gen1 (the expected
  Gen1-boot case). 22 means firmware trained Gen3.
- Any later BWCTRL_IRQ (reason 3) shows a runtime speed change with a timestamp. Correlate it with
  amdgpu init (~10 s), the autosetup pp_table writes (~16-20 s) and P2P load. 22 followed by 20 with LBMS set
  means the driver/SMU or a reliability downshift took the link from Gen3 to Gen1. This is the timestamp the
  sticky LnkCtl2/EqualizationComplete bits cannot give.
