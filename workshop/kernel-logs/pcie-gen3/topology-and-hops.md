# Topology and per-hop link state (task 2), captured 2026-11-23 ~21:44 (boot 0, Gen1 boot, idle)

Sources: lspci-tree.txt, lspci-nn-40bus.txt, sysfs-paths.txt, lspci-vv-<bdf>.txt (one per hop),
hop-link-summary.txt, aer-counters-and-sysfs-link.txt, pp_dpm_pcie-current.txt.

```
GPU0 (x8 slot): 40:01.3 root port (AMD GPP 1022:1453) -> <pci-43> Vega20 SWUS (1002:14a0) -> <pci-44> SWDS (1002:14a1) -> <pci-45> GPU (1002:66a0)
GPU1 (x16 slot): 40:03.1 root port (1022:1453)         -> <pci-46> SWUS (1002:14a0)        -> <pci-47> SWDS (1002:14a1) -> <pci-48> GPU
sysfs: /sys/devices/pci0000:40/<pci-40>/<pci-43>/<pci-44>/<pci-45>
       /sys/devices/pci0000:40/<pci-40>/<pci-46>/<pci-47>/<pci-48>
```

| link | kind | LnkCap (both ends) | LnkSta now | LnkCtl2 target | EqComplete |
|---|---|---|---|---|---|
| 40:01.3 <-> <pci-43> | PHYSICAL slot link (GPU0) | 8GT/s x8 / 16GT/s x16 | **2.5GT/s x8** (<pci-43> "downgraded") | 8GT/s / 16GT/s | + / + |
| <pci-44> <-> <pci-45> | GPU-internal | 16GT/s x16 | 16GT/s x16 | 16GT/s | + |
| 40:03.1 <-> <pci-46> | PHYSICAL slot link (GPU1) | 8GT/s x16 / 16GT/s x16 | **2.5GT/s x16** | 8GT/s / 16GT/s | + / + |
| <pci-47> <-> <pci-48> | GPU-internal | 16GT/s x16 | 16GT/s x16 | 16GT/s | + |

(LnkSta of a SWUS describes its upstream, physical link; LnkSta of a root port describes its downstream link,
the same physical link. LnkSta of <pci-44>/<pci-47> and <pci-45>/<pci-48> describe the internal virtual link.)

- Slow hop: the physical motherboard-facing links 40:01.3<-><pci-43> and 40:03.1<-><pci-46>, both at 2.5 GT/s;
  widths are full (x8 slot / x16 slot). The GPU-internal links run at 16 GT/s x16 and are not the bottleneck.
- The kernel names 40:01.3 / 40:03.1 as limiting because pcie_bandwidth_available() walks upward from the
  device and replaces the limiter on ties (`next_bw <= bw`, drivers/pci/pci.c v7.0 line ~5946), so the root port
  wins over the equally slow SWUS. It names the root port of the slow physical link; it does not mean the root
  port is the cause.
- Root ports: LnkCtl2 target 8GT/s, EqualizationComplete+, EqualizationPhase1+ (no Phase2/3 shown by lspci),
  LnkSta TrErr- Train- DLActive+ BWMgmt- ABWMgmt-, LnkCtl BWInt+ AutBWInt+ (bwctrl driver active), LaneErrStat 0.
  Caveat: target 8 GT/s and EqualizationComplete+ are sticky status bits set by the last
  equalization; they carry no timestamp and do not show if or when a Gen3->Gen1 transition happened. An
  EqComplete+ link sitting at 2.5 GT/s fits both "never left Gen1 after POST" and "trained Gen3 and then dropped".
- AER: root ports 40:01.3/40:03.1 have no AER capability (no aer_* sysfs files). All other hops: every
  aer_dev_correctable/fatal/nonfatal counter is 0. CESta on <pci-43> and <pci-46> shows only AdvNonFatalErr+
  (no RxErr/BadTLP/BadDLLP/Timeout); UESta clean everywhere.
- BARs: <pci-45> BAR0 32 GB at 0x48000000000, <pci-48> BAR0 32 GB at 0x49000000000 (Resizable BAR current size 32GB),
  BAR2 2 MB each. Both 32 GB BARs confirmed.
- pp_dpm_pcie (single read each): card1/<pci-45> `0: 2.5GT/s, x8 80Mhz *`, `1: 8.0GT/s, x8 773Mhz`;
  card3/<pci-48> `0: 2.5GT/s, x16 80Mhz *`, `1: 8.0GT/s, x16 773Mhz`. Level 0 active at idle.
