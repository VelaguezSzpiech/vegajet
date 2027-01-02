# 2026-11-23 22:45 host freeze during queued GDN runs (boot 83777ffa)

Timeline (local time)
- 22:44:13 g1_wy launched (incumbent WY, --gdn-state-dump, dispatch journal on). Same binary and same upload dispatch
  sequence as g0_seq, which completed at 22:44:10.
- 22:45:37.67 GPU 1 (<pci-48>): SQC (inst) no-retry page fault at 0x0000ffffffbf0000 (driver trap-handler region),
  76 % through weight upload. Only kfd_memcpy_u32 had ever been dispatched (10,778 dispatches). GPUs at 25-30 W, 38 C.
- 22:45:43.99 mi50-guard latched "[<pci-48>] telemetry loss (3 consecutive failed reads)" = driver GPU reset in
  progress (same 4 s fault -> reset pattern as 22:25). Host still alive here (file was fsynced).
- after 22:45:44 nothing persisted; machine power-cycled, next boot 22:47:52.

Ruled out: OOM / memory pressure (54 GiB free, no OOM or lockup lines), candidate prefill kernels (none dispatched),
subagent GPU access (transcript shows only greps and offline hipcc builds), thermal/power, ppfeaturemask (same value
for the last 8 boots).

Why it hung this time: 9 earlier driver GPU resets since 11-21 (incl. 22:25 and 22:27 today) did not hang the host.
The only host-side difference on this boot was `trace_event=pci:pcie_link_event tp_printk` on the kernel cmdline
(PCIe investigation). A GPU reset drops and retrains the link, which fires that tracepoint to the console from
interrupt context. Not proven from logs (they end at the fault); it is the single differentiator. Removed from the
boot config; current /proc/cmdline is clean.

Open: what raises the trap entry. Same address as the 22:25 fault that had been attributed to the FA2 kernel; that
attribution is now doubtful (this run never left upload). Trap entry means a queue preemption/eviction request reached
a running wave and the trap-handler page was not mapped. Next diagnostic when GPU work is re-authorised:
amdgpu debug_evictions=1 (runtime-writable) on a control run, tracing off.

Fixes applied: gpurun.sh host-safety gate (exit 95): no launch with trace_event/tp_printk/active trace events, no
launch on a boot that already logged an amdgpu fault/reset; sync before launch; gpuqueue.sh cancels on 95.
