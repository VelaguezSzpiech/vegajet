# Post-boot runbook (same-mask warm reboot issued 2026-11-23 from boot 48a35097, mask 0xffffffff)
Authorised by the owner: this one recovery reboot and ONE guard rearm after the checks pass. 0xfffffffb stays for a later boot
(fragment saved as /root/62-mi50-blueprint.cfg.staged-fffffffb). If a control faults or the guard trips again: leave the
latch set and end GPU work for that boot.

Tools (durable): $MNT/coding/projects/vegajet/.claude/tools/{gpurun.sh,gpuqueue.sh,latch.ack}; run logs go to
~/local-ai/results/vegajet-runs/. Always export VEGAJET_VRAM_QUARANTINE=0:8192+512. Bench command:
  ./build-gpu/vegajet bench $MNT/ai-active/LocalAI/models/ornith122b-ad-d4/Ornith-122B-AD-D4.gguf --tp 2 --hsaco-dir build-gpu/hsaco -n 128
The link sampler script was in the session scratchpad (may be gone): copy at
~/local-ai/pcie-gen3-evidence/p2p-under-load-20261123/linksample.sh.

1. Capture (before anything else):
   E=~/local-ai/pcie-gen3-evidence; T=$(date +%Y%m%dT%H%M)
   sudo journalctl -k -b -o short-monotonic | grep -E 'pcie_link_event|limited by|amdgpu 0000:4[58]:00.0: (enabling|\[drm\] ATOM)|Virtual CRAT' > $E/trace-boot-$T.txt
   sudo cat /sys/kernel/tracing/trace > $E/trace-buffer-$T.txt        (not trace_pipe)
   ls $E/snapshots/   -> early / post-amdgpu-pre-autosetup / post-autosetup files of this boot
   Decode: reason 1 = ADD_BUS, 3 = BWCTRL_IRQ; cur_bus_speed 20 = 2.5 GT/s, 22 = 8 GT/s. Ports <pci-40> (GPU 0), <pci-40> (GPU 1).
   No early event -> record "unknown". Record previous-shutdown type and the gap between boots (journalctl --list-boots).
2. Un-stage the one-boot pieces: sudo rm /etc/default/grub.d/64-pcie-link-trace.cfg && sudo update-grub;
   sudo systemctl disable pcie-snap-early pcie-snap-pre-autosetup pcie-snap-post-autosetup (keep the script for the p2p-load snapshot).
   Verify grub.cfg: ppfeaturemask=0xffffffff, vm_fragment_size=9, no vm_block_size / vm_size / noretry.
3. Checks: cat /sys/module/amdgpu/parameters/ppfeaturemask; both GPUs (<pci-45> x8 slot, <pci-48> x16); mi50-guard + vifted
   active, fan/blower telemetry in their journals; power1_cap 200 W; MCLK 1080 / 1140; autosetup journal shows pp_table + HBM2
   straps applied (GPU 0 stock 7500/350); fresh RAS baseline of all six blocks on card1 and card3; BAR0 32 GB each.
4. Rearm ONCE after 3 passes: mv ~/local-ai/run/TRIPPED ~/local-ai/run/TRIPPED.cleared-<ts> && sudo systemctl restart mi50-guard;
   then write the new acknowledged point: printf '%s\n\n' "$(date +%s)" > .claude/tools/latch.ack
5. Clean control (fresh processes): `vegajet doctor`; `vegajet soak --seconds 20 --gib 4`; `vegajet soak --p2p --gib 4` with the link
   sampler (compare 1.61 GB/s each way, 2.5 GT/s x8 / x16); `sudo pcie-link-snapshot.sh p2p-load` during it; `--bench-ar`
   (11.8 us FP16); then the full bench with NO experimental flag: expect pp2048 ~281 tok/s (7.29 s), raw ~8.7 ms, MTP ~120, 0 faults.
   The working tree is exactly 47f8eed (experimental prefill wiring is in `git stash` and in uncommitted-wiring.diff here).
6. Diagnosis + recovery: see OFFLINE-DIAGNOSIS.md. Standalone harness, one job in flight, flushed submit/complete records with
   rank, sequence, symbol, shape. Order: known-good dispatch -> one-instruction probes (v_pk_add_f16, v_dot2_f32_f16) -> FA2 vs
   reference. GDN candidates first if FA2 stays unresolved; GEMM needs its buffer_load addressing checked or replaced.
7. Then: two-chunk GDN carried-state check, integrated winners, 256/512 prompt chunks, single MoE grouping, Gate/Up DOT8 A/B,
   verify breakdown, shared dispatcher (owner's brief of 2026-11-23, goal 2,000 tok/s uncached pp2048 = 1.024 s).
