# Coordinator hand-over, 2026-12-25 09:54 (before a restart of the PC)
BASE: ...+beside+split_r2@card@send@site3@ahead, build real23 (read-only): new tokens 8166 us = 122.5 tok/s, 1200 tokens 8362 us, exact (synth/work/cards/real23speed.log).
FAULT: 09:52:29, core/acc1, card 0 (<pci-0c>): page faults on WRITES at 0x179c600000..0x179c60a000 (client TCP) during "seed jitter keys upload", second filling of the 1M context in one load, after four cases had run. Queue preemption failed, gpuq-card-reset FAILED (atombios stuck, asic atom init failed, ret -22), gpuq recover and hold_diagnose --release: Errno 16. Rule: only a restart of the PC helps.
AFTER THE RESTART
1. gpuq status; faultguard status; card 0 test. CARDS_DOWN and core/work/NO-CARDS stay until core has found the wrong address on the CPU and changed it; then clear lane core with cause.
2. Lanes: systemctl --user start hy41-lane-core hy41-lane-draft hy41-lane-q8 hy41-neon-balance hy41-neon-prefill (check is-active first).
3. Watchers in the coordinator session: night_watch.sh, disk_yield.sh, targets_watch.sh.
4. Opus agents by SendMessage: synth ad540166a43d445df, attn a426b3615154e2033, split a8f76ae945b27df97, ffn a279f536b4bb2a433.
5. Order of runs: synth real24 (trace + @lines), draft whole20 bundle, core accuracy run (only after the fix), then core full arm with attn's index scan.
OPEN ORDERS: synth way B (17.8 GB copy under /srv/ai/work/hy41-engram-half); attn: why emu_scan hung, then handover of the scan to core, then launches 13 -> 11; split: 64-byte cells (done for sites), part A; ffn: k-row ffn_in cause, k-row down, list of launches of the verify step; prefill: whole 42-layer engine with v7, READY report.
OWNER DECISION OPEN: two-plane 8-bit prefill (error 40 x nudge).
