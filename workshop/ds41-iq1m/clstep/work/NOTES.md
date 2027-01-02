# clstep notes (lead: time of the step outside the kernels)
- src = flow's two commits (9ac93dcb chain over 40 layers, 8e886b4b prebuilt lists) + step timeline (measurement only, off by default).
- Tools: build.sh, run.sh (whole step), arms.py (copy as b/X/iq next to iq_bin: several env arms in one grant, passes stop signals on), crit.py (critical path), lb/ (cost of one launch, one card).
- GPU timestamps run at 25 MHz (MEASURED with the clock ioctl), not 100. With barrier packets the start stamp equals the end of the previous packet: launch cost and instruction fetch sit inside the "busy" time.
- MEASURED (clmri trace a, base 26c75802, pos 16, one row, mean of 5 traced steps of 15.7 ms): rank 0 busy 13.81 ms in 794 launches; ranks 1/2 12.0 ms in 560, of which 3.3 / 2.8 ms waiting for flags.
- Suspect 1: one-workgroup kernels take 13-20 us (prepare_m6, compress_kv, compress_ikey), a warm trivial one about 4 us. Kernel code sits in host memory (GTT). VJ_CODE_VRAM=1 puts it in card memory; no lane script sets it.
- Critical path (crit.py, parts add up to the step exactly). Pos 1200 minus pos 16: one row +3.75 ms = CSA and shared Down before hc_mix +1.17, dense q5k (moved from the peers to rank 0) ~0, csa union +0.48, post_y +0.52, wave_score +0.39, bf16 idx_q +0.32, router bf16_k4 +0.21, idx_select +0.19. Six rows +6.4 ms = CSA +2.6, union +0.97, wave_score +0.85, bf16 idx_q +0.58, routed GU +0.35.
- hc_mix_m6 has no barrier bit but its start stamp equals the end of CSA / shared Down in every layer: 0.72 ms (one row) and 2.18 ms (six rows) of the path. Test: VJ_FLOW_OPT bit 0 drops its fences.
- VJ_IQ_SWEEP_OPTS=0,1,2,3 alternates VJ_FLOW_OPT values repetition by repetition and compares all logits bit for bit. Bit 0 = no fences on launches without barrier; bit 1 = prebuilt arguments in card memory (needs VJ_FLOW_KA_VRAM=1).

## State 12-24 22:50 (read this first)
- HEAD d1ea5a21 = clmega 82fdb038 merged + switch `collapse` (bit 24, core/ds41_iq1m_switches.hpp). Build b/t9 with mod9 (clmega m1 + collapse object). Tag clstep-pre-merge = b07d5d04, whose raw bit 0x2000 means router-row in the merged tree: never merge it alone.
- Bits are owned in ds41_iq1m_switches.hpp. clstate uses 17 to 19. Old numbers in this file (1, 4, 8, 0x1000) are now nofence, engram, tap, parcopy.
- NO switch of this lane has a measured step gain yet. op16_cv1 aborted at arm 2 (arguments in card memory not CPU-mapped; fixed by alloc_vram_host). op16b and op1200b ended 22:45 with rc=1 and an empty log, reason not known, nothing measured. clmega's queued runs mega2-p16 / mega2-p1200 carry the arms; read their TRIALS.md.
- finish_in_chain (collapse) has never run: the CPU test doubles do not reach it. First card run must compare all logits.
- test_iq_prefill_flow_m6: test_device_weights_and_large_engram aborts on the base 8e886b4b too. It is skipped only in the private copy t/tt9.cpp, not in the repository.
- Missing for a merge: 41 alternating reps at 16 and 1200 for one and six rows, VJ_IQ_EXACT, proof with "block" entries, merge_gate.
- Build now b/t10 = 39c4e44a (collapse keeps the normal finish while VJ_FLOW_NEWWIN_BATCH is on).
- Refuted: overlap by leaving out the barrier bit, flag waits instead of barriers, queue arguments / packet ring in card memory. Do not try again without a new cause.
- Next: (1) result of clmega's repeated combined run for kavram, engram, tap, collapse, codevram; (2) kavram forecast: about 620 of 820 launches per one-row step on card 0 are prebuilt; at 0.3 to 2.6 us each that is 0.2 to 1.6 ms, ESTIMATE, wide because the group count per launch differs; (3) fewer launches is the only other way to lower launch cost.
