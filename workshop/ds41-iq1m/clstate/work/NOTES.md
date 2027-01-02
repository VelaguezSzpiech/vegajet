# UPDATE 100 — handover to dsmoe, clstate stopped 00:27

**No waiting or running clstate jobs. Do NOT requeue s16_1200c, px1 or pm1.** Coordinator cancelled c and px1 before grant; b was cancelled for a stale table. UPDATE 99 overrides all run recipes below. flow owns the router; coordinate M1 overlap with dsdense (clkern handover). Do not combine prepmix with a QA/KV grid that already owns attention mix. Neither prepmix nor pushmix was measured on a card.

**Exact next CPU command:** `cd /srv/dev/projects/ds41-iq1m/clstate/work && ./b/tchainpm && python3 ../../preflight.py "$PWD/b/w4/iq" "$PWD/mod/s4" && python3 -B ../../gate/merge_gate.py ../src $(git -C ../src merge-base iq1m/main HEAD) HEAD`. For real-weight SIMT replay `VJ_STATE_REAL=$PWD/tmp/real/blk.21 nice -n15 ./b/tpm6` (~150 s). Work in your own checkout thereafter. CPU only; no additional card request. Send any eventual ready switch to clmega for their combined test.

- Branch iq1m/clstate HEAD 41cd7ca9, clean; full runner gate PASS tmp/r2gate.log. New `prepmix` bit 25 off by default, M1+6 split rank-zero chain only. QA and KV groups publish first, local mix runs concurrently within the same dispatch. Skip only later attention mix, preserve FFN, patch epoch in nested BatchArgs. CPU mock attention launch count 9→8 M1, 10→9 M6 (tmp/tchainpm.log), one fewer possible cold start/layer, no measured cache misses. Does NOT meet 6–7 dependency target. M3 negative and no split rejected. test_iq_flow_m6, test_iq_p2p_chain_m6, test_iq_prefill_flow_m6 pass (tmp/w4test.log). Real blk.7 and 21 guard pages, both arrival orders, counters, windows and coefficients vs split mix PASS (tmp/r2real7.log, tmp/pm6cpu.log). `mod/s4` 103 gated modules; state hash ec30e801cf4beb498cff68709518e728b35c83b91c842265f78b072682d455f1, strict tmp/m6strict and tmp/prepmix{1,6}.json.log VERIFIED_1TO1. w4 built before committing the same engine diff (b/w4/commit + diff); preflight PASS. Not a live build approval.
- To port onto clmega with old state switches already present: DO NOT merge old ancestry. Inspect `git diff 972dc9d0 41cd7ca9 -- ops/kernels/vj_ds41_iq1m_state.hip ops/kernels/vj_ds41_iq1m_state.hpp ops/kernels/hsaco_gates.txt tests/test_iq_state_m6.cpp proofs/state-prepmix1 proofs/state-prepmix6 proofs/state-pushmix` then apply the core + p2p test changes of 41cd7ca9. Check free switch bit (clmega has different numbering), include proofs and CPU receipts. Commits f1472596, 2d399888, 7d0a1a96, 5ee501ed provide the kernel/test changes. 2d399888 pushmix remains unwired. e5696434 separately adds PATH for every arm's first step and restores arm 0 before reference; avoid applying directly to newer sweep code with offset arm slots.
- ESTIMATE prepmix1/6 188/392 us per step, corrected history zero. clmega asked to defer. Do not book as speed. stp4 was old state primitives only, not these fusions. MEASURED combined mega4 M1 medians @16 13.656→11.044 ms, @1200 16.858→12.929, M6 35.881→30.341 / 42.223→34.653; both FAIL scalar router, cross-arm bit mismatches and M6 @16 all-on self 0/4. No credit or attribution. First isolate parity in the combined build. No-fence packet overlap disproved (stp4); host GTT FFN push overstates TP3; dense v3 slower; no standalone small probes. See TRIALS.md and STATE-DESIGN.md.

# Historical clstate notes (superseded)
Branch iq1m/clstate, based on clmega 441ccc93. All switches in core/ds41_iq1m_switches.hpp, default off.
| switch | replaces | idea |
|---|---|---|
| mix | hc_mix_m6 | 60 groups instead of 120, all loads of a stage at once, last group without per-token load loops, own one-row version |
| posty | post_y_m6 | one 1024-thread group per token: hardware barrier instead of a counter over 40 to 120 groups |
| prep | prepare_m6 | one 512-thread group per token, DPP instead of 76 ds_bpermute, cs read early |
| routerx | bf16_k4_m6 + gtt_pub_m6 | x stays in registers (60 groups, 4 K waves per token pair), publish in the same launch; also compressor projections |
| idxpar | none | index weight projection beside the query projection, overlaps only with nofence |
Kernels: src/ops/kernels/vj_ds41_iq1m_state.hip/.hpp. vj_ds41_iq1m_state_push (FFN y to peers as its own launch) exists, not wired:
decide after router1 (with the router on card 1 the push is on the path).
Bit order is that of the replaced kernels; compile with -ffp-contract=off, every fused multiply-add is written out.
First site of a step (has_post = 0) stays on post_y_m6.
## Tools (work/)
- cc.sh SRC NAME FLAGS: compile one kernel, resources, sizes. dis.sh KERNEL: disassembly.
- st.sh: tests/test_iq_state_m6 (device source on the lane emulator tests/simt, guard pages). VJ_STATE_REAL=DIR/blk.N uses real weights, gg.py OUT extracts them.
- ct.sh TEST..: CPU tests of the engine against obj/ (run build.sh first). build.sh NAME MODDIR, run.sh BUILD NAME POS M REPS ENV.. (needs VJ_DESC).
- probe/: stp.cpp one-card probe old against new (bits, warm and cold time, overlap without barrier), mk.sh, sums.sh.
## Traps
- Asm stores are invisible to the wait counter pass: explicit s_waitcnt vmcnt(0) before any flag.
- vmcnt is in order: put all stores after the last use of a load.
- LLVM turns global stores with SGPR base into 64-bit VGPR addresses and spills: use st()/st4().
## Round 2 — use this first
- Full gate (runner scope): `python3 -B ../../gate/merge_gate.py ../src $(git -C ../src merge-base iq1m/main HEAD) HEAD` PASS, tmp/r2gate.log. 94030149 syncs seven inherited proof corrections from clmega aa2d723d. Do NOT merge old ancestry into clmega. flow owns router.
- CANCELLED before grant: s16_1200b (stale gate reproduced), px1 (queue cancelled, no measurement). Both explained. No repeat of px1 or pm1. clmega asked to defer prepmix (history 0). 7d0a1a96 probe-only M6, exact CPU blk.21 tmp/pm6cpu.log, both compiler receipts tmp/prepmix{1,6}.json.log, tmp/m6strict. No speed or exact job queued for that grid.
- ONLY active job at 00:18: s16_1200c via systemd-run unit clstate-screen3, ID 3ca4f1dc. Do NOT duplicate. `journalctl --user -u clstate-screen3 -n 100 --no-pager` for news and `grep -aE '[quote removed]' cards/s16_1200c.log`. Arm 0 none, 1 nofence, 2 mix, 3 posty, 4 prep, 5 routerx, 6 mix+posty+prep+routerx, 7 nofence+mix+posty+prep+routerx+idxpar. Compare medians within each width/position; check self equality, cross bit equality and scalar ref. Update proofs/state-screen/PROOF.md and send decisions to clmega/coordinator. This is a screen (15 rounds, 14 timed), not promotion. mega4 failures at scalar router with all-on mean check reference carefully.
- w3 e5696434 vs w2: freshly generated gate and linked object includes state_router, dd463e7a staging eviction fix, per-arm PATH during list construction, restore arm 0 before reference. Test tmp/test_iq_prefill_flow_m6.log (same mock backend rollback with switch and back; not GPU proof). Original mod/s2 matches stp4, not new probe-only state kernels. Script screen3.sh dry/run; --dry separately for 16,1200 passes (tmp/w3dry-final.log); pause must be ≥45, NOT 20, and use --no-fallback and VJ_IQ_EXACT=1. state-screen gate 476 us booked/305 us after history M6. Never overwrite queued builds. No changes to main.

## Round 1 (superseded by Round 2)
- stp4 PASS M1..6 (see TRIALS). Coordinator's s16_1200b first admission refused for VRAM not drained, automatically waiting again. Do NOT duplicate. flow confirmed router ownership. clmri corrected router M1/M6 @16 to 0.480/1.057 ms. No basis to enable routerx or idxpar.
- f1472596 prepmix1 probe only. CPU real blk.7 PASS tmp/pmcpu.log (invalid M2 negative control; QA/KV either order; exact coefficients against separate mix, packed, windows and epochs). Object probe/pm/vj_ds41_iq1m_state.hsaco sha256 947482d8a9a4c9ff2e429c185719a1b810a7c4b2823c053841ecbcec1b04f044; ABI 192 B, tmp/pmstrict and tmp/pmgate.log. Cancelled own waiting pm1 (ba04fd9e) after UPDATE 96: 188 us < 200 us. No card result, no standalone retry.
- If faster: first member of PrepMixArgs is BatchArgs for replay. Add kernel to backend cache, name lookup and prepare_m6 epoch patch at ~3155. In enqueue_attn_core launch at prepare site only when split and m=1, use prep_mix_args(pr,*out_hc_mix_args), 62*256. Omit only the later rank-0 attention mix in enqueue_rank_attention (NOT FFN). Require split and selected kernel; no silent fallback. Reserve switch bit with clmega (their bit numbering differs). CPU packet tests then combined run.
- Launch accounting from clstep/work/tl16a and tl1200_cv0 arm0 TSV, P rank 0 excluding BARRIER, 8 identical counts each: MEASURED M1 803/889 kernel entries (683/769 barrier bit set); M6 877/963 (757/843). Exactly 200 state entries each: 80 post, 80 mix, 40 prepare. DERIVED prepmix1 M1 763/849, 160 state entries; barrier count unchanged as eliminated mix had no barrier. 40 fewer potential cold starts, not measured I-cache misses. No claim to reach 6–7 dependencies yet.

- 2d399888 FFN pushmix probe only. CPU tmp/pushcpu.log real blk.21 PASS M1/M6 forward and reverse order; strict tmp/pxstrict, compiler tmp/px{1,6}.json.log. Object probe/px/vj_ds41_iq1m_state.hsaco 193451a7b796d54a7cb19207598c0cb21e7c3f11ac63e1f92f2a848e769b452b. Preflight PASS using probe/pxrun/hsaco_gate.o (rebuilt with CMake). Already submitted ec740b0b (unit clstate-px1); do NOT duplicate. Read cards/px1.log and journalctl --user -u clstate-px1. From work: `systemd-run --user --collect --unit=clstate-px1 --working-directory="$PWD"[quote removed]"$PWD/probe/pxrun/push" "$PWD/probe/px"`. No change in state dispatch count vs embedded push; read STATE-DESIGN.md.

## Historical hand-over (2026-12-24, stopped on the coordinator's order)
NOTHING IS MEASURED ON A CARD: no speed, and no bit comparison of old against new kernels on real hardware. All forecasts are ESTIMATE.
Done on the CPU: device source of all six kernels on the lane emulator, 1..6 rows, random weights and real weights of layers 7 and 21
(activations random): streams, status, flags, prepare, router bit-equal to the written-out reference; y, x2 parts and coefficients
only within 1.2e-7 of the CPU mirror (the mirror uses another order), so their bit equality is what the card run must show.
No access outside a buffer (guard pages). Strict gate PASS (max 63 VGPR, no spill). test_iq_flow_m6 and test_iq_p2p_chain_m6 PASS.
test_iq_prefill_flow_m6 does not compile, the same on clmega 441ccc93 (MockFlowBackend lacks flow6_ws_layout_).
Missing: proof directories with impact block, gate/merge_gate.py, all card runs.
### Run 1, one card, about 1 minute (first; run 2 only if it says EQUAL)
    cd /srv/dev/projects/ds41-iq1m
    VJ_LANE=clstate ./card.sh -d "Checks that the smaller helper programs between attention and experts give identical numbers on one card, and how much faster each one is" -c 2 -t 100 stp4 -- /srv/dev/projects/ds41-iq1m/clstate/work/probe/stp /srv/dev/projects/ds41-iq1m/clstate/work/probe/mod
Read: "MEASURED bits old against new ... EQUAL" and last line "stp PASS"; a DIFF line names rows, site (mode 0 attention, 1 FFN push inside,
2 push outside) and buffer: do not switch that kernel on. "warm"/"cold" = us per launch, cold = instruction caches emptied before.
"behind a spin": no barrier + about 0 means real overlap; if only "no fences" is near 0, hc_mix and idxpar need nofence.
### Run 2, whole step, three cards (screening, 15 repetitions; needs 41 GiB free RAM, run.sh waits for it)
    cd /srv/dev/projects/ds41-iq1m/clstate/work
    VJ_DESC="Compares eight settings of the new small helper programs in whole answer steps at 16 and 1200 tokens of context: speed and identical results" ./run.sh w2 s16_1200 16,1200 1,6 15 VJ_FLOW_ARMS=8 VJ_IQ_SWEEP_REST_MS=80 VJ_IQ_SWEEP_OPTS=none,nofence,mix,posty,prep,routerx,mix+posty+prep+routerx,nofence+mix+posty+prep+routerx+idxpar
Read: lines "MEASURED ARM": median (p25, p75) of an arm minus arm 0 (none); every arm must say "equal n/n" and tokens_differ=0, otherwise it
is not exact. A switch whose median is not lower than none at both row counts and positions stays off.
### Run 3, proof of the winners (rule: 41 repetitions): same command, new name, 41 instead of 15, only the arms none and WINNERS:
    VJ_DESC="Proves the speed gain of the chosen small helper programs in whole answer steps with 41 repetitions and identical results" ./run.sh w2 s41 16,1200 1,6 41 VJ_FLOW_ARMS=2 VJ_IQ_SWEEP_REST_MS=80 VJ_IQ_SWEEP_OPTS=none,WINNERS
b/w2 = commit 840f6e0c with modules mod/s2 (clmega mod/m1 plus vj_ds41_iq1m_state.hsaco).
### For clmega
Merge iq1m/clstate (890a54d0, 21578595, 6e531bda, 840f6e0c and the notes/test commit after it; based on 441ccc93). Kernel folder: rebuild with
buildmod.py, new module vj_ds41_iq1m_state.hsaco (cards 0 and 1). Switches mix, posty, prep, routerx, idxpar: leave off until run 3.
Overlap: routerx covers flow's k4pub idea; keep only the faster one.
