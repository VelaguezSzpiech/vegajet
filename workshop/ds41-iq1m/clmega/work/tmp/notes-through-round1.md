# NOTES of clmega: handover, 2026-12-24
Goal (package P6): one binary with every step fix of packages P1 to P5 behind runtime switches, and card runs that decide which fixes become default. Rules: ../../CLAUDE-LEADS.md, ../../DIAGNOSIS.md. Only clint writes to main/work/staging; nobody writes to iq1m/main; no push.

## Round 1 — 00:35, supersedes earlier entries
- UPDATE 100: clmega inherits clint (overnight/staging only, no iq1m/main or push), clmri, clload and astra. See top of each lane's NOTES.md. No promotion. Staging 1e041ffd. See UPDATE 97–100 / irongate-loop before testing.
- Both mega4 positions FAIL: see TRIALS. Confirmed stale reader offset 573440 vs 622592; 50b67416 fixes the reader and guard. Old binary test failed; new 6/1/6 and short stage PASS. clload V4 has same old reader. Do not book timings. M6@16 IQ2_XS extra cold packet per rank could change expert summation order; no numerical workaround permitted.
- `mega5-both` submitted via user service clmega-r12-repeat-ram, do not duplicate. Command `repeat.sh mega5-both` on immutable b/r12/iq a1efc5cf and mod/m5 (107 gated files). 16,1200 S302 41 rounds incl list recording, M=1,6; arms combined (mega4 minus idxfast per CSA hold), none, kavram, codevram, mix, posty, prep, routerx. Both planar switches OFF to reproduce. `python3 pair.py cards/mega5-both.log` shows per-arm differences vs none, equality vs combined and SELF cold/first/replay (-1=no previous value); no inference of individual parity vs none from two mismatches. Rewind from clint 68d2702c, wrapped 6/1/6 and reused-arm CPU checks PASS. Check clint rewind1200 original log too.
- r12 includes Q1 tables 7a94b9c5 behind VJ_IQ_PLANAR_Q1, CPU real roundtrip tmp/planar_real.cpp 240 blobs (IQ1_S and Q1 combined). r13 07624777 coherent compact pool VJ_FLOW_KA_VRAM=pool with kavram bit, all rank offsets tested. r14 8c1a3826 strict missing kernel and EA bounds guards, tmp/r14-cpu.log and tmp/gate-r14 PASS. No kernel changes from m5. Do not change r12 while queued. Flow new switches held for next build; state_post_y does NOT consume mail0, must resolve before enabling direct_y. Preserve actual slot end in all batch/window paths. No CSA metadata, T6 or idxfast until own PASS. No change of summation order. Direct planar comparison script run3.sh is not the repeat command.

## Earlier round 1 update
- `iq1m/clmega` 99c75c06, work/b/r8/iq with mod/m4. `python3 ../../gate/merge_gate.py ../src overnight/staging HEAD` passes, tmp/gate-r8. Original 44cffe30 retained as local clmega-r7-original. No push. ce5c90a0 registers retrospective P4 and rejected collapse evidence: four missing trailers repaired by replaying the local merges with identical trees (0243f8e2→e5da62da, b07d5d04→ab427ffb, 39c4e44a→de847318, ba67238a→126acce0). Do not merge old ancestry back in. No loader step credit. 0527cfc4 includes clstate real-weight test after stp4 EQUAL; state dispatch unchanged. Both real layers 7,21 passed (tmp/state*.long; allow >120 s each).
- 99c75c06: r7 at 1200 only prints EXACT for the last width, not M=1. r8 checks every requested width using one scalar pass only if narrower recorded windows are byte-identical prefixes. Otherwise refuses and requests separate checks. Built, offline prefix controls, preflight and --dry at 16/1200 passed. No timing-path change.
- Coordinator started BOTH mega4 runs on r7. Do not duplicate. They auto-retried after a not-drained rejection. Pair covers 41 rounds incl list recording, 40 timed per arm. Neither tests dense in-place vs file layout. clint notified. No CSA metadata or new planar integration until independent evidence. clstate s16_1200b has separate screening arms.
- `run3.sh` and `arms3.py` now use r8 direct contrasts, not the old factorial plan. Set VJ_DESC, use systemd-run --user per UPDATE 91; first inspect results, queue, CARD-LOG and time budget. S302. Preserve separate VJ_IQ_LAYER_DUMP diagnostics per clint; clmri wants timeline after clean candidate. No promotion without independent audit. GOAL.md and UPDATE 93 supersede the old speed target.

## Original state
- Tree clmega/src, branch iq1m/clmega, HEAD 44cffe30, clean. Engine work/b/r7/iq is built from it, kernels work/mod/m4 (103 modules + the old attention object csa_m6_f32.v0).
- **No run of this branch has given a timing yet.** No job of clmega is queued or running.
- All switches are off by default. List with owner commit, evidence and expected gain: FIXES.md. Runs: TRIALS.md. Bits: src/core/ds41_iq1m_switches.hpp.
- Names for VJ_FLOW_OPT, joined by +: nofence kavram engram tap rawsel csanew gu1s gu1q hybrid m6z head1 headpar router1 routerrow codevram parcopy unioncache mix posty prep idxfast taskdirect collapse routerx idxpar.
- Fixed at load, not a switch per step: in-place dense layout (always on), loader (always on), VJ_IQ_PLANAR=1 (IQ1_S sum tables; needs its own process).

## Proven and not proven
- MEASURED by others: chain 8e886b4b against 26c75802, one / six rows: 13.75 / 36.90 against 15.0-15.2 / 38.5 ms at 16; 17.09 / 43.21 against 18.9 / 45.3 ms at 1200. clint confirmed the chain exact at 16.
- r7 on the CPU: test_iq_* pass with switches none, 0x1ffffff and 0x1c00000; state and collapse kernels bit-equal; address check test 165 kernels, 0 failures; all 104 kernel files pass vj_hsaco_gate; --dry passes at 16 and 1200. The CPU tests ran before the last commit 44cffe30, which only adds a printout to the sweep; build, --dry 1200 passed after it. The exit code of preflight.py was 0 for the build before that commit; I did not record it for the final one.
- NOT done: the address check over the real argument blocks of every arm on the CPU, which the coordinator asked for. The blocks need real card addresses. Instead a test proves that number fields can never raise an alarm and that a wrong address in any address field is refused. The check itself runs in the first round of each arm on the cards.
- NOT proven on the cards: every switch in the whole step, all-on exactness at 16 and 1200, kavram (its host mapping was fixed here).
- clstep MEASURED that launches without the barrier bit never overlap on our queue: expect about 0 from nofence, parcopy, idxpar.
- merge_gate.py FAILs for four commits without a Proof line: 0243f8e2, b07d5d04, 39c4e44a (clstep) and ba67238a (clload). They came in with merges; their owners have to supply the proofs before clint can merge.
- clload reports that gate/parity.py fails at 16 (one row, layer 36) on base 0243f8e2 with clstep's kernels. 0243f8e2 is in this branch, so look at that check first.

## Open steps in order
1. Queue one safe run per position: everything on against everything off, 41 alternating rounds, one and six rows, exact check. Each command waits for the cards and then prints the table; setsid keeps it alive when the shell ends:
   `cd /srv/dev/projects/ds41-iq1m/clmega/work && setsid nohup ./run4.sh r7 mega4-p16 16 > tmp/mega4-p16.out 2>&1 < /dev/null &`
   `cd /srv/dev/projects/ds41-iq1m/clmega/work && setsid nohup ./run4.sh r7 mega4-p1200 1200 > tmp/mega4-p1200.out 2>&1 < /dev/null &`
   router1 and routerrow are left out of the all-on arm: this branch has the one-row router without flow's cache and wait fix 7595e7d4.
2. Read the result (below). Exact and faster at both positions: send clint the commit and the switch list. Not exact or not faster: step 4 finds the switch.
3. Merge what has arrived: flow 4e367a9f (router fix; needs the new bf16 kernel, so rebuild), csa VJ_FLOW_CSA_VRAM_META (forecast by csa 1.2-2.0 ms at six rows, the largest open item), csa eb769102 (t3v2). csa itself found IDX_SEL_FAST not worth it; flow withdrew ROUTER_K4_PUB. These read their own VJ_FLOW_* variables: give each a bit in the switch word (25 and up are free), otherwise the sweep cannot change them between arms.
4. Factor run: `./run3.sh r7 mega5-p16 16` (arms3.py: 16 arms give the effect of each group, then sets on top). First remove the router sets from B in arms3.py unless step 3 is done. A round is one step pair per arm.
5. Sum tables: `./planar_ab.sh r7 GGUF REPS` compares VJ_IQ_PLANAR 0 and 1 in two processes of one job. It still uses arms2.py. clunlock has its own runs st16-off and st16-on in the queue: read those first.
6. Better placement from clmri: clmri/work/real/S315_all.place, see clstep/work/INBOX.md.
7. Report per switch to the owners (INBOX.md of their lane), forecast against measurement to clgate, one line per proven result in OVERNIGHT_REPORT.md.

## Build
- Engine: `./build.sh r8 $PWD/mod/m5` compiles src into b/r8 with two processes.
- Kernels: `SRC=$PWD/../src GATEBIN=$PWD/gbuild python3 buildmod.py m5` builds and gates every kernel. If hsaco_gates.txt changed, first `cmake --build gbuild -j2 --target vj_hsaco_gate`. Then copy mod/m1/vj_ds41_iq1m_csa_m6_f32.v0.hsaco into the folder and append its line `sha256 bytes name` to SHA256SUMS.
- Pointer table, after any kernel or argument change: `python3 ptrtab.py ../src/core/kernarg_pointers.inc mod/m5 </dev/null`, then rebuild the engine and run tests/test_iq_kernarg_check.cpp.
- CPU tests: `./cpu_tests.sh` (about 5 minutes). New switch bits need a wider mask in that script.
- Merge gate: `python3 ../../gate/merge_gate.py $PWD/../src 8e886b4b HEAD`. Commit identity "VegaJet Coordinator" <vegajet@local>.

## Reading a run
- cards/NAME.log is the log, cards/NAME.eval the table (`python3 pair.py LOG` for run4, `python3 arms3.py POS LOG` for run3).
- run4: arm 0 is all on, arm 1 none. Negative paired difference = all on is faster; the interval must not contain 0. "equal n/n" compares the logits with arm 0 bit for bit. EXACT covers arm 0 only.
- "ARM LAUNCHES" shows for each arm which kernels differ from the first arm, launches of twins and launches without barrier. A switch without any difference there had no effect on the kernels; kavram, codevram and headpar do not change kernel names (codevram shows as twins, kavram and headpar not at all). This printout has never run on a card.
- 16-arm plan: effects of single groups are clean, pairs are mixed with other pairs.

## Traps
- ADDRESS CHECK FAIL stops the run. mega3-p16 stopped on a false alarm; the check now knows the field types. A new message is to be taken seriously. Never switch the check off.
- collapse replaces flow_m6_finish; flow's window copy sits in that call. 39c4e44a keeps the normal finish when both are on.
- A switch read at load does not change between arms.
- Device::alloc_vram does not map for the CPU; use alloc_vram_host. m6_step stops under VJ_IQ_PLANAR=1 by design.
- At 1200 the tool refuses pauses under 45 s. Old loader 133 s until the first step; clload MEASURED weights 106.3 -> 71.5 s with the new one.
- card.sh needs -d with one plain sentence; the run scripts carry it.
- I rewrote three of my newest commits to give the revert its Proof line. iq1m/clload had already merged the old ones (645f9f2f and later). Contents are the same up to the pointer table; merge clload normally and expect the old revert to show up as a FAIL in the gate.
- Superseded: run.sh, run2.sh, arms.py, arms2.py (still used by planar_ab.sh), builds r1 to r6.
