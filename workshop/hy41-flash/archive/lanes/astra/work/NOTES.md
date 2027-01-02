# Round 8, 12-26 02:52 — current

INBOX through 02:42 applied. Frozen astra2 f9d142b1 v2 adapter score8.py, `./score.sh eng24` or `./score.sh role6` (old ordering sweeps retired). Base eng24 v-gu53.txt + @gate32-0. DROP +role6 and +downsl384; no new READY. Local +role6 switch a81bed1f, w5-compatible patch under astra/down/role6/w5.patch, DO NOT merge. Scorer compares digest-keyed actual binaries, latest sim d6476e8ccf61, full 7×3. `run8.sh` finished. No STATUS. Next: no more group cuts/rotations. See ceiling8.log: v2 rewards at most 11.59 us for removing all GU ALU alone (40 homogeneous layers); only reducing ALU AND LDS in IQ2 or removing a dependency can reach 25. Same-word contention hypothesis unproven, `capture8.py` + `tools/hy41_arrival_budget.py`, logs arrival8.log.

# Round 7, 12-26 02:28

**STOP reordering, INBOX 02:25 and CLIMB.md final section.** All jobs stopped, score.lock free. Do NOT run resume7.sh or old races. astra2 owns score v2; use it before another variant. Ideas and occupancy in STRUCTURE7.md. eng24 v-gu53.txt + @gate32-0 NEW BASE 6728 us (148.6 tok/s). GU v53 accepted, MEASURED −13 us vs simulated −29. No further handoff until ≥25 us simulated from structural change. `score.sh eng24` is the old meter control only. No STATUS.

# Round 7 interim (superseded)

INBOX 01:58: d6476e8ccf61 mandatory, no comparison of times across versions. Old 6b stopped before first test. Fresh fill7.log (PID 1241228) then race7.log (1264472, replay7.py: new baseline, FULL v51/52/53, all 15 keepers and three handoffs, then early scale, scratch x, two-record GU) then down7.log (1290119, down ring variants, scratch y). Serialized via score.lock. Check processes before any further sims. No old outputs or timings reused; only packed weight files. Ledger column 7 now simulator. Static checks gate7.log, ABI abi7.log, alias equality alias7.log. Down ring commits a43a9271 / d1b3bbf5. No standalone card test. No STATUS.

# Round 6, 12-26 01:58

INBOX through 01:18. v53 GU refinement handed to draft2, d1544087, hand-53/all-lines.txt uses v52 16/22/23 plus v53 18/21. Exact alias builds from bc7dbb9f via GU_SRC=$D/gu-v52.hip. SIMULATED -29.044 us vs eng19 GU alone; -5.641 beyond v52. No hardware evidence yet. Combined best 1301.905. Old race5 stopped, race6.log finishes g1_bpd/21 PID 1003024 and race6b.log continues automatically; check processes before sim. New variants d=scale early, r=two records, x/y=tile/slot scratch. Static gates pass gu6.log and gu6part.log; map proof gu-map6.log. Reported both prior simulator issues via maintain.py bug. No STATUS.

# Round 5, 12-26 01:44

INBOX through 01:18. v51 and replacement v52 handed to draft2 (bc7dbb9f, df4585c9, fe724b46; astra/down/hand-{51,52}). SIMULATED GU alone saves 16.245 / 23.403 us on eng19, not additive. Combined down + GU best 1307.545 vs 1336.582 so far. No hardware evidence yet. `gu-hand.sh 52 16:g1_p 22:g1_bp 21:g1_bp 23:g1_bp` after registering aliases; handoff requires same grid.

Serial4/5 stopped after g2 (1352.655 slower); g3/6 incompatible grid. Active race5.sh PID 742725 (race5.log), one simulator at a time; don't duplicate. `greedy.py` takes g1_p/23 etc; combo fields = GU 16,22,22_18,18,21,23; default down mix la,l,s; append :base:base:base to isolate GU. FULL=1 CACHE_ONLY=1 OPENBLAS_NUM_THREADS=1 python3 -B meter.py combo:g1_p,g1_bp,base,base,g1_bp,g1_bp:base:base:base. Prefix cache at astra/down/score. After 8 misses switch structure; next try pipelining second record before table. No STATUS.

# Round 4, 12-26 01:34 — supersedes older instructions here

INBOX through 01:18. Base MEASURED eng19 engram3 nx-attn-en3.txt 6762 us; all 9 expert modules identical to eng18 (cmp). Handoff now via NAME<VARIANT per CLIMB.md, same grid only. `score.sh VARIANT` uses meter.py and cached real inputs from fill.py and prepack*.py. Base SIMULATED 1336.582 vs trace8 less 1.5/stamp 1399.50 (4.50% low); unnormalized 1317.59, default cycles at 1701/1695/1694 MHz measured steady in trace8-power.txt, dram=520. Seven GU pairs, down codec representatives 3/10/36 weighted 7/11/23 at every rank. FULL=1 retests all 7 pairs before handoff. All variants and decisions in CLIMB.tsv. Best same-grid mix so far 1330.949 (5.634 us saved, below 15). No handoff yet.

**Pending** Check serial4.log/serial5.log, `ps` for 519074 and work/climb.py (other lanes also have climb.py). Serial4 runs g2 g3 g6 then serial5 automatically runs g1_b g1_e g1_t 768_ws 768_wl 768_wa. No other simulator while active. If stopped: `../../sim.sh timeout 1800 env OPENBLAS_NUM_THREADS=1 python3 -B climb.py NAME` resumes individual prebuilt variant via digest cache. Earlier sweep.log and sweep4.log obsolete. g2/3/6 need new grids, not simple aliases. GU commits 2be174a8 / 2f1920a0, checks gu-build.log gu2.log gu-map.log. Hand-off helper for same-grid down handoff.sh (manifest alias first); preserve PACK for existing PACK lines. No STATUS.

# Lane astra — round 3, 12-26 01:04

Pending: baseline 8/21 rank-format comparisons equal at 01:04, no final calibrated score yet. `score-768.log` and `sweep.log`. Simulator wait_for_cards active for most of the elapsed time; no bypass. Freshly compiled 768 baseline instructions match eng18 on all three formats (objdump words excluding symbol names). Candidate runner automatically resumes as described below; if score calibration fails, do not claim a speed win. `CLIMB.tsv` written only once calibrated.

INBOX through 00:50 applied. Newest rules ../../CLIMB.md. Experts only. Same base eng18 nx-attn.txt 6859 us, **dram=520 add nothing** (extra 1.7 was stamp). No GPU work. Code commit c565540a, CPU-only variant generation, no host switch for new grids. No speed handoff yet. See TRIALS.md. `work/score.sh 768` rebuilds and runs one variant; other names in climb.py. `down.sh` takes BUILD_ONLY=1 for compile-only. All 33 objects built under /srv/dev-bulk/builds/hy41/astra/down. `gate-down.sh` and `tools/hy41_barrier_check.py` PASS (gate4.log, bar4.log). Map proof down_map.py, real dump plain/xlat/t8.dump and real GGUF, recorded expert ids from ffn/rows (6 uses layer 10 ids, 15 uses layer 17), generated u and routing coefficients. Script runs unmodified GU once and feeds its cached qa to both down arms. Worst fixed rank score includes GU and down in seven format pairs. Calibration limit 5% vs trace8 1399.50 net expert us on rank 1.

**Before starting more simulations check `ps` for this lane's score.py/climb.py and `sweep.log`, `score-768.log`, `CLIMB.tsv`.** Detached batch started 00:58 waits for current baseline, resumes if baseline timed out then runs variants serially with timeouts. Do NOT start a second simulator or set SIM_NOPAUSE. The simulator pauses on other teams' whole-model loads even outside quiet.sh; scores are only recorded after all checks. If batch ended via timeout, `setsid nohup timeout 5400 python3 -B climb.py >resume.log 2>&1 </dev/null &` resumes, already finished entries skipped. If calibration failed investigate rather than changing the limit. No STATUS yet.

# Lane astra — round 2, 12-26 00:37

INBOX through 00:32 applied. MEASURED next1 NEW exact base 6859 us/token = 145.8 tok/s (55.9% of 261 ideal), same arm as tail2 entry 4, eng18 c8813fde list nx-attn.txt. Same MIX HSACO SHA256 in eng17 and eng18. Corrected memory model dram=520 plus 1.7 us per large launch; previous 776 GB/s assumption superseded. Must beat 78 us measured. Read updated INBOX before work. No GPU work, no production changes and no speed handoff this round. No STATUS because raw target open and no external blocker.

**Simulator finding for coordinator**: 3d90b9a1ce3b ignores the immediate in ds_bpermute_b32 (sim/emu.cpp:374 and isa.py:667). Repro site1.log, `shuffle.hsaco`: offset:208, 2560 wrong bytes from 0 to 1. Same expression forced into a register, `explicit.hsaco`: all bytes match (sitebits.log). `python3 -B ../src/tools/hy41_sim_isa_check.py /srv/dev-bulk/builds/hy41/draft2/eng18/mod/*.hsaco` PASS, 0 affected offsets in 372 symbols, likewise eng17. No claim of a hardware defect. Ask simulator maintainer to include the immediate in the lane address. Fixed latent test gap: site_mix_sim.py used M>1 to inject infinity/NaN but M is always one, and returned success on differences. Separate nonfinite test and nonzero exit now.

Race: proofs/astra-site REJECTED. See TRIALS.md. Patches `front.patch` (original failing shuffle), `explicit.patch` (includes earlier-order variants), `firm.patch` apply individually to 465107a2. `site.sh` uses TheRock 7.12. `site_time.py` measures on real dump addresses (layer 14, generated inputs, prefilled link), `relay.py` estimates effects of skew, not a simulator of the actual bus. Next: do not repeat relay-count or sender order, firmware/barrier experiments, or code-tail targets already measured by next1. Investigate immutable kernel arguments only if they can retain the ahead queue's UC contract; kfd_runtime.cpp refuses ahead in NC mode. No local change to that guard.

# Lane astra — round 1, 12-26 00:26

INBOX through 00:22 applied. **MEASURED new exact base tail2 entry 4: 6887.9 us token-to-token, 6873.0 on cards**, add @t2out to original arm below, list eng17/n-ring-sp.txt. CPU only. No job submitted, no READY handoff and no production kernel change. Audit in AUDIT.md accepted by coordinator; rechecked on trace8, see rank8.log. Reproduce from here: `python3 -B ../src/tools/hy41_rank_audit.py ../../draft2/work/cards/trace8.log 6873`. Only last arm is stamped. Never sum per-part maxima to infer whole wall.

Race: proofs/astra-cells REJECTED, see TRIALS.md. Original candidate diffs preserved here as cells.patch (sender), direct.patch (register choice), side.patch (one wave), late.patch (distributed). Apply individually to 465107a2, not cumulatively. `run.sh` via bash from here compiles under light.sh then sim.sh; `cells.py` uses ffn/work/trips2/ls.py constructor and draft2/trips/dump.txt real-list addresses, not a new eng17 allocation capture. Bulk artifacts under /srv/dev-bulk/builds/hy41/astra. Do not ship: no candidate exceeded stop rule; side spilled SGPR, late macro collides with rows.hip, direct unroll request ignored, special nonfinite padding not certified. No full safety gates or host integration on losers. loop.py still at CPU, not passed: DROP would write outside authorized lane to LEARNED.tsv. Coordinator can close this entry. Next distinct experiment: check effective self-tail targeting and site sender order against current SPREAD base, not another split_last grid sweep. No STATUS: goal open, no external blocker.

## Original brief (superseded numbers; coordinator 12-26 00:20)
**This file is newer than COMMON.md and all orders in it.**
## Numbers (MEASURED, token to token, one load each)
- EXACT BASE: arm `ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64+downsl@card@lines@site@ahead@two@ram@mix@query@last@trips@gate1@t2last@t2qk@in16@soon`, code list /srv/dev-bulk/builds/hy41/draft2/eng17/two-nocore.txt: 6940 us = 144.0 tok/s short text, 7194 us = 139.0 from position 1200. Yesterday evening: 7285.
- Drafted (k rows, krow1b): 176.7 tok/s English, 207.1 code, exact.
- Target of the owner: about 250 raw, more with drafts, 90 % of what is physically possible. The coordinator holds 150 to 165 raw for realistic. Prove that wrong if you can.
## Data for the audit
- draft2/work/cards/trace7.log (old base, stamps per launch), trace6.log (old arm with engram2, @core2 and @trips2), same text; compare: `python3 -I draft2/work/tracecmp.py OLD NEW`. A trace of the new base (trace8.log) follows in the same folder; the message comes in INBOX.md.
- mri/*.csv (per layer, part, kernel, card, against the memory floor; base of 12-25 evening), mri/order.txt, mri/simulator_what_if.csv; one1.log, two1.log, far1.log, tail1.log in draft2/work/cards (`python3 -I draft2/work/show.py LOG`).
- Results of the night: end of RAW-RACE.md. Cold code: ffn/work/cold-code.log, plain/work/NOTES.md.
- Simulator: /srv/dev/projects/irongate/sim (run through sim.sh). It was wrong four times this night: kernels with much code are slower on the cards than it says, joins of launches in which groups wait for each other lost three times. Its card memory of 966 GB/s is too fast, use 776 as well; the lower gain x 0.6 counts.
## Taken by others, do not build the same (racing on the same block with ANOTHER idea is welcome)
- ffn: cold code in launches not limited by memory (q_b+k_b, site); SPREAD tails and the ffn_out loop are waiting for the cards.
- decode3: engram2 with today's bits (the fast form gives 115 us but fails the accuracy rule on the English text).
- split: passes over 2 to 4 rows.
Closed: @core2, straight ffn_out_t, sorting code by cache sets, shard swap, sending from the producer, joins with waiting groups, more than 3 drafts, 8-bit exchange, expert budgets.
## Rules
- CPU only. You have no card time and never call gpuq or card.sh; the coordinator runs what you hand over. No changes to clocks, power, fans or system settings. No push, no network uploads.
- Same bits as today. No new precision, no changed weights or cache formats, no 6-bit weights.
- Not now (owner): prefill, 1M context, PM4, preloading level 2.
- Work only in astra/src (branch hy41/astra, from 465107a2) and astra/work; build trees under /srv/dev-bulk/builds/hy41/astra. Read everything else, change nothing there. No searches from / or ~, never $MNT/g. Heavy CPU jobs through heavy.sh (1.5 GB each).
- Every new kernel module: hsaco gate, tools/hy41_hazard_check.py, addresses with real launch lists, bits against today's kernel; anything that waits for another card: wait model and lost-card proof for every number of rows it can run with.
- Hand-over: commit, modules with SHA256SUMS, index lines, code list, proof with refuted_if, forecast from 40 us, one entry in draft2/work/INBOX.md headed `[astra HH:MM] READY`. Say what you did not check.
