# UPDATE 100 — FINAL HANDOVER to clmega, 00:28, iq1m/clload 74147143
- Leave existing lane-clload-bat3a and lane-clload-bat3b waiting (coordinator submitted, V4, S302 30.2 GiB pos16 M1/6 11 reps --no-fallback); DO NOT duplicate. No other lane jobs pending. Next command from clload/work: `grep -aE '[quote removed]' cards/{norm3_19,bat3a,bat3b}.log; tail -40 $XDG_RUNTIME_DIR/gpuq-batch/lead.log`. Require ATTACHED twice under one load, each CHECK OK, STOPPED released=yes, no faults, clean exits. Compare `for f in cards/bat3{a,b}.log; do test "[quote removed]"$f")"[quote removed]"$f"); done`. Hash equality alone is NOT approval.
- MEASURED hold4 PASS one-card dma-buf incl killed client, next client, killed holder and 0c VRAM 20.1 MiB restored. BUT normal V4 cards/norm3_19.log rc=1: all 7 G2 token matches, max relL2 .004593/.01626, then `router failed` before first EXACT. No shared path active. See tools/iq_prefill_decode.cpp:435–449 replay and core/ds41_iq1m_runtime.cpp:1495 route_top_k; diagnose BF16 failure vs nonfinite scores with clmega before retry. Explained in EXPLAINED.tsv. No step credit. Do not opt in or promote. Still need passing normal and shared EXACT, wrong-key MISS 79, killed test 137, post-crash fresh reference, and long-context verification. Coordinator handles batch submissions; no direct gpuq. Observe two waiting jobs maximum.
- V4 b/V4/iq, b/V4/holder/vj_holder, hold/mod and clmega/work/mod/m4 must remain immutable. Build with `bash holder-build.sh NEW_NAME b/V4/mod`. Gated batch.sh and norm.sh currently hardwire V4. Dead ends: V2 stale compiled classes, hold3 missing memcpy helper; use regenerated gate and primed SDMA. Test-only holder changes on clmega base c35dab5b: ce201285 through 74147143; loader already on corrected clmega 126acce0. Full lane gate PASS. clint reverse pair cancelled, no loader promotion. Earlier instructions below are historical only.
## Round 3, 00:09 — supersedes older submission instructions
- hold4 still queued, norm2 never submitted (UPDATE 97). Active clload-norm3 uses -m exact on V4 74147143; journalctl --user -u clload-norm3 for admission, cards/norm3_N.log for reference. Do NOT duplicate. Both older failures recorded via card.sh explain. Branch gate PASS.
- V4 CPU regression added for wrong key echoed with OK. Both scripts now V4. Coordinator only: batch.sh calls card_gate.py VJ_KIND=load plus both preflights before gpuq-batch; no timing credit. Await hold4 PASS before bat3a/b, use norm3_N as reference. Direct gpuq-batch not permitted for this lane. Keep b/V4, hold/mod and clmega/work/mod/m4 intact. New builds use `bash holder-build.sh NEW_NAME b/V4/mod`. No clint or opt-in clearance yet.

## Round 2, 23:56 — history
- hold3_1 FAILED before sharing. bat2a/b cancelled while waiting per handover. norm1_32 FAILED before logits. See TRIALS.md. Fixed both tools in 9505540a; work/build.sh now refreshes generated gates and scans every module. V3 built independently, CPU gates pass. No changed kernels or speed claim.
- DO NOT DUPLICATE: systemd user services clload-hold4 (cards/hold4.log, 21 blockers at 23:55) and clload-norm2 (norm.sh retries RAM and integration admission only; cards/norm2_N.log). Read journalctl --user -u clload-hold4 and -u clload-norm2 on completion. No GPU access outside card.sh. Keep hold/mod, b/V3 and its mod symlink target clmega/work/mod/m4 unchanged. V3 binaries: b/V3/iq and b/V3/holder/vj_holder. Earlier V2fix and holder/vj_holder are NOT suitable.
- Only after hold4 PASS: coordinator to submit bat3a/b with updated work/batch.sh (direct gpuq-batch not allowed for this lane). Compare all 7 LOGITS lines and EXACT m=1,6 vs norm2_N; runner checks and drain as below. Then negatives via coordinator, not three waiters. No handoff yet. clint holds loader for reverse pair and 1200. Full branch gate PASS. New source range for clmega after c35dab5b: ce201285 through 9505540a.

## Round 2, 23:50 — history
- Full merge_gate against iq1m/main and check-lane PASS (round2-gate.log). Replayed onto corrected clmega c35dab5b (same tree as 409be6ce), restored proof folders and added trailers. Outside proofs: 36e2573a = old 29358c91; e6c92371 = queued 6fa296e8. Backup iq1m/clload-before-proof-29358c91. New commits for integration on clmega: ce201285, 180772a3, 5243f78c, e105d3b3, e6c92371, 36e2573a. Loader already on corrected clmega as 126acce0. No new decode timing claim.
- hold3_1 and bat2a/b are alive and held by the queue update, norm1 service is retrying admission. Do NOT duplicate. Read cards/hold3_1.log, cards/bat2{a,b}.log, cards/norm1_*.log and $XDG_RUNTIME_DIR/gpuq-batch/lead.log after admission. No real holder or crash result yet. Coordinator asked to run negative batch after parity (card.sh lacks batch support). killmid.sh CPU tested for guard stop, crash and miss. GOAL.md update 93 does not assign a decode block here.

## Round 1, 23:47 — supersedes older submission instructions
- Do NOT resubmit. Coordinator replaced bat1a/b with bat2a/b and started norm1_N; hold3_1 and both bat2 jobs held for queue update, norm1.go retrying RAM/priority. No results yet. Use bat2a/b, not bat1a/b, below. No new jobs outside card.sh; batch.sh directly invokes gpuq-batch and needs coordinator action before deliberate failures. Do not run three independent waiters.
- 29358c91: refuse another loan until CHECK OK. CPU negative control failed on old holder, passed on new. Built separately bench/guard/vj_holder (CPU only, not staged); S302 keys match queued build at 30.2 and 30.3 respectively and differ between limits. Existing held runs on 6fa296e8; preflight passed. No changes to b/V2fix or holder/vj_holder.
- Incremental merge_gate 6fa296e8..HEAD passes. Against iq1m/main it rejects 11 inherited changes (10 missing proof trailers, one missing reverted proof); coordinator notified. Do not rewrite shared history or claim decode credit for load time. See TRIALS.md for S315 capacity and CPU checks. No opt-in or clint handoff until real comparison and failures pass.

## Earlier handover
Read ../../CLAUDE-LEADS.md first, then HOLDER-API.md here. Branch iq1m/clload in ../src, last commit 6fa296e8, on clmega 409be6ce. Everything is committed; scripts in work/ are not in git.

## Words
"Holder" = vj_holder: a process that loads the routed experts (3 x 27.8 GB) into card memory and lends them to test programs one after the other (KFD dma-buf). "Runner" = gpuq-batch (/srv/dev/projects/gpuq-batch, another session's folder, read only): starts the holder inside one gpuq job, runs waiting tests with the same key, checks the sums after each.

## Results
- Loader (4 threads, each expert read once, O_DIRECT; VJ_IQ_LOAD_THREADS=0 = old): MEASURED in one job, file not cached, cpu_load about 30: weights 106.3 -> 71.5 s, process 108.9 -> 74.0 s (cards/load2.log). CPU compare with the old loader: 46080 blobs / 97.67 GB and 2764 dense slices, 0 different, also with VJ_IQ_PLANAR=1.
- Loader on the merged tree: 72.6 s (cards/load5.log): dense 4.9, RAM store 6.5, experts 61.3. Reading takes 203 of about 245 thread-seconds, so the drive is the limit (2.0 GB/s for these files). Cached files: never measured, the file (104 GB) does not fit into RAM.
- A freshly written copy reads at 3.5 GB/s (MEASURED, 5 GB). ESTIMATE: rewriting the shards would save about 20 to 25 s per load. That replaces model files: only with the owner's yes. Not done.
- Parity gate failure on 0243f8e2: a gap in the printout, not the engine. 34 of 40 layers were printed under a tag (FLOWW) that gate/parity.py does not read. With all 40 layers read the same log (load2, position 16, m=1) passes for both loaders. Fix: commit 6636d442.
- load5 stopped with "ADDRESS CHECK FAIL ... post_y_m6 argument byte 104": false alarm, two number fields; fixed in clmega 78c13f4a, contained in 6fa296e8. So the EXACT check of the merged build has NOT passed yet, it never got that far.
- Holder, CPU only: protocol, wrong key, crash of either side, simulated card fault, addresses inside their buffers, key equal in vj_holder and test program. NOTHING of the holder has run on a card. Seconds saved are an ESTIMATE: 8 to 12 s dense + RAM experts per test instead of about 72 s.

## Running now without this agent (own sessions, parent = the user's service manager)
hold3, bat1a, bat1b wait in gpuq. If one is missing from `gpuq status` and its log has no result, start it again (new name, the log must not exist), in this folder:
- hold3: `VJ_LANE=clload ../../card.sh -d "Checks on one card whether a second program can read weights that another program keeps in card memory, at full speed and after a crash" -t 120 hold4 -- $PWD/hold/probe $PWD/hold/mod 256`
- bat1a and bat1b, both within a few seconds: `setsid ./batch.sh bat2a "First of two short decode tests that share one loading of the model; results must equal those of a normal run bit for bit" &` and the same with bat2b "Second of two ..."
Do not replace holder/vj_holder or b/V2fix while a batch waits or runs: the runner's key contains the holder's SHA-256.

## Open steps, in this order
1. hold3. Read cards/hold3_1.log: last line `holder probe PASS`. Compare `MEASURED read own` and `shared` (GB/s, p25 to p75 should overlap); `VRAM used` must return to the first value at the end. "VRAM not drained" = gpuq refused it, no result: submit again. On FAIL: withdraw bat1a/bat1b and report.
2. First batch against the normal run. The normal run is NOT queued (RAM was below 40 GiB): `setsid ./norm.sh norm1 "Normal run of a short decode test; gives the reference results and times for two tests that share one loading of the model" &` (tries every 15 s until card.sh accepts it).
   Read: `grep -a "[quote removed]" cards/bat1a.log`; the runner's own log is $XDG_RUNTIME_DIR/gpuq-batch/lead.log.
   Pass = both logs have HOLDER ATTACHED, "test N after one load", rc=0, EXACT PASS for m=1 and m=6; the LOGITS lines of bat1a, bat1b and norm1 are identical (`diff <(grep -a ^LOGITS A) <(grep -a ^LOGITS B)`); lead.log has CHECK OK after each test and STOPPED released=yes; the SPREAD medians lie inside each other's p25 to p75. If the two went into separate jobs (no HOLDER lines, "ran alone"), it proves nothing: submit both again.
3. Deliberate failure, three tests within a few seconds:
   `setsid ./batch.sh bad1 "Deliberate failure: a test with the wrong card limit must be refused by the shared loading and run alone afterwards" VJ_IQ_CARD_LIMIT_GIB=30.3 &`
   `WRAP=$PWD/killmid.sh setsid ./batch.sh bad2 "Deliberate failure: a test is killed while it runs, the batch has to clean up the cards afterwards" &`
   `setsid ./batch.sh bad3 "Short decode test after a killed one; it has to load normally and give the known results" &`
   Expected: bad1 HOLDER MISS (79), then alone; bad2 ends with 137, the batch stops; bad3 loads normally with the LOGITS of norm1. VRAM of all cards back to the idle value between the jobs. Every order of the three is possible, read lead.log.
4. Only when 2 and 3 have passed: tell the coordinator; the coordinator puts the opt-in into card.sh.
5. Merge: clmega already has the loader (ba67238a, c6b5772f in b0faf0ef). Still to hand over to clmega and clint through their INBOX.md: e8a8c75e to 6fa296e8 (dma-buf calls, load timings, parity printout, holder). clint only when the EXACT check of step 2 has passed. An exact run at 1200 on this tree is also still missing.

## Limits
Attached time, DERIVED from step times: position 16 with 41 repetitions under 60 s; position 1200 up to about 150 s because of two heat pauses of up to 45 s, so use --attached-sec 180 there. Check against step 2.
Holder + test must stay below 31.5 GiB per card; the holder reserves 128 MiB for itself (ESTIMATE, not measured) and refuses limits above 31.375 GiB, so tests at 31.5 cannot use it.

## Build
`bash holder-build.sh V3` builds b/V3/iq (test program) and b/V3/vj_holder with clmega's r7 kernels (-j2, about 1 to 4 min). Then copy the holder to holder/vj_holder between batches. hold/mk.sh builds the one-card probe. New builds need new names while a job uses the old one; batch.sh and norm.sh use b/V2fix.
CPU checks: tests/test_ram_holder.cpp, test_ram_load.cpp, test_ram_session.cpp, check_detach.cpp (real files), tools/ram_load_check.cpp; compile line: g++ -std=c++17 -O2 -I$W/gbuild/generated -I. -Iinclude -I/usr/include/libdrm -o OUT FILE $(ls $W/obj/*.o | grep -v iq_prefill_decode) -fopenmp -lpthread -ldl. bench/fake SOCK KEY = holder without cards for testing the refusals.

## Traps
- The driver maps shared memory writable, there is no read-only import (kernel 7.0 source): --check after every test is mandatory.
- "30.2" as text and the built-in limit differ by one byte; the key therefore uses thousandths of a GiB.
- card.sh refuses below 40 GiB free RAM, while clmega/clint wait, and above two waiting jobs of the lane; norm.sh and queue.sh retry. A new description sentence per run.
- gpuq-batch does not check RAM; the test itself refuses (rc=1) when it does not fit.
- Killing go.sh or norm.sh does not remove a card.sh that already waits; look with `gpuq status`.
- Pauses below 45 s are refused above position 448. ThreadSanitizer needs `setarch -R`.
- Code 75 = heat stop, 76 = too warm to start, 79 = holder does not fit, 245/247/137 = test crashed or killed.
