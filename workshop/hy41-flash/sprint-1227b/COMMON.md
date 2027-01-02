# HY4.1 speed sprint 12-27 b: brief for all four Astra sessions

Owner's new order (supersedes the "[quote removed]" notes in HANDOFF.md). You are one of exactly four persistent
sessions A-D. The coordinator (Claude) owns deadlines, GPU admission and decisions. No sub-agents, no swarm, no other models.
Implement, test, iterate, deliver reproducible patches. Measured changes, not plans.

## Goal
Faster uncached reading, raw and DFly2.1 decode from short to 980K, above all at 8K and real 24-25K. Keep: exact token
streams, default uncensored overlay, --stock, Q8_0 dense, capacity, 6/6 recall, existing fallbacks. No approximation.

## Clock (CLOCK.json here; never reset, also after resume or compaction). UTC on 2026-12-27
start 14:05:56 | inventory and ranking end 14:20:56 | first implementations + offline checks 14:55:56 |
paired screens 15:55:56 | integrate 16:30:56 | target finish 17:05:56 | CODE FREEZE 17:30:56 (epoch 1798392656) |
GPU CUTOFF 17:50:56 (epoch 1798393856, all GPU jobs finished) | exit 18:05:56.
No optimization edits before you have read the measured costs. First offline candidate by 14:50.

## Read first (read-only)
/srv/dev/projects/hy41-flash/HANDOFF.md, LEARNED.tsv, RAW-RACE.md (closed dead ends), prod/study/*.sh (build/test
scripts), card.sh, /etc/workstation/GPUQ.md, mri/1227/ (stamped groups, plain medians and wall time are different things;
one group can hold several kernels; never add timings of different cards).
MRI facts: plain raw ms short/8K/200K/980K 6.976/10.242/10.598/11.739; 4-row verify 12.210/20.454/22.099/26.655;
card 0 stamped 4-row scan 1.851/3.451/7.913 ms at 8K/200K/980K (48 stripe_scan launches per card per pass);
index_w group 0.869-0.935 ms beyond 2,048; 980144 tokens read in 4415 s (Mode 26); deep 64-batch sampled 177 ms vs ~299 ms
implied by wall progress. Check the real dispatch boundary (2047/2048/2049); do not assume a thermal cause.

## Baseline (immutable)
Source 8c872fe244987fd4d42dff0954cd518c83eeb103 = tag golden-hy41-unified-baseline = installed
/srv/dev/opt/vegajet-hy41/current (A). Never change prod/src, /srv/dev/opt, current/*, prefill/state13-hdd,
_holding-1227 or any other lane's files; never delete or overwrite existing assets; never push; never move a tag.

## Your place
Worktree /srv/dev/projects/hy41-flash/sp{a,b,c,d}/src (branch hy41/s1227b-sp*, yours only), notes in ../work/,
build outputs ONLY under /srv/dev-bulk/builds/hy41/s1227b/sp*/ (copy the study/*.sh scripts and change their paths; do not
write into /srv/dev-bulk/builds/hy41/prod). No full per-agent build clones: reuse the existing objects read-only, compile
only your isolated HIP files to hsaco. Heavy compiles go through ../../heavy.sh. TMPDIR in your build folder. Disk is tight
(about 45 GB free): keep artifacts small. No whole-disk searches. Never touch $MNT/g, the Hitachi drive, Qwen4, DeepSeek.
Commit your work in your branch in small commits. Deliver patches (git format-patch) into sprint-1227b/patches/ with a note:
parent, what, expected ms (label MEASURED/DERIVED/ESTIMATE), test command, result, rollback.

## Kernel gates (before any card run)
Production compile flags; streaming GEMV <=40 VGPR, zero spills, <=24 KiB text, >=240 waves, no hot-loop v_mul_lo_u32.
Junk-memory CPU oracle, bounds, tail and randomized tests. CPU emulation does not certify device output. Closed, do not
revisit: AcceptMoE, QuaRot, 4/5-bit dense, gated/hard top-k experts, ggml Q3_K, Mode 32 INT8, INT8 AR sums, 8-row verify,
--cvec, plus everything RAW-RACE.md closed.

## Ledger and heartbeat
Append one tab-separated line to sprint-1227b/LEDGER.tsv (use >>, never rewrite) at least every 10 minutes and after every
result: time, session, hypothesis, expected ms, parent, patch/hash, test command, result, job id, next action.
Status of every idea: verified / reverted / offline only / deferred, with evidence. Drop a variant after two quick failures.
No broad grids.

## GPU (session D only)
A, B, C: offline only. No /dev/kfd, no gpuq, no card.sh. To get a device test, leave a ready, CPU-checked candidate with its
exact command and check in sprint-1227b/requests/<lane>-<name>.md and tell D through the ledger.
