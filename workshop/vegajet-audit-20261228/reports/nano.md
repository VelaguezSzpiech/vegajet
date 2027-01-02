I have enough to report. Reading was file-only (`read_file`); shell and agents were blocked, so no mtimes — I ordered by in-file dates and job epochs.

---

# Mistral 5 Nano audit (independent, read-only)

## 1. State, and what was measured

**Exists.** A three-rank TP=3 engine (`vj_m5n_engine`) serving ten private 250,880-position slots on 127.0.0.1:8137, driven by `nano-swarm` + `pi-swarm` (`release/src/tools/m5n/nano-swarm:5-15`). Deployed bank is **`release/work/n32bank`** (commit `60b8abcc652fc5c7455b4640245aedd48ed9beef`, `HANDOFF.md:7`); the launcher still hard-codes that path (`nano-swarm:15`). Newer banks `n32select`, `n32turbo`, `n32fused`, `n32wire` are **built and gated but not deployed**.

**Measured conditions.** All numbers below: one weight load, 175 W cap, 1140 MHz MCLK, ten or eight independent GPU copies of one 249,984-token archive with different questions (250,006-250,008 prompt tokens), greedy, 256-token outputs, engine- or Pi-timed. Peaks 28.35-28.38 GiB/card, zero thermal pauses, zero UE/DE (`release/src/tools/m5n/HANDOFF.md:26`, `goal130/whole.txt` last lines).

**Headline rates at 10 chats / 250K** (median / slowest tok/s per chat, engine): deployed Q8 exchange 81.41 / 80.26; fused-expert 80.99; best wave **88.30 / 86.71** (`goal130/idxwave.txt` summary lines). At 8 chats: 91.8 / 89.1 promoted (`HANDOFF.md:19`). Visible (prose) median at 10 chats: **13.5 tok/s** (`goal130/whole.txt`).

**Current work (moving state).** Newest artifacts by epoch: GPUQ job `caaab5d9…` in `goal130/radix.log` created 1798484090 ≈ **2026-12-28 18:57 UTC**; `goal130/s9.log` last STEP at 1798484552 ≈ **19:04 UTC** (CPU wide-scheduler check, "CPU cases passed"). So the push was live within an hour of these files at ~19:05 UTC on 2026-12-28. Its goal is the standing one: 100 tok/s per chat on **prose** at ten 250K conversations with exact returns, plus a stretch toward ~130 implied by the directory name (GUESS — no file states 130).

## 2. Findings

**F1. The prose target cannot be reached by speed work. MEASURED.** At 10 chats the engine decodes 81.4 tok/s/chat but publishes **13.5 visible tok/s** (`goal130/whole.txt` summary `(250007,0,2,5) [81.4093, 80.2599, 13.5401 …]`); `HANDOFF.md:38` records the model spending "[quote removed]", and at 256 tokens ten chats averaged 42.8 visible tokens (`HANDOFF.md:13`). Prose is ~1/6 of output. Arithmetic: 100 visible tok/s at this ratio needs ≈600 decode tok/s/chat; the single-copy memory floor (dense 1.26 GB + one expert set ≈ 2-3 ms/step) caps decode near 130-150. Gain from more kernel work: ~0 for the prose metric. Effort: hours (change reasoning budget/prompt), not kernel hours; risk: quality/policy, owner decision.

**F2. Dense GEMV is 4.6x above its memory floor and is the biggest recoverable block. DERIVED.** Dense bucket 6.774 / 6.725 / **6.885** ms per step at M20 (`HANDOFF.md:34`; `LEARNED.tsv:21`). Dense weight bytes per card 1,257,553,920 (`goal130/step0.txt`, `dense_bytes=1257553920`) ÷ 839.709 GB/s sealed HBM peak (`release/src/tools/m5n/ceiling.py:8`) = **1.498 ms floor**; measured 6.885 ⇒ 5.39 ms of headroom. Arithmetic: the real step at 10 chats is 19.10 ms with yield 1.5555 tokens/round (`goal130/whole.steps`), so 19.10−5.39 = 13.71 ms → **113 tok/s**, +39%. Effort: days to weeks; risk high — 18 Q8 stripe candidates and 10 W4/grouped variants were all slower (`goal130/AUDIT.md`, "k/card0.log has 18 exact Q8 stripe comparisons … Each candidate median was slower"), and `LEARNED.tsv:25` explicitly leaves "no proof of the Q8 bandwidth floor" — so this idea is **open**, not a re-opened dead end.

**F3. A measured +8.6% is sitting undeployed. MEASURED.** `goal130/idxwave.txt` at 10 chats/250K: baseline side 0 = 81.33 / 80.44, candidate side 3 = **88.30 / 86.71**, paired whole-step saving **1.72 ms** at M20 and 2.28 ms at M30; INT8 exchange/down/latent adds 83.93 vs 81.41 (`goal130/whole.txt`), saving 0.99 / 1.56 ms (`whole.txt` "saving" lines). Audit verdicts: `goal130/AUDIT4.md` (selector, 42 VGPR, PASS), `attbench/AUDIT.md`, `AUDIT3.md`. Effort: hours (point the launcher at n32select/n32turbo, live Pi check); risk low for the selector, medium for INT8.

**F4. INT8 is lossy on the inter-GPU path — the owner's gate decides it. MEASURED.** 634/640 top-one, mean KL 0.00174687, 3/3 recall on all ten slots (`goal130/AUDIT3.md` table; gate at `HANDOFF.md:196` = ≥634/640, KL<0.005, 3/3×10). But free-running output diverged on **550 of 2,560 IDs** and 8/10 lanes changed sequence (`AUDIT.md` scheduler section). Skipping the exchange entirely changed 626/640 predictions (`HANDOFF.md:50`), so this path is genuinely load-bearing. Gain ceiling if paired with F3 additivity holds: 19.10−1.72−0.99 = 16.39 ms → **95 tok/s** (DERIVED; no combined run exists).

**F5. Step budget at 10 chats, 250K, M20, rank 0 (MEASURED, µs/step, `HANDOFF.md:34-43`):** dense 6774 · routing+stage 1 1404 · expert up+stage 2 1511 · expert down+mix 2319 · exchange+latent 2253 · sparse index 2071 · attention 1481 · GDP 289 · other 107 · **profiled sum 18209**. Memory floors (DERIVED, 839.709 GB/s): dense **1498**; exchange+latent ≈**530** (6,144 B/row/peer × 28 expert layers × 20 rows × 2 peers ≈ 6.9 MB over PCIe Gen3 x16; INT8's measured halving of this bucket supports payload-proportionality — card 1 at x8 would double to ~1060). Gap: uninstrumented 32-step wall 18.64167 ms − 18.209 sum = **433 µs** of scheduler/host gap (M30: 709 µs, `LEARNED.tsv:21-22`), plus **979 µs** draft per step (`goal130/whole.steps`).

**F6. At 1 chat nothing is measured and the tile is the penalty. DERIVED.** Smallest measured dense width is M8 = 5.2945 ms total (`HANDOFF.md:113`), and the dispatch note says the set uses "m8 at eight rows, m8 + m2 at ten, m8 + m8 + m4 at twenty" (`HANDOFF.md:98`) — so a single chat already pays the 8-row dense cost. Same 1.50 ms floor, ~3.8 ms measured gap. Estimated single-chat decode step ≈ 8-10 ms ⇒ ~100-125 tok/s. No 1-chat or 4-chat step profile exists anywhere in this area.

**F7. 175 W is deployed while 200 W is allowed. MEASURED, n=1.** `TRIALS.md:46`: cached 250K, 14,336 IDs/60.865 s at 175 W (235.5/s) vs 15,360/64.01 s at 200 W (240.0/s), zero pauses, peaks 66-67 °C HBM — ~1.9% for no engineering. The note rightly refuses to call it reliable on one trial. Now that the blower is fixed (post 2026-12-27 12:52), HBM at 69-71 °C vs the 71 limit is the binding sensor (`TRIALS.md:36`), so headroom exists. Effort: a day of paired runs; risk: thermal.

**F8. Small ones.** Snapshot restore: 4,489,568,312 B in 10.054 s wall / 9.011 s "prefill" (`TRIALS.md:38`) = 447-498 MB/s — 10-20x below link speed, a straight ~10 s tax on the first request after restart (DERIVED). Sparse index 2,071 µs at 250K is still 11% of the step and the selector only partly removed it (F3). Cold 250K read is 931-1052 tok/s cumulative (`HANDOFF.md:79`) with 277-289 s of engine prefill for one document (`TRIALS.md:30,36`).

## 3. Contradictions and outdated claims

- **MTP depth.** Top-level `HANDOFF.md:3` says "confidence-gated up to two"; `HANDOFF.md:129` ends "Keep gated depth one for the swarm"; production `HANDOFF.md:59` says gated up to depth two, and the launcher passes `--depth 2`. Three statements, two defaults.
- **Ten full slots vs capacity.** `TRIALS.md:18` argues ten independent full GPU slots "exceeds the physical capacity", yet ten lanes at 250,007 tokens measure 28.35 GiB/card (`HANDOFF.md:26`). The shared-page explanation is in `SWARM.md` but the two lines read as contradictory.
- **Object counts.** `HANDOFF.md:7` says SHA256SUMS covers "the host and all 110 deployed code objects"; `AUDIT3.md` says "113 release files … host and 112 code objects"; `AUDIT4.md` says the selector bank has 118. All true of different directories, none labelled as such.
- **SWARM.md is stale** (eight-slot profile, "the next two wait for openings", 8,192-token chats) against ten decoders and 256K-class contexts elsewhere.
- **Old rates.** `TRIALS.md:15-17` (80.4-84.2, 92.7/89.4, 16.3/17.2 visible) and top-level `HANDOFF.md` lines 65-128 (r7, "greedy only, 8,192 tokens, up to 4 chats") apply to superseded builds; `TRIALS.md:7` already retracts the 103 tok/s/lane figure.

## 4. What I could not check

- No file timestamps: shell was denied, so the "newest first" ordering rests on in-file dates and job epochs, and I cannot prove `idxwave` is the last GPU wave — `s9.log` (CPU check) is later than `radix.log`'s job, the GPU ordering of `merit`/`whole`/`q8`/`turbo` is only inferable from their side numbering.
- The current GPUQ state: whether `n32select`/`n32turbo` are still being measured, and the other session's intent for "130".
- `ceiling.py` needs `tensors.json`, which is not beside it, so I could not recompute the model's own byte ceiling.
- No combined selector+INT8 run exists, so F4's 95 tok/s is arithmetic, not measurement.
- Raw logs `s5`-`s9.log`, `ct.log`, `repeat.log` (1-5 MB) were only spot-checked for keywords; `ten100.xSt4H2` has 501 entries and the listing truncated, so some evidence files there were not enumerated.
- Nothing about `$MNT/g`, nothing about credentials, and I did not verify the 88 °C/71 °C policy file itself.
