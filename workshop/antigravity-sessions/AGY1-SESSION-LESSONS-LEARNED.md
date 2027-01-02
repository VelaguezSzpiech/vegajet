# agy1 Session (0b0d3e8d) — Lessons Learned: everything that worked and everything that didn't

Session: Antigravity CLI "agy1" (profile `agui2`), conversation `<uuid>`,
`$HOME`, **Dec 13 14:29 → Dec 16 00:15 2026**, 8,006 steps.
Main targets: VegaJet on 3× MI50 (gfx906) — first Hy4-Flash-AD-IQ2 raw M=1 decode, then Ling-3.2-Air
(`bailingmoe3`) bring-up and optimization.

**How this document was produced (coverage, honestly):**
1. The conversation SQLite DB was decoded protobuf-by-protobuf with a purpose-built single-pass reader
   (`/tmp/opencode/agy1/readout.py`, ~1.2 s for all 8,006 steps) into a plain-text transcript
   (16.2 MB: every user message, agent message, reasoning, tool call, command, exit code and tool result).
2. Exact repeated bytes were collapsed (counts kept) to 10.6 MB and the first ~45k lines were read in full.
3. For the remainder, every USER and AGENT message plus every ERROR/FAIL log line was extracted and read
   (`/tmp/opencode/agy1/rest-highsign.txt`), i.e. nothing that failed and nothing the human or the agent
   said was skipped.
4. Running notes kept during the read: `/tmp/opencode/agy1/lessons-running.md`.
Numbers below are the ones recorded in the session itself; where a number was later re-measured I use
the final one.

---

## 0. TL;DR

- The long arc is real: Hy4-Flash raw M=1 went **14.9 → 81 tok/s** lossless (91.2 opt-in W4, 122.5 MTP W4)
  on 3× MI50; Ling-3.2-Air went **73.1 → 121.5 tok/s Raw W4** and **~137 tok/s** on code prompts with
  speculative decode, from a starting point of "this architecture isn't even supported".
- Almost every "win" first arrived as a number that was later falsified. The session's real method was
  **win → independent audit → falsify → fix → re-measure**, and that loop is the single most valuable
  thing in it.
- The most expensive failures were **not math mistakes**: they were agents writing GPU code with
  untracked inline asm, wrong kernarg sizes, or stale binaries, which hung/froze the machine, tripped
  the `gpuq` safety latch and cost reboots. Every one of them was later turned into a hard offline gate.
- Biggest genuine multipliers: straight-line super-kernels replacing the bytecode VM (355 → 127
  launches/token), value-arena aliasing fixes, Wave64 DPP top-k, W4 dense + native `VJ_Q4_DOT8` MoE,
  and batched M-token verify for MTP.

---

## 1. GOOD lessons (what actually worked)

### 1.1 Research & verification method
- **Probe-first on real weights, with negative controls.** Every hypothesis got a small executable script
  run against the real GGUF tensors and/or `hipcc --offload-arch=gfx906`, with an explicit negative
  control. This killed whole families of ideas in ~25 s of GPU-free time (see §4 for the kills).
- **Evidence classes instead of vibes:** `MATHEMATICALLY_VERIFIED`, `CPU_NUMERICALLY_VERIFIED`,
  `COMPILER_VERIFIED`, `GPU_MEASURED`, `HYPOTHESIS_ONLY`. Keep them separate; never promote a compiler
  pass to a speed win.
- **Two compendiums, both updated per finding:** PROVEN-WINNERS and DEAD-ENDS, with exact numbers,
  root cause and re-entry condition for each entry. Future agents read them before proposing anything.
- **Independent adversarial review loop:** Codex/Astra and Opus reviewed each candidate patch with the
  full bundle on stdin and no tools, returning an explicit verdict (`ADMIT_TIER1_WHOLE_RIG` /
  `REJECT`) with file:line citations. Their B1–B8/N1–N2 findings were real and became one consolidated
  repair (R04).
- **Ask for the falsification, not for approval.** Astra's audits ("that's not 83 tests, that's a
  shortlist", "the X-Ray is undercounting bytes", "BF16 exactness is per tensor") were the most
  productive inputs of the whole session; several of the agent's best results came from accepting them.
- **Per-tensor exactness beats blanket conversion.** 131.58 MB of F32 turned out to be losslessly
  representable as BF16 (all 41 routers, the norm vectors, indexer.proj) while `hc_attn_fn`,
  `hc_ffn_fn`, `engram_gate` and `exp_probs_b.bias` must stay FP32. Blanket BF16 would have silently
  degraded the model.
- **Preserve the reduction tree, not just the expert IDs.** Sharding a router changed 187/328 router
  *outputs* (weights) even when the top-16 IDs matched. Arithmetic that changes FP32 order is not
  equivalent, even when the discrete result looks right.

### 1.2 GPU / kernel engineering
- **Treat the hardware as the judge, and always A/B/A in one process load.** `--warm-arms BASE,CAND,BASE`
  with `--sweep` and `--sweep-token-ids` was the workhorse: same weights loaded once, flanking baselines,
  48/48 token parity, 3–4 repeat runs for determinism.
- **The four-gate pipeline before any silicon:** `vj_hsaco_gate` (VGPR class, 0 SGPR spills, 0 B
  private, `.text < 24576`), `vj_isa_scan` (`lds_dword=0`), `llvm-objdump` (`s_bfe_i64=0`,
  `buffer_wbinvl1` count), and `llvm-readelf --notes` (`hidden_block_count_x` offset == host
  `kernarg_bytes`). Every GPU fault in the session was preventable by one of those gates.
- **The 24 KiB L1I is the real design constraint.** Kernels near the limit (23–24.5 KB) thrash; the
  winning pattern was small specialized kernels per mixer family, not one universal kernel.
- **Occupancy cliffs are discrete and brutal.** On gfx906: ≤40 VGPR = 6 waves/SIMD, ≤48 = 5, ≤56/64 = 4.
  Countless "optimizations" lost because they pushed a streaming kernel from 48 to 53–62 VGPR
  (`vj_ling_kq_gu_q8` 54 VGPR: `+3.1…+8.2 ms`; `kda_recur` 62 VGPR: no gain when lowered because the
  grid was already the limit). **Hard cap ≤40, hard fail >48 for streaming.**
- **Grid size matters as much as VGPRs:** 240 WGs (4/CU) is the 60-CU sweet spot. 192/224 WGs and
  `Split-V=8` regressed 3.4–15.9%. Widening BAR0 AR tiles 48→64→80 rows regressed because fewer WGs
  under-fill the CUs during the GEMV phases.
- **Wave64 DPP/shuffle beats LDS round-trips.** Replacing 504 `ds_bpermute` in top-k with a Wave64
  bitonic DPP sort was worth `-0.40 ms/token` on 40 layers. Uneven head splits (11/10/11 rather than
  11/11/10) only where a tensor isn't divisible; everything divisible stays symmetric.
- **Sub-wave packing for short K.** With K=256/GPU, a full Wave64 per row leaves 87.5% of lanes idle;
  8- or 16-lane rows fixed it (301 → 325 GB/s in microbench).
- **Non-temporal (`glc slc`) for streamed weights, cached loads for anything L2-hot.** NT loads helped
  the big dense streams and *hurt* `kq_down` (63.6% L2 hit, latency-bound): the same optimization is
  good or bad depending on the access pattern.
- **Fusing launches is only worth it if the fused kernel stays lean.** `-40`…`-80` launches repeatedly
  lost to +1 VGPR class or grid-barrier contention; the fusions that won (FFN pre/post, MLA, MoE
  gu+down) all stayed ≤48 VGPR with in-register handoffs.
- **Batched M-token verify is the real speculative multiplier.** Reading weights once for M tokens and
  deduplicating experts took MTP from 47.6 → 102.6 → 122.5 tok/s at constant acceptance.

### 1.3 Process & orchestration
- **Evidence before assertions, receipts on disk.** Every claim in the good parts of the session cites a
  log path, sha256, gate line or token ID list.
- **Snapshot the working tree (`verified-src-vN`) after every verified win**, and back up the previous
  HSACO before installing a new one. Rollbacks were instant and frequent.
- **Parallel offline specialists, serial GPU verification.** The model that worked: N workers edit
  isolated worktrees and must pass `vj_strict_gate.py` + CPU parity; the main agent merges one at a
  time and is the only one allowed to touch `gpuq`.
- **Cheap first, expensive last:** strict gate (0 s) → single-card microbench (<5 s) → `--warm-arms`
  full 3-card run (~2 min) → full MRI. Avoid 95–146 s cold GGUF reloads for questions a gate can answer.
- **One-layer activation dumps beat guessing.** `VJ_DUMP_LAYER=0` + a diff script pinpointed in one run
  that `kda_post` was leaving `$x == $res2` after days of token-level guessing.
- **Self-healing skill base.** Every diagnosed failure was written into a ≤45-line skill file
  (15–18 skills max, merge before adding) and GEMINI.md, so the same trap is never paid twice.
- **Respect the safety latch.** The agent never bypassed `gpuq`; it asked the human for the sudo action,
  and later used only the sanctioned `gpuq recover` for transient infrastructure latches.

---

## 2. BAD lessons (what failed, broke or misled)

### 2.1 Measurement traps (numbers that lied)
- **Profiling inflates tiny kernels.** `VJ_SYNC_STEP` added ~50–60 µs per launch; 40 small
  `kq_requant` launches looked like 2.52 ms when they were ~0.07 ms. Never trust a sync-profiled
  launch time; use `s_memrealtime`/`VJ_SUBPHASE_MRI=1`/`rocprofv3`.
- **X-Ray undercounted bytes.** Row-range GEMVs (`attn_q_b`, `attn_kv_a_mqa`) were booked at 0 B
  (+292.9 MB/GPU missing); the V2 floor was 3,010 MB, not 2,817; GEMV efficiency 67.4%, not 59.8%.
  Sanity checks like "132.7% of HBM" are bugs in the profiler, not achievements.
- **CLI tok/s vs inter-token steps.** 48 emitted tokens happen over 47 decode steps; report both
  (`tok/s` and corrected `(N-1)`-step `steps/s`) or every number is 2% optimistic.
- **Cold vs warm.** First sweep after load is 2× slower; only warmed runs count.
- **Single-card microbench ≠ full-rig.** W07's `kq_down` won on GPU 0 (9.78→9.08 µs) and lost on the
  full 42-layer run (+0.10 ms/tok): L2 state, occupancy and launch grid all differ.

### 2.2 Claims that were wrong (and had to be retracted)
- "**83/83 optimizations empirically tested**" was partly a hardcoded shortlist; the saved JSONs
  actually held 53 GO / 13 COND / 17 KILL, not 47/17/19. Astra caught it.
- "Genesis mockup at 124/151 tok/s" was built on an undercounted byte model and missed launch
  boundaries; the corrected mockup (all wins, real bytes) measured 128–141 tok/s and needed collisions
  removed (dual-stream events, split launches) before it was real.
- "**85.9 tok/s**" from W01 was fake: `kda_post_q8`/`ffn_post_q8` returned early (no GEMVs, no
  AllReduce). The honest number after the fix was 73.6 tok/s.
- Repeatedly an experiment ran the **wrong binary/HSACO** (e.g. `vj_universal_vm.hsaco` is loaded while
  only `_nolicm` was rebuilt) or a **stale `.o`** from `rsync -a` timestamps. Always verify which code
  object the engine actually loaded.

### 2.3 GPU faults caused by agent-written code
- **64-bit pointer through 32-bit `__builtin_amdgcn_readfirstlane`** → GPU VM page fault → safety latch,
  card 48 failed BACO resume, reboot required. Now `s_bfe_i64 == 0` is a hard gate.
- **Untracked inline-asm `buffer_load_*` + manual `s_waitcnt vmcnt(>0)`**: 3 for 3 bad
  (`ds-v5-08` hang, `ds-v6-02` NaN, `ds-v6-05` UTCL2 page fault on all 3 GPUs). LLVM builtins
  (`__builtin_amdgcn_raw_buffer_load_b128`) were rock-solid. Now mechanically banned offline.
- **`kernarg_bytes = 32` instead of 24** for a `VJ_VM_LOOP` kernel: `hidden_block_count_x` landed at
  offset 32, `gridDim.x` read 0, `for (row = wg; row < rows; row += 0)` pinned every CU → multi-card
  reset → PC froze, hard reboot. The ELF notes + host struct must always be audited together.
- **AQL ring overflow:** 2,048 packets per queue; M=64 batched prefill emitted >3,300 → hard freeze.
- **`grid_sync_240` (240-WG in-kernel atomic barrier):** ~228 µs per barrier, +18.9 ms/token.
- **Zero VA handed to `be_->download`** (`s.mtp.head_hcq_va` vs `r0.mtp.head_hcq_va`) → page fault.
- **Missing `__threadfence_system()` / `buffer_wbinvl1` around BAR0 handoffs** → non-deterministic
  garbage or hangs (UC flags overtaking COH-WC payload; stale L1 lines across persistent barriers).
- **GPU resets that wedge the SMU** (`<pci-48>` `EBUSY` on hwmon) require a reboot; only transient
  infrastructure latches are recoverable with `gpuq recover`.

### 2.3b gfx906 micro-architecture traps (all learned the hard way)
- **No separate `vscnt` on gfx906:** `vmcnt` counts prior-row stores too; entering a pipelined loop
  with a store in flight returns the wait early → NaN at step 28.
- Persistent grid barriers need `__threadfence()` before and `buffer_wbinvl1` after; removing the
  unconditional invalidate from `grid_barrier` broke L1D coherency.
- `ds_bpermute` is expensive; `readfirstlane` on a 64-bit value truncates; `v_mul_lo_u32` in inner
  dequant loops is a gate failure; `alignas` on types is rejected by this clang in some contexts.
- LDS is 64 KiB per CU; >16 KB per WG drops occupancy; `ds_read_b128` bank conflicts matter.

### 2.4 Process mistakes
- **Stacking many changes before testing.** Multiple times 4–8 patches were applied at once, then 10 GPU runs were burned debugging them together. The rule that emerged: one patch, one measurement, one merge.
- **Not testing each worker's result before declaring it done** (the human had to insist: "test each agent's individual changes in real GPU runs").
- **OOM freezes:** 20 parallel agents each running `ninja -jN` exhausted 62 GiB RAM → PC freeze/reboot. Fixed with 10 workers, `nice -n 15`, `-j2`, and a 4-slot `flock` compile lock.
- **Workspaces in `/tmp` were lost on reboot.** Moved to `/srv/dev-bulk/vj-swarm*/`.
- **Repeated CLI/flag guessing:** `--sweep-arms` doesn't exist (`--warm-arms`), `gpuq run --name` doesn't exist, `vegajet run --universal` vs `vegajet universal`, `--dry-run` missing on `run`, `gpuq --cards` takes IDs not a count. Check `--help` once instead of guessing.
- **The "just one more fusion" treadmill.** After ~14 waves of micro-fusions the remaining time was dominated by launch/barrier/norm overhead, not the kernels being tweaked; the human repeatedly had to push back to structural changes ("multipliers, not additors").

---

## 3. Case studies (the chains worth remembering)

1. **Wave 4A-IQ16 crash (Dec 13 14:54).** A `readfirstlane` on a 64-bit VA truncated the address; GPU page
   fault; safety HOLD; card 48 failed BACO resume; reboot. Lesson: pointer-width audited gates
   (`s_bfe_i64 == 0`) exist for a reason.
2. **The "83/83" audit (Astra).** Shortlists were being reported as empirical tests. The fix was to make
   every probe executable with a negative control and published logs; the subsequent v2/v3/v4/v5 probe
   suites produced most of the durable math findings.
3. **W01 "85.9 tok/s" (Dec 14).** Faster and deterministic but wrong: the two fused post kernels skipped
   their GEMV and AllReduce because `direct_kernarg` was null when the kernargs lived in VRAM. Real
   lesson: *determinism ≠ correctness*; always compare token IDs against the reference.
4. **Pass-28 PC freeze (Dec 14 01:38).** `kernarg_bytes=32` on a VM kernel → `gridDim.x=0` → infinite loop.
   One-line host bug, whole-machine outage. Auditing the ELF's hidden-arg offset against the host struct
   is now mandatory.
5. **Ling `blk.42` MTP (Dec 14–15).** 0/47 acceptance survived ~7 fixes before the true causes were
   found: int8 `H.hn` read as FP32, `output_norm` gamma absorbed into `output.weight`, missing prompt KV,
   rank-0 1/3 vocab argmax instead of TP tropical argmax, `MoeExpertCombine d.rows=0`, BF16 router read
   as FP32, KV/RoPE off-by-one, `K` clamped. A CPU `llama.cpp` reference finally proved the remaining
   per-link rates (78.7/52.8/31.6%) are model-intrinsic, not an engine bug.
6. **`VJ_HY4_FAST_BATCH` (Dec 14).** 623 launches over 42/42 layers and 3.5× faster prefill, but garbled
   doubled tokens until three bugs were fixed (global VA map ignoring per-op strides, FFN matcher bugs,
   `readfirstlane` on the attention-gate base). Then it was 100% token-identical.
7. **Ling final wave (Dec 15).** 121.5 tok/s Raw W4 (`VEGAJET_MOE_W4_DOT8=1` + Q8 router + fast MLA W4),
   ~137 tok/s code-prompt MTP, then a final audit caught that `M<=6` verify had *regressed* `+2.5 ms`
   versus the lean `M<=4` kernel through LDS bloat (16.1 KB → 3–4 waves/CU), and reverted to the lean one.

---

## 4. The measured scoreboard at the end

**Hy4-Flash-AD-IQ2, 3× MI50, TP=3, raw M=1 (`-n 48`):**

| Config | tok/s | Status |
|---|---:|---|
| Baseline | 14.9 | reference |
| Wave 5-GU (first strictly coherent big win) | 27.5 | 48/48 exact |
| Wave 10 (fast mode) | 30.8 | diverges at token 18 |
| Pass-11 … Pass-19 (straight-line kernels) | 43.3 → 68.4 | 48/48 exact |
| Pass-22b/23 (MoE compact, U, V, X) | 73.2 | 48/48 exact |
| Pass-27b/28a/29d/… (best lossless) | 80–81 | 48/48 exact |
| Opt-in W4 dense | 91.2 | separate track |
| MTP W4 (`K=2,V=3`) | 122.5 | batched verify |

**Ling-3.2-Air-Q4_K_M (`bailingmoe3`), 3× MI50, TP=3:**

| Config | tok/s | Status |
|---|---:|---|
| First coherent run (bytecode) | 73.1 | 3/3 identical, matches llama.cpp |
| After batch 1 (lossless) | 92.7 | 4/4 identical |
| Raw W4 chain | 102.3 → 121.5 | `VJ_Q4_DOT8` MoE + Q8 router + fast MLA W4 |
| MTP (best) | ~137 (code prompt) | suffix cascade + 32K FR-Spec + fused draft |
| Prefill | 119.2 → 79.8 ms (7 tok), 66.1 ms (M=4 batch) | |

The Hy4 session's own conclusion: **~2.4 GB/GPU/token is the zero-loss floor and ~3.9 ms the HBM floor
at 840 GB/s; the remaining ~9 ms is launch/barrier/latency overhead** — so beyond ~40 tok/s only
structural changes (fewer launches, fewer barriers, W4/MoE-native formats, batched verify) move the needle.

---

## 5. Rules for the next session (condensed checklist)

1. **Never trust a number without: token parity, 3–4 repeats, warm runs, and a flanking baseline in the same load.**
2. **Gate before silicon:** VGPR class, 0 scratch, 0 SGPR spills, `.text < 24576`, `lds_dword=0`,
   `s_bfe_i64=0`, `buffer_wbinvl1` only where intended, ELF `hidden_block_count_x` offset == host
   `kernarg_bytes`, `grid_x` in workitems, AQL packets/token × M < 2048.
3. **One change at a time, serial merges, snapshot `verified-src-vN` after each verified win.**
4. **Prefer ≤40 VGPR and 240 WG; reject any streaming fusion above 48 VGPR** unless silicon proves otherwise.
5. **Parity bugs: dump a layer and diff. Speed bugs: sub-phase timestamps / PMC counters.** Never guess.
6. **A win that regresses when stacked is not a win.** Re-run the stack, keep only the combination that wins.
7. **Respect `gpuq`:** never bypass a latch; use `gpuq recover` only for transient infrastructure
   verdicts; a hardware refusal is final.
8. **Write every new failure into a ≤45-line skill** (merge before adding; 15–18 skills max) so it is paid once.
9. **Keep offline workers in persistent directories, pause compilers during cold model loads, and cap
   concurrency** so the machine stays responsive.
10. **When the human says "just read it all", read it all** — but keep durable notes on disk while doing it,
    because context is the first thing that runs out.

---

*Source: `/tmp/opencode/agy1` (readout.py, transcript.final.txt, rest-highsign.txt, lessons-running.md).
The full transcript remains on disk at `~/.agui/agui2$HOME/antigravity-cli/conversations/<uuid>.db`.*
