# AGY1 DEEP AUDIT — `0b0d3e8d`, 8,006 steps, Dec 13 13:38 → Dec 15 23:27 UTC (57.8 h)

Produced from the conversation DB (`~/.agui/agui2$HOME/antigravity-cli/conversations/<uuid>.db`)
via `/tmp/opencode/agy1/readout.py`, per-step metadata timestamps, and the extracted transcript.
Method for every table is stated; where a number is an estimate I say so. Step numbers are the DB `idx`
(`@N` in the transcript); times are UTC.

Related persisted files: `AGY1-SESSION-LESSONS-LEARNED.md`, `readout.py`, `lessons-running.md`, `wallclock2.py`.

---

## 1. 58-hour wall-clock autopsy

**Method.** Each step's duration = next step's metadata timestamp minus its own (8,022 timed steps).
Gaps > 15 min are counted as *idle* (human away / overnight / reboot downtime) and not attributed.
The remaining 35.5 h are attributed by keyword classification over each step's own text plus the next 3
steps (first matching category wins: GPU fault > harness failure > reload > parity/MTP > collision >
win > other work). This is a coarse attribution of bursts, not a per-task stopwatch; treat ±15–20%.

| Category | Attributed | Evidence |
|---|---:|---|
| (e) Parity / phantom-bug chases (`blk.42` MTP, doubled tokens, 1/4 non-determinism, token-ID mismatch) | **17.35 h** | e.g. `@369` 12-13 14:15 (54 s), `@454` 14:29 (123 s); `blk.42` chases span 12-14 15:00 → 12-15 23:00 |
| (f/g) Remaining productive work: builds, edits, microbenches, merges | **8.59 h** | 4,792 steps |
| (b) Cold model reloads | **2.53 h** | 224 `load + upload` lines; one arm at `@4534` 12-14 18:39 took 895 s |
| (a) GPU faults / hangs / latches / wedges | **2.38 h** (direct) | 16 HOLD clusters (first `@774` 12-13 14:54), 15 `TRIPPED` clusters, 12 page-fault clusters, 5 warm-swap refusals |
| (c) Debugging stacked multi-patch collisions | **2.15 h** | e.g. `@61` 12-13 13:46 (76 s), `@1213` 16:14 (169 s) |
| (f) Verified wins explicitly logged as such | **0.29 h** | 130 steps |
| **Idle gaps (>15 min, 12 of them)** | **22.33 h** | incl. 8.0 h overnight (`@3396→3397` 12-14 02:40→10:40) and 9.7 h (`@6388→6389` 12-15 01:50→11:29) |

Span 57.81 h = 35.5 h active + 22.3 h idle. The *reboot/freeze* cost hides inside the idle column
(PC got wedged and had to be rebooted at least twice: 12-14 ~01:38 and 12-15 ~20:30; card wedges that
needed driver resets are counted in row (a)).

**Top 3 time leaks to eliminate for DeepSeek-V4.1-Flash-1214:**
1. **Parity/phantom chases (17.35 h, ~49% of active time).** Root fix: first-failing-layer dump
   (`VJ_DUMP_LAYER` + diff) and an independent CPU oracle (llama.cpp / numpy reference) on the very
   first mismatch, plus a rule "no third retry without a new MRI datum". On DS4.1 this pays off
   immediately on the MLA/MTP paths.
2. **GPU faults and latch cycles (2.38 h direct + ~2 h of reboot idle; 16 HOLD clusters).** Root fix:
   close the mechanical gate gaps in §3 (they are exactly the fault classes we hit) and add the
   preflight resource checks (`AQL packets < 2048`, `hidden_block_count_x` offset audit, no inline-asm
   `buffer_load`).
3. **Subagent harness/quota churn (2.26 h + multi-hour stalls).** Root fix: run workers on a harness with
   no observation cap (`pi -p`), give them no token/time limit, and never let a whole wave depend on one
   provider's quota.

Runner-up: cold reloads (2.53 h) → always `--warm-arms`, resident weights (15 ms hot-swap verified at
`@4648` 12-14), and batch 3–4 candidates per load.

---

## 2. Left-on-the-table audit

Every item below showed real promise and was dropped, reverted or deferred. Paths are as recorded in the
session; items whose worktree was under `/tmp/vj-wt-ling-*` were lost when `/tmp` was wiped by a reboot
(that itself became a lesson: swarm dirs moved to `/srv/dev-bulk/vj-swarm*`). "Transfers" is my judgement
for DeepSeek-V4.1-Flash-1214, which is MLA + mHC + Engram + grouped MoE.

| # | Item | Artifact path (as in session) | Why it didn't land | Transfers? |
|---|---|---|---|---|
| 1 | **Large-M prefill suite** (`vj_prefill_gemm_q8` 32×64/64×64 DP4A, `vj_mla_flash_prefill`, `vj_vm_moe_iq_grouped`) — all gate-passed, 57.1% DP4A peak, 50/50 parity | `genesis-v2/ds-prefill-gemm-tile/`, `ds-prefill-mla-flash/`, `ds-prefill-moe-grouped/`; wiring `ds-wire-prefill-suite/wire_prefill_suite.patch` | 1-line rebase conflict at `vm_engine.hpp:335`, duplicate `VJ_BAR0_AR_BATCH`; only the BAR0 batch part got live; final prefill still ran serial (79.8 ms / 7 tok) | **Yes** — biggest prefill win available |
| 2 | **7-WG Split-KV MLA** (12.7× flatter context scaling: +0.07 ms over 47 tokens vs +0.86) | `ds-w24-mla-splitkv/` (v3 `mla_splitkv_v3.patch`) | v1/v2 reverted on `1/4` non-determinism (missing `__threadfence` + `buffer_wbinvl1`); v3 fixed but was not re-merged before Ling wrap-up | **Yes** (long-context MLA) |
| 3 | **`kq_super_fuse`** (−80 launches: gu+requant+down into one persistent grid) | `ds-w23` worktree (`/srv/dev-bulk/vj-swarm*`) | Rejected live: +1.04 ms/tok and `1/4` non-deterministic (640-WG down + 64-WG gu squeezed into 240 persistent WGs) | Partially (launch collapse is still the right idea) |
| 4 | **C2 barrier-free AQL chaining** (209/316 boundaries barrier-free) | `OPUS-4` / `opus-d-300tok-arch/launch_collapse_design.md`, `opus-r-aql-c2-chain/aql_chain.patch` | Rejected live twice: +1.38 ms and +0.14 ms, `1/4` non-det (spinning CU contention, L1 invalidation). `gpuq dead end` recorded in skills | **No** as implemented; the AQL packet-preparation part yes |
| 5 | **`kq_down + ffn_post` mega-fuse** (−0.60 ms/tok, 93.0 tok/s GPU) | `/tmp/vj-wt-ling-19/` (lost) | `NaN` in host argmax at `pos=6`, reverted | Yes if the NaN binding is fixed |
| 6. | **`VEGAJET_DFLY2_FAST` TP=3 drafter** (`vj_dfly2_fast.hsaco`, 175/175 checks, target <1.5 ms draft vs 13.4 ms) | `ds-dfly2-ultra-fast-kernel/vj_dfly2_fast.hsaco`; wiring `ds-wire-dfly2-fast-tp3/wire_dfly2_fast_tp3.patch` | Opus AE found LDS `__syncthreads`, `wg_x`, unbounded spin-wait, RoPE-half and theta defects; quarantined before going live | **Yes** (draft speed) |
| 7 | **`ds-v5-08` router+shared fast** | `/srv/dev-bulk/vj-swarm-v6/QUARANTINED-GPU-HANG-v5-08` | Hung MI50 `<pci-48>` on step 0 (SMU `EBUSY`, reboot) | No (unsafe as built) |
| 8 | **`ds-v6-05` MLA W4 prefetch** | `QUARANTINED-GPU-FAULT-v6-05` | UTCL2 page fault on all 3 GPUs (inline-asm buffer_load) | No |
| 9 | **`W18 v2/v3` straight MLP** (+2.3%, then exact SASS race fix) | `/tmp/vj-wt-ling-18/straight_mlp_v3.patch` (lost) | v1/v2 failed determinism; v3 lost the batch-1 warm A/B (85.1 tok/s vs 92.1) | Yes (the `glc slc` + `s_waitcnt` rule) |
| 10 | **`W28` dense-W4 v2** (+4.5%: 11.43→10.92 ms) | `/tmp/vj-wt-ling-28/` (lost) | Held on the shared `1/4` non-determinism; never re-verified after the arena fix | Yes |
| 11 | **`W06 v2` fused `kq_gu_q8`** (30–40 VGPR, −40 requant launches) | `/tmp/vj-wt-ling-06/kq_dpp_v2.hsaco` (lost) | Only +0.07 ms net and `1/4` non-deterministic under `VJ_LING_KQ_FUSED=1` | Partially |
| 12 | **`opus-straight-mla-dense`** (94.4 tok/s, −0.20 ms) | `genesis-v2/opus-...` | Token parity caught a repetition loop (`16 13 468 2538...`) → reverted | Yes if parity fixed |
| 13 | **`W14` epilogue hook** (`vj_ling_epilogue.hsaco` 20/14 VGPR) | `/tmp/vj-wt-ling-14/` (lost) | Splitting the epilogue out added +14 launches (+0.11 ms) | No as split |
| 14 | **`PW-21` MPK 60-CU event DAG** (1.33× modeled), **`PW-22` on-chip activation folding**, **`PW-23` NF4 Hadamard**, **`PW-19` MTP GEMM**, **`PW-20` tiled prefill GEMM** | `probes/v5/probe_v5_3_mpk_cu_dag.py`, `probe_v5_4_tensor_folding_audit.py`, `probe_v5_1_qtip_nf4_lloydmax.py`, `probes/v4/probe_v4_2_mtp_roofline_and_isa.py`, `probe_v4_3_prefill_gemm_and_isa.py`; compendium `probes/PROVEN-WINNERS-COMPENDIUM.md` (PW-17..PW-25) | Verified offline but only exercised in the mockup; the real engine pivot happened first | **Yes** (PW-22 epilogue fold later re-appeared as a live win) |
| 15 | **Hadamard+Q4 dense (Tier-2)** — cuts GPU-0 floor to ~1.72 GB (2.05 ms floor) | `probes/v1/probe_v5_svd_hadamard_q4.py` … `probes/matrix/cat7_experimental_math.py` | Accuracy policy never authorized; also needs a real end-to-end eval | Yes as an accuracy-gated track |
| 16 | **Signed 1,296-entry quartet LUT** (bit-exact, 5,184 B) for Down | `probes/v2/probe_v2_4_new_math_ideas.py`, Astra `quad.py` | +2.88 GiB/GPU for Down only; later LUT probes measured 1.3–57× slower than `v_dot4` | No |
| 17 | **Delayed IQ2 rescaling** (66.67% fewer scale groups) | Astra `math_probe.json`; `probes/...`; `ds-iq2-quartet-lut` | Row-flush `d` is not uniform across a row (0.08–44.4% mis-scale) → invalid as stated; only the sub-block part survived (SGN2) | Partially |
| 18 | **`blk.42` MTP at scale** (accept 0.62–0.91 measured at K=1) | `ling_blk42_mtp.patch`, `mtp_accept_boost.patch`, `blk42_accept_fix.patch` | Many fixes landed but final K=2..3 acceptance stays model-bound (78.7/52.8/31.6% per link, proven vs llama.cpp) | Yes (the fixes, not the expectation) |
| 19 | **Multi-head latent KV reuse** (4 heads share one KV tile) | Proposed at `@1353` 12-13 17:xx; never implemented | Only matters at 4K–32K context; the bench is n=48 | Yes (long context) |
2. | **DFly2-B6 + fast M≤6 end-to-end** | `opus-ab-dfly2-b6-drafter/`, `opus-ac-fast-m6-verify/`, `ds-wire-m6-verify/` | Works losslessly (τ=4.01 offline) but live verify was 52–65 ms/step → still slower than raw 81 tok/s; then the M≤6 verify was reverted to M≤4 (LDS bloat, +2.5 ms) | Yes (batched verify path) |

---

## 3. Mechanical gate gap check

Compared every GPU-fault root cause from the session against the real `tools/vj_strict_gate.py`
(8,416 B, mtime Dec 15 21:35), `vj_hsaco_gate`, `vj_isa_scan` and the build/run scripts on disk.

**Already mechanically enforced** in `vj_strict_gate.py`:
`vgpr_count > 48` (target 40), `private_segment_fixed_size > 0`, `sgpr_spill_count > 0`,
`code_bytes >= 24576`, `lds_dword > 0` (via `vj_isa_scan`), AS0 `flat_load/flat_store`,
`v_mul_lo_u32` in dequant loops, inline-asm `buffer_load_*` (source scan, `--src`), and manual
`s_waitcnt vmcnt(>0)` in inline asm (source scan).

**NOT mechanically enforced:**

| # | Fault class from the session | Currently enforced? | Where it is caught today |
|---|---|---|---|
| 1 | `s_bfe_i64 > 0` (64-bit pointer truncation → page fault, Wave 4A) | **No** | Only ad-hoc `llvm-objdump | grep -c s_bfe_i64` in commands; neither `vj_hsaco_gate` nor `vj_isa_scan` checks it |
| 2 | ELF `hidden_block_count_x` offset == host `kernarg_bytes` (Pass-28 freeze) | **No** | Manual `llvm-readelf --notes` audits written by agents (`kernarg_audit.py`); no build-time assert |
| 3 | AQL ring capacity `dispatches × M < ring_packets` (2,048; M=64 overflow) | **No** | `kfd_runtime.cpp:1330` sets 2,048 and `aql_wait_space` blocks at submit time; no preflight refusal, no assert |
| 4 | `BatchDispatch.grid_x` in workitems (`wgs × wg_x`), not workgroups | **No** | Only caught by a GPU hang (Pass-31c) |
| 5 | `buffer_wbinvl1` / `__threadfence_system()` ordering around BAR0 handoffs | **No** (static ordering is not checkable; only the vmcnt ban exists) | Skills + kernel review; failures show as `1/4` non-determinism |
| 6 | Wrong/stale HSACO or stale `.o` (source-binary skew) | **No** | `warm swap` module hash check covers hot-swap only; a plain run can load a stale object |
| 7. | `VA == 0` before KFD upload/download (W05 page fault) | **No** | Source review; fail-closed guards added by hand |
| 8 | Value-arena aliasing (`eq/es↔fn`, `gn↔fa/be`) | Partial | Packer refuses overlaps at runtime, but the baseline itself had overlaps that passed |
| 9 | Occupancy target warnings (`-Wpass-failed`) | **No** | Ignored in build logs |
| 10 | `ds_bpermute` count / LDS bank conflicts | **No** | `lds_dword` only counts MUBUF-to-LDS; `ds_read` conflicts are not policed |
| 11 | `buffer_wbinvl1` inside hot loops | **No** | Counted by hand |
| 12 | Determinism (`3/3` or `4/4` token-identical) | **No** (procedure, not a gate) | Agent discipline / `--sweep` comparison |

Highest-value additions for DS4.1: #1 `s_bfe_i64 == 0` and #2 kernarg-offset audit into
`vj_hsaco_gate`/`vj_strict_gate.py`, #3 an AQL preflight assert, #4 a host-side
`grid_x % wg_x == 0` check, and #6 a sha256 manifest check before every run.

---

## 4. Sub-agent & prompting ROI scorecard

**Method.** Mention-level tally over the extracted transcript: each worker token co-occurring with
"merged/kept/verified win" vs "rejected/reverted/quarantined/hang/fault/failed". This measures
*attempts* (each candidate is reverted then retried), not final verdicts.

| Evidence | Count |
|---|---:|
| Worker mentions with failure/revert context | **489** |
| Worker mentions with merged/kept context | **163** |
| Ratio | **~3 failure mentions per 1 merge mention** |

Per-worker (top by activity): `W05` 6 win / 14 lose, `W01` 7/10, `ds-v7-08` 1/12, `ds-v8-05` 1/10,
`W19` 5/8, `W27` 3/9, `W26` 2/10, `W10` 6/6, `W09` 3/7, `ds-v6-05` 0/8 (quarantined), `ds-v5-08` 0/7
(quarantined)… The most retried lanes were exactly the hardest ones: `blk.42` MTP, `M≤6` verify,
MLA split-KV, `kq` fusion, and `ffn_pre` occupancy.

Of ~60+ candidate patches live-tested on silicon, roughly **17 merged** (e.g. `opus-kda-fuse-post`,
`opus-mega-fuse-down`, `opus-mtp-250`, `ds-w36-head-screen`, `ds-v3-06`, `ds-v5-07`, `ds-v7-06`,
`ds-v8-10`, `ds-v9-03`, `ds-v11-01`, `ds-v11-10`, `ds-v11-04/07/09/11/13`, `ds-ffn-pre-post-v2`,
`W13` host-pre, `W09` head, `W20/21`, `W12`), **~40 rejected/reverted**, **2 quarantined**. The
`codeaf` harness produced almost no accepted patches; `pi` and `claude` produced most of them.

**Top 5 failure patterns in how the coordinator briefed workers:**
1. **Briefs without the exact live failure** ("fix `blk.42` 0/47" instead of "dispatch 6 fails with `ed.experts=0`, here is the dump") → workers guessed for hours. Fixed once every retry got a `DIAGNOSIS.md` with MRI numbers.
2. **No hard register/occupancy budget** → workers "won" by unrolling into 53–83 VGPR, then lost 3–8 ms on silicon (`kq_gu_q8` 54 V, `kda_recur` 62 V).
3. **Stacking several patches before individual silicon verification** → collisions (W4-01/02 NaN, v6-05+07 hang, v24 arms), and days of bisecting.
4. **Allowing C++ host wiring without a compile gate** → failed hunks, wrong binaries, `vegajet` built from a stale tree.
5. **No check that the worker's artifact is the one the engine loads** → repeated phantom results from stale `.o`/HSACO.

**Human interventions that actually unstuck the session (exact):**
- "use the gpu fully you have fully authorization just go" (@110-ish) → forced execution over planning.
- "dont launch any native subagents only codex or claude" → constrained the worker mix.
- "remember our optimization goal is 200-300toks raw decode… dont get lost in the weeds" → re-aimed the campaign.
- "Do not wait passively for Opus… Avoid repeatedly redesigning unrelated infrastructure" → forced parallel tracks + consolidation.
- "How do I force you to actually… run small and quick tests in parallel?" → the probe-first mode that produced the v2–v5 probe suites.
- "don't give the sub agents a token limit or a time limit" → workers stopped dying at 400 turns.
- "The subagent that you launched was a neon sub agent. Close that motherfucker down." → usage conservation.
- "don't stack ds-v3-01 and ds-v4-03 blindly" → merge-order discipline.
- "prioritize larger jumps… not the 0.1 ms jumps" → shifted from micro-fusions to structural cuts.
- "pls test each agent's individual changes in real gpu runs; resume the agents if they stopped early" → the one-patch-one-measurement rule.
- Repeated `sudo` clears of `HOLD`/`TRIPPED` and 2 PC reboots; installing `gpuq recover` so the agent can clear only transient latches itself.

---

## 5. Persistence

This report: `$HOME/AGY1-DEEP-AUDIT.md`.
Copied to `/srv/dev-bulk/vj-swarm/postmortem-agy1/` together with `readout.py`,
`AGY1-SESSION-LESSONS-LEARNED.md`, `lessons-running.md` and `wallclock2.py` so nothing depends on
`/tmp` surviving the next reboot. Regenerate the full transcript from the DB any time with:
`python3 /srv/dev-bulk/vj-swarm/postmortem-agy1/readout.py`.
