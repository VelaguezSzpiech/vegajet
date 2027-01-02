# VegaJet `sprint/v0.2-base` on the 3× MI50 rig — 2026-12-01

> **CURRENT RIG STATE — 2026-12-11:** 1200 W PSU; 200 W per MI50; 1140 MHz HBM on all cards; MaxVoltageGfx 4100 and stock HBM timings. Agent/harness HBM hard stop 75 °C; guard kill 80 °C HBM/edge/VR and 90 °C junction; 0 UE/DE. Warm HBM read 841.3–841.9 / 840.8–841.5 / 839.7–841.2 GB/s (0c/45/48), TP=3 33.38/33.33/33.29%. Older conflicting policy and rig-state statements below are historical and superseded; see `$HOME/local-ai/RIG-POLICY.md`.

Session `hermes-vj-1201` (Hermes desktop). Status: **ACTIVE**. Companion to `vegajet-status-2026-11-26.md`
(private integration workspace) — this file covers the **public** repo checkout `~/src/vegajet`, branch
`sprint/v0.2-base` @ `f59429a`, whose ancestor is the exported `v0.1.2` tag.

## 1. Corrections to the masterplan pack (`~/.hermes/profiles/vegajet/masterplan/`)

The pack's `SCHEDULE_REVISED_2026_12_01.md` and `KICKOFF_PROMPT_SESSION1.md` were written from the repo alone and
carry three premises that are false on this machine:

| Pack claim | Live fact (2026-12-01) | Evidence |
|---|---|---|
| TheRock 7.12 is not installed; owner must choose "install 7.12" vs "rework 19 kernels" | Installed at `$MNT/coding/opt/therock-7.12` (symlink `~/therock-7.12`), 13 GB, HIP 7.12.60610, AMD clang 22.0.0git; `amdgpu-arch` lists gfx906 ×3 | `bin/hipcc --version`, `lib/llvm/bin/amdgpu-arch` |
| gfx906 build fails: 16 targets / 15 hsaco objects | **Green with 7.12**: 42/42 code objects `hsaco gate PASS`, 0 B spill; the 6.4.1 failure was the toolchain | §2 |
| VegaJet has never run on a GPU | The engine (v0.1.1/v0.1.2 lineage, private workspace `$MNT/coding/projects/vegajet-v011-integration`) ran TP=2 at ~152 tok/s and TP=3 at ~176 tok/s, 129/129 parity. Only the *sprint/v0.2-base additions* (the 31 code-complete ids) are unrun | `vegajet-status-2026-11-26.md`; `git log wip/v012` there |
| Model `Ornith-1.5-122B-AD-IQ3_XXS-IQ2_S` (47.6 GB) | The engine's reference layout is **Ornith-122B-AD-D4** (`README.md:144`), at `$MNT/ai-active/LocalAI/models/ornith122b-ad-d4/Ornith-122B-AD-D4.gguf` (45,167,448,128 B). `$MNT/ai-active` does not auto-mount: `sudo mount -o ro $MNT/ai-active` | `ls -la` after mount |
| No XGMI | Still true (KFD io_link type 2, PCIe). But P2P over PCIe BARs works: 6/6 links since the <pci-48> VBIOS flash | changelog A9/A12, F4 |

## 2. J0 — gfx906 build with TheRock 7.12 (no device access)

```bash
cd ~/src/vegajet
cmake --preset gpu-gfx906 -DVEGAJET_ROCM_PATH=$MNT/coding/opt/therock-7.12
cmake --build build/gpu-gfx906 -j 16
```

- First pass: 697/698 steps; **42 × `hsaco gate PASS`**, 0 gate failures. Waivers in effect, all within their
  ceilings: `vj_vocab_q8_dp4a_argmax{,_batch}_kernel` 63 VGPR (stream limit 48, waived to 63),
  `ornith_gdn_wy_prefill_quant_kernel` 65 (tiled limit 64, waived to 65).
- One failure, host-side: `tests/test_ir_gpu_bind.cpp` → `tests/ir_gpu_fixture.hpp:16` GCC 13 `-O3`
  `-Warray-bounds` false positive on the inlined copy of a one-element `Dims` vector (`-Werror`). This target only
  exists when `VEGAJET_CPU_ONLY=OFF`, so GitHub CPU CI never compiled it.
- CPU gate on the fix (2026-12-01): ctest `100% tests passed, 0 tests failed out of 250` (2 expected skips),
  lint rc=0, privacy rc=0, `ci_regression.py --cpu-only` → `CI cpu-only: PASS (5 stage(s), 0 failing)`
  (opt 249, san 248). Commit/push awaits the owner.
- Fix (local, uncommitted): construct the `Dims` passed to `GraphBuilder::weight` from
  iterators and move `shape`/`f` into `CpuTensor::floats`. Second pass: **build rc=0, 0 FAILED, 42 hsaco files**.

## 3. Rig preconditions for `ops/rig_jobs/MANUAL_RUN.sh` (not yet done — owner decision pending)

- `sudo mkdir -p /var/lock/vegajet /data/vegajet && sudo chown $USER …` (both absent).
- `VEGAJET_MODEL_PATH=$MNT/ai-active/LocalAI/models/ornith122b-ad-d4/Ornith-122B-AD-D4.gguf`,
  `VEGAJET_ROCM_PATH=$MNT/coding/opt/therock-7.12`.
- All GPU load through `gpuq` (`~/.local/bin/gpuq`, expects 3 MI50s); MANUAL_RUN's own `tools/rig_queue.sh`
  lock is separate and does not replace gpuq.
- Card <pci-45> has steady correctable HBM ECC (~10 CE per soak, 0 UE); J2's TP=3 leg needs it.
- Live at 13:35 CET: gpuq FREE, kfd=0, VRAM 20/20/20 MiB, caps 150/150/150 W, guard heartbeat 1 s.

## 4. `scripts/golden_check.py` / `GOLDEN.md` maintenance

- **G-HW-01** and **G-SF-07** rewritten for the 3-card state (unique_id identity on VBIOS 113-D1631700-111;
  150 W via `mi50-autosetup`, `power1_cap_default`/`_max` = 150 W). Both PASS live. Old text marked SUPERSEDED.
- **G-SF-16/18 still FAIL — left failing on purpose.** vifted now runs a zero-RPM idle mode
  (`/opt/vifte/vifte/live_safety.py:110-148`: wakes on >5 % busy, HBM ≥ 50 °C or junction/VR/edge ≥ 58 °C);
  observed pwm4 = 0, fan4 ≈ 449 RPM at junction 49–51 °C. That contradicts the older rule "never restore silent
  zero-duty zone" (`~/.omp/agent/AGENTS.md`, CoolerControl era). Policy question for the user; the validator is not
  weakened (rule D5).

## 4a. Running GPU steps under gpuq (2026-12-01)

- `gpuq run` hard-caps a window at **1800 s / 4 model loads** (`HARD_MAX_SEC`, `HARD_LOADS`); MANUAL_RUN needs hours
  and ~15 loads, so it is split: `scripts/vj_rig_step.sh W1|W2|W3` runs MANUAL_RUN's own commands for one step group
  and appends to the same `SUMMARY.txt`. W1 = VJ-403-devices + J1, W2 = J2 TP 1,2, W3 = J2 TP 3.
- `gpuq check` still carries a stale 100 W-era rule ("> 180 s at 150 W needs 100 W"); `gpuq run` does not enforce it.
  A gpuq rework (campaign windows, built-in RAS stop, chained steps) is being written on a copy by a subagent.
- `scripts/vj_ras_watch.py`: stops the window's process group on any UE/DE, new bad page or amdgpu
  fault/ring-timeout/reset line (CE logged only). Tested: normal exit, `--selftest` stop path (group stopped in
  1.2 s, rc 3), regex accepts amdgpu faults and ignores NVRM noise.
- `~/.config/vegajet/hw_profile.json` is global and J1's `doctor --bench` rewrites it: backup
  `backups/hw_profile.pre-hermes-vj-1201.json`.
- Card mapping in MANUAL_RUN: KFD scan positions 0 = 0c, 1 = 45, 2 = 48 — every "cards 0,1" TP=2 step uses 0c + 45
  (the CE card).

## 4b. Closure map findings (subagent report, verified live where marked)

- About 18 ids are closable through MANUAL_RUN on this rig (VJ-105, 107, 109, 201 plan, 203, 204, 210, 212 audit,
  213, 215, 217, 219, 220, 221, 400 CPU half, 403, plus gate rows of 111/222/313).
- **VJ-309 is newly closable here** (live: `vulkaninfo --summary` lists three "AMD Instinct MI50/MI60 (RADV
  VEGA20)" via radv) — **but** `backends/vulkan/vk_backend.cpp:84-97` picks the *first discrete device*, which on this
  box is the RTX 3070, so VJ-309 as written would test NVIDIA, not RADV. Fix (env `VJ_VK_DEVICE`) in progress.
- Not closable here (live): VJ-308 (`mkosi` absent), VJ-211 (all three BAR0 = 32 GiB; needs a small-BAR host),
  VJ-208 KFD/SDMA half (ring-backend targets not in this checkout).

## 4c. First silicon results and the defects they exposed (2026-12-01, all through gpuq)

| Time (CET) | Window | Result |
|---|---|---|
| 13:59 | W1 | **VJ-403-devices PASS** (standalone KFD C consumer: 1 device, 240 SIMD, 34342961152 B). J1 FAIL in 0.1 s: every bench step refused at TP=1 |
| 13:59 | W1 | `doctor --json`: **30 PASS / 0 WARN / 0 FAIL** on real sysfs (all 3 cards, RAS 0) — VJ-210 evidence |
| ~14:03 | probe | `doctor --bench`: `[WARN] roofline calibration: KFD runtime unavailable (FATAL: zero-spill preflight … ornith_vocab_argmax_q4a8_batch16_kernel=0B sgpr_spill_count=100 …)` |
| ~14:05 | probe 2 | after the waiver: **HBM stream measured** 0c 841.2 / 45 746.3 / 48 839.7 GB/s (`s_memrealtime`), RAS 0 — first kernel dispatch of `sprint/v0.2-base` on silicon |

Defects found, fixed locally (CPU gate + commit pending):
1. **MANUAL_RUN J1 ran golden capture at TP=1** (`golden_capture.py` default). AD-D4 needs 42.8 GiB/GPU at TP=1.
   Fix: `--tp 2 --cards 0,1` (same pair as VJ-220).
2. **Runtime zero-spill preflight (commit 22b3af7, 2026-11-30, CPU-only) rejected the whole hsaco dir** because the
   frozen-oracle kernel `ornith_vocab_argmax_q4a8_batch16_kernel` reports `sgpr_spill_count=100` (0 B private,
   0 VGPR spill = SGPRs spilled to VGPR lanes, no scratch). The *identical* code object (same metadata) ran 129/129
   in the private v0.1.2 tree, whose runtime had no such preflight. This blocked **every** engine load (bench,
   serve, qualify). Fix: named lane-only waiver in `core/hsaco_gate.cpp` (still refuses scratch or VGPR spill on it,
   and any other kernel's SGPR spill); test cases in `tests/test_cold_spill.cpp`.
3. **`doctor --bench` failed silently** (discarded the runtime error, wrote sysfs *estimates* as the profile).
   Fix: `[WARN] roofline calibration: …` with the reason.
4. **`doctor --bench` writes the global `~/.config/vegajet/hw_profile.json`** that the private builds also read.
   `scripts/vj_rig_step.sh` now keeps the run's copy and restores the pre-session file after every group.
5. **Vulkan backend picked the first discrete device = the RTX 3070** (VJ-309 would have tested NVIDIA). Fix:
   `VJ_VK_DEVICE` (index | substring | substring#N), `RADV#0/#1` in `ops/rig_jobs/VJ-309.sh`, CPU test
   `test_vk_device_select`. The subagent's draft had the Vulkan enum values swapped (discrete=4/CPU=2), changing the
   unset default; corrected in review.
6. **`vegajet bench --tp N` did not limit the GPUs**: the frozen Ornith engine runs TP = every visible GPU
   (`ornith_gpu.cpp:1116`, `rt.num_gpus()`), so `--tp 2` on this rig ran **TP=3** and still wrote `"tp": 2` into
   `perf.json`. Fix in `cli/bench.cpp`: with no explicit `--gpu`/`VJ_GPU_DEVICES`, pin the selection to the first N
   cards; warn when an explicit selection disagrees with `--tp`.
7. gpuq `_finish` can die on `StateLock: could not acquire state.lock within 10s` after the work finished
   (window still released) — same as changelog F13; to fix in the gpuq rework.

## 4d. W1 rerun — PASS (14:06–14:13 CET, gpuq 460 s, RAS deltas 0 on all three cards)

| Step | Result |
|---|---|
| VJ-403-devices | PASS |
| J1 doctor-json / hw-profile | rc 0 / rc 0 (calibration measured; global hw_profile restored afterwards) |
| J1 perf (157 s) | **raw tg128 177.56 tok/s** (5.63 ms/tok, eff. HBM2 1115.7 GB/s), Tier-1 code parity **32/32 PASS**, pp512/pp2048 (w4a8) 814.7/695.3, MTP K=4 158.46 (5/129, first_diff 2 = documented drift), **Hybrid 190.83 tok/s, code lossless 29/129 (first_diff 7)**, tg512 Hybrid 273.38; power mean 132–137 W/card |
| J1 parity-code (155 s), logits | rc 0 |
| Golden set | complete (`manifest.json`) — **but captured at TP=3** (defect 6) |

Engine identity (recon subagent): public `models/ornith/ornith_gpu.cpp` = private `0a3388d` + SPDX line; all v0.1.2
GPU features present. So raw 177.56 vs private W22 176.2 is a match; the Hybrid gap (190.8 tok/s and 29/129 vs W22
417.6 tok/s and 129/129) is open and under diagnosis (subagent comparing W22 command/env).
gpuq ledger flagged the window `wasted-window` (loads 0/3) because nothing calls `gpuq load` — ledger heuristic issue.

## 4d-bis. Hybrid 29/129 explained — known v0.1.2 engine defect, shard-split dependent (verified)

DeepSeek V4.1 Flash subagent report (`~/.hermes/profiles/vegajet/cache/scratch/sub/hybrid.md`), key claims checked here:
- On N ≥ 3 the engine runs a ~3 ms live KFD bandwidth probe (`ornith_gpu.cpp:1150`) unless
  `VEGAJET_TRUST_HW_PROFILE=1` (`:1143-1144`), and splits shards bandwidth-proportionally. Today's probe
  815.5/710.9/811.3 GB/s → `MoE_ff=352/320/352`, `GQA_Q=11/10/11` (`perf.log:37`).
- The private KB records this exact layout as parity-breaking: `docs/kb/EXPERIMENT_HISTORY.md` (commit `da9c30e`),
  row "hw_profile recalibration (CAL1 + W15)": "New shards MoE_ff 352/320/352 … **spec verify breaks: Hybrid 188 tok/s,
  code 29/129**". Today: Hybrid 190.83, 29/129, first_diff 7 — the same failure, reproduced on public `sprint/v0.2-base`.
- W22's 129/129 / 417.6 tok/s ran with a profile giving `MoE_ff=384/320/320`. Card 48 moved to 1140 MHz on 2026-11-26,
  so a fresh probe now picks 352/320/352. **Hybrid losslessness at TP=3 depends on the shard split** — an engine
  defect in the frozen oracle, not a regression of this branch. Fixing it needs the owner (frozen `ornith_gpu.cpp`).
- Workaround to confirm on the rig: `VEGAJET_TRUST_HW_PROFILE=1` with the pre-session profile
  (`backups/hw_profile.pre-hermes-vj-1201.json`, 871/745/747 → expected 384/320/320) → expect 129/129.
- J2's TP=3 row in campaign A is expected to fail its 129/129 parity gate for this reason.

## 4f. Campaign A (13:24Z) stopped early: TP=2 on cards 0,1 (0c+45) decodes garbage

- With the `--tp` fix the engine really ran TP=2 (VRAM 31.3 GB on 0c and 45, 20 MiB on 48;
  `[ornith::shard] BW-proportional TP=2 (842.1 / 746.5 GB/s) … MoE_ff=512/512`).
- Output was garbage: parity prompt → "Parisedrolisciesolislisedredrolis…款…", **Tier-1 code parity 1/32 FAIL**,
  raw tg128 142.34 tok/s, Hybrid 1/129, MTP 4/129. RAS 0/0/0, no amdgpu fault lines. TP=3 over the same three cards
  on the same build was correct (32/32), so this is a TP=2-pair-specific logic/addressing fault, not HBM errors.
- Campaign A was stopped at 13:27Z by SIGINT (engine drained, no fault). Isolation (campaign B): TP=2 on 0c+48 and on
  45+48, plus TP=3 with `VEGAJET_TRUST_HW_PROFILE=1`.

**Supervision gap (my error, recorded per rule F14-style):** `scripts/vj_rig_step.sh` started each step with `setsid`
(own process group, outside gpuq's), and `tools/golden_capture.py` swallowed the SIGINT, so after gpuq released the
window its next step (`vegajet bench --dump-logits`, TP=2) ran **~45 s on cards 0c+45 outside any gpuq window**
before I stopped it (SIGINT to the engine group, SIGTERM to the driver). No other session was queued; kfd=0, VRAM
10/10/20 MiB, RAS 0, no kernel faults afterwards. Fixes, both tested without a GPU against a child that ignores
SIGINT in its own session:
- `vj_rig_step.sh`: INT/TERM trap stops the step's whole process tree (INT → TERM after 30 s → KILL), exit 130,
  `STOP` line in SUMMARY.txt. Test `SELFTEST` group: both processes gone, runner exit 130 in 44.7 s.
- `vj_ras_watch.py`: stop path signals every process in the group **and all descendants** (INT 60 s → TERM 10 s →
  KILL). Test with `--selftest`: rc 3, tree gone in 62.9 s.

## 4g. Campaigns B + C (13:31Z–13:58Z): the defects are SPLIT-dependent, not card-dependent (verified)

All TP=2 runs: cards picked with `--gpu`; RAS 0/0/0 throughout, no amdgpu faults.

| Run | Cards | Split (from `[ornith::shard]`) | Tier-1 parity | raw tg128 | Hybrid tg128 |
|---|---|---|---|---|---|
| B1 | 0c+48 | GQA_Q 16/16 KV 1/1 | 32/32 | 146.59 | **343.20, 129/129** |
| B2 | 45+48 | GQA_Q **15/17 KV 1/2** | **1/32 FAIL** | 141.92 | 168.46, 1/129 |
| C2 | 0c+45 (forced even profile) | GQA_Q 16/16 KV 1/1 | 32/32 | 141.98 | **341.89, 129/129** |
| B3 | TP=3 | MoE 352/320/352, GDN_K **6/5/5** V 24/20/20 | 32/32 | 177.11 | 188.19, **29/129** |
| C3 | TP=3 (pre-session profile, TRUST) | MoE 352/320/352, GDN_K **5/5/6** V 20/20/24 | 32/32 | 174.39 | **421.99, 129/129** |

- **Card 45 is not faulty.** The same pair 0c+45 is exact with an even split. TP=2 garbage = uneven GQA/KV split.
- **TP=3 Hybrid break is NOT MoE_ff alignment** (352 passes in C3) — it follows the GDN head split order (6/5/5 fails,
  5/5/6 passes). SUPERSEDES the "shard-split dependent via MoE_ff" wording in §4d-bis and the 64-multiple theory.
- **Best measured today: TP=3 Hybrid 421.99 tok/s, 129/129 lossless** (C3), above the private W22 417.6.
- Oddity under investigation: C3 logged rank bandwidths 810.0/800.0/871.4, which do not match its profile
  (871/745/747 by unique_id); 800 came from the C2 profile. Profile→rank matching or a cache path may be wrong.
- C1 (intended: force an uneven split on 0c+48) was invalid — without `VEGAJET_TRUST_HW_PROFILE=1` the engine
  re-probed and split evenly. Rerun as D1 in campaign D.
- Root-cause subagents: `sub/tp2split.md` (GQA split, Astra), `sub/gdnsplit.md` (GDN split, native DeepSeek).

## 4h. Campaign D (14:03Z–14:26Z, gpuq 1387 s, 16/16 chain steps, RAS 0/0/0, CE delta {})

| Step | Result | Cause / note |
|---|---|---|
| D1 TP=2 0c+48 | 32/32, Hybrid 347.64, 129/129 | intended uneven split NOT forced (engine re-probed even with TRUST) |
| VJ-400, VJ-400-cpu | PASS | |
| VJ-107-aql | PASS | real AQL soak |
| J5, J5a | PASS | universal VM + schema-2 IR → KFD executor on GPU |
| J3 | PASS | layer dumps |
| J1 (TP=2 0c+48) | **FAIL** | `amdgpu 48: [gfxhub0] no-retry page fault … UTCL2` → `completion failed GPU 0` → FATAL at `ornith_gpu.cpp:4817`. Same pair/split exact 4× earlier today → intermittent. Repro = campaign E |
| J4 | FAIL | J3 writes activations only; J4 needs `layers/weights/l0_gu_iq2s.bin` |
| VJ-201 | FAIL | `Planner metadata: hybrid/MLA KV needs the IR budget adapter` (code not done) |
| VJ-217 | FAIL | `hsaco/SHA256SUMS` not generated |
| VJ-213 | FAIL (verdict unqualified) | soak 600 s PASS 884.9 GB/s 0 mismatches, ECC delta 0; parity "exited without a result" in 0.03 s — model cannot run on one card |
| VJ-221 | FAIL rc 7 | script bug: serve log path became `<model>/VJ-221-serve.log` (positional args shifted) |
| VJ-220, J2-TP2 | FAIL | `gpu0 needs 29.82 GiB > 29.79 GiB VRAM` at TP=2 ctx 8192 while the planner says "fits" (planner falls back to card defaults). J2 also overrode the 0,2 pin (`ci_regression --gpu 0-1`) |

**Campaign E (14:37Z, 750.9 s, clean, RAS {}):** J1 at TP=2 on cards 0,2 **PASS ×2**, no page faults in the kernel log.
Golden set complete (10 artifacts): 32/32 Tier-1, raw tg128 148.02, Hybrid 352.16 tok/s 129/129, split 16/16. The D page
fault on card 48 is therefore intermittent (1 of 7 TP=2 0c+48 loads today); kept as an open item, not a blocker.
This is the first valid J1 golden capture at true TP=2 (VJ-105).

GDN-split subagent (`sub/gdnsplit.md`): its root cause — `vj_spec_gdn.hip:147` recording only part 0 of the v
columns — is **refuted by reading the code**: line 147 is `if (rk)`, every (head, part) block writes its own 32 v
columns. Kept from the report: `shard::plan_gdn` splits only 16 K groups, so ~0.17 % probe noise flips 6/5/5 ⇄ 5/5/6;
controls `VEGAJET_GDN_VSHARD=<v heads per rank>` and `VEGAJET_GDN_VERIFY=ring`. Campaign F forces the layout:
F1 24,20,20 lumotree, F2 24,20,20 ring, F3 20,20,24 lumotree.

Fixes in progress (native DeepSeek workers, separate worktrees): sharder Patch A, VJ-212 audit, rig-script fixes 1–6.
Subagent reports: `sub/commits.md` (commit→rig coverage; Vulkan, `--spec`, VJ-402, advisor POST uncovered),
`sub/integrate.md` (six features share one missing load/transport seam in serve/bench), `sub/vj212.md`, `sub/tp2split.md`.

## 4i. Campaign F (GDN layout A/B, 569 s, RAS {}) → sharder fix; merges; pushes

| Run | GDN K split (forced) | verifier | Tier-1 | Hybrid tg128 | lossless |
|---|---|---|---|---|---|
| F1 | 6/5/5 | lumotree | 32/32 | 189.39 | 15/129 |
| F2 | 6/5/5 | ring | 32/32 | 189.63 | 15/129 |
| F3 | 5/5/6 | lumotree | 32/32 | **423.80** | **129/129** |

Layout is causal; the verifier is not. Fix `0e32a0c` (non-frozen `core/sharder.cpp`): Ornith GDN shards sorted so the
extra K group is on the last rank. Kernel-side cause still open (CHANGELOG known issue).
Pushed `738061b..69bf416` after gate (252/252, 2 skips, lint 0, privacy 0, gfx906 42/42, `CI cpu-only: PASS`).
Merged the other session's lane `infra/structural-speedups` (`b4f89c3`, `d21ef19`) with top-level CMakeLists edits moved
into `cmake/lanes/feature_registry.cmake` and contract headers split into their own commits. `campaign_preflight.py`
false-positives on shell lines with `cd …&&`, `||` and redirections — to fix. Campaign G queued: TP=2 on all three
pairs + TP=3 at DEFAULT splits on the new binary, then reruns of J2/J3/J4/VJ-212/213/217/220/221.

## 4j. Campaign G (bb52ae8 binary, 1539 s, RAS {}): both sharder fixes verified on GPU at DEFAULT splits

| Run | Split | Tier-1 | raw tg128 | Hybrid tg128 | lossless |
|---|---|---|---|---|---|
| TP=2 cards 0,1 | GQA 16/16, GDN 8/8 | 32/32 | 142.26 | 341.66 | 129/129 |
| TP=2 cards 1,2 | GQA 16/16, GDN 8/8 | 32/32 | 141.21 | 339.53 | 129/129 |
| TP=2 cards 0,2 | GQA 16/16, GDN 8/8 | 32/32 | 146.24 | 350.55 | 129/129 |
| **TP=3** | GQA 11/11/10, GDN **5/5/6** | 32/32 | 177.37 | **423.75** | **129/129** |

Every pair works at TP=2 (0,1 and 1,2 decoded garbage this morning); TP=3 speculative decoding is lossless by default.
MANUAL_RUN block reruns mostly failed, for harness reasons:
- **my error:** the dev tree's MANUAL_RUN.sh was replaced by the tiered version (speedups merge) mid-campaign; the
  runner cut blocks across `if tier_includes … fi` wrappers → `eval: syntax error` (J3, VJ-220, VJ-213), J4 then had no
  dumps (rc 77), VJ-212 called an undefined `warn`. Fix: `vj_rig_step.sh` now runs from a pinned rig checkout
  (`VJ_RIG_TREE`, default `~/src/vegajet-rig`), strips the tier wrappers (all 23 blocks parse), defines `warn`.
- product bugs fixed (`commit after f827464`): bench never reported spill (J2 gate "spill not reported");
  VJ-217 extracted the packaged SHA256SUMS without cpack's directory prefix; VJ-221 /health wait 300 s < full load.
- Same mistake class twice more: I edited the dev tree while gates 6/7 were building from it and had to stop them.
  Rule now: no edits to a tree while a gate or campaign uses it.

## 4k. Owner decisions + gpuq card-subset installed (2026-12-01 ~15:40Z)

- Owner approved DEC-001..008 defaults (VegaJet `docs/NEEDS_DECISION.md`). DEC-001: oracle-staging `27373ad` merges
  after campaign H with `tools/oracle_freeze.sha256` = `d65a6aab…ceba5c` (verified: that is the sha256 of
  `ornith_gpu.cpp` at `27373ad`); prepared as `4d3ce60` on `wip/oracle-1201`.
- gpuq card-subset (`d22fcc3`) installed after review: built on today's gpuq (campaign/file/RAS/StateLock fix kept,
  no nested lock in `_finish`); its suite 7/7 (needs repo layout `tests/` + `tools/`), self-test PASS; my 13-test
  regression suite 10/13 with 3 test-side failures (stub arity, removed constant, intended state schema v2).
  State migrated to v2 with all 213 ledger entries. Lease mirror is a superset of the old record (OMP hook OK).
  **Gap fixed in the live tool:** subset windows did not export `VJ_GPU_DEVICES`, and VegaJet ignores
  `ROCR_VISIBLE_DEVICES` (and `rig_queue.sh`'s `VEGAJET_CARD_MASK`) — a 1-card lease would have let VegaJet open all
  cards. Now exported for subset leases only. Verified: `--cards 2` → `VJ=2 ROCR=2`; whole rig → `VJ=unset`.
- Pushed `69bf416..6e8e350` (gate 8: 255/255, lint, privacy, freeze, gfx906 42/42, CI cpu-only PASS incl. san).
- Pinned rig checkout `~/src/vegajet-rig` @ `6e8e350` building; campaign H1 = reruns of the 8 failed blocks.

## 4n. E4 (forced rejection A/B, e0eff13) - the rejection-commit theory is wrong

| GDN K | mode | Hybrid | MTP-K4 |
|---|---|---|---|
| 5/5/6 | --spec-force-reject (acc 47 %) | **129/129** | 21/129 |
| 6/5/5 | --spec-force-reject | 15/129 @12 | 17/129 |
| 6/5/5 | plain | 15/129 @12 | 17/129 |
| 6/5/5 | VEGAJET_ENABLE_SUPER=0 | 18/129 @12 | 19/129 |

By the analysis' own criterion (gdn_kernel.md section 5, E4) the state itself is corrupted in 6/5/5, independent of
rejection and of the super kernel -> fix lives in kernels/host M>1 GDN path, not in the frozen commit_spec_gdn (Q1a
dropped). MTP-K4 at TP=3 is a second defect (never lossless at TP=3, 129/129 at TP=2). The live BW probe read
619/713/623 GB/s on one load (host busy with a CI gate) -> split 320/384/320: pin --hw-profile in gate runs.
E5 (same binary): 5/6/5 + MoE 352/288/384 -> Hybrid 48/129 @12, MTP 27/129; 4/6/6 + 352/320/352 -> 129/129, MTP 3/129;
6/6/4 + 384/288/352 -> 129/129, MTP 15/129. No positional rule (6/6/4 passes with rank 0 = 6). Working hypothesis:
numerical near-tie - spec verify (M>1 kernels) is not batch-invariant vs the M=1 raw greedy it is compared with;
every layout changes per-rank partial sums / reduction order, flipping a near-tie at code token 12; prose MTP has
more near-ties. Implication: bit-exact 129/129 at TP=3 needs batch-invariant M>1 kernels, or a gate defined on
logit-margin tolerance (owner decision). Logit-margin dump at first_diff is the decisive test (pending).

## 4q. VJ-205 / VJ-208 / VJ-213 on the rig (campaigns I, J, K)

- VJ-213 PASS: qualify on card 0 -> qualified (parity, 600 s soak, ECC delta).
- VJ-205: the IR adapter has no qwen35moe (Ornith = VJ-204 path) -> real conventional models downloaded (sha256
  checked vs HF): Qwen2.5-0.5B-Instruct Q8_0 and Qwen3-30B-A3B Q4_K_M (+ 1-layer slice via gguf_slice.py) in
  /data/vegajet/models/. Adapter F32 decode limits raised per run (2715c92). Host half PASS (8.1 / 15.4 GB RSS).
  GPU: `IR GPU: unsupported RoPE: VM requires full split-half, base 10000` - the universal VM hard-codes
  powf(10000) (universal_draft/ops/vj_universal_vm.hip:202), so no current Qwen/Llama-3 runs on it. Kernel lane
  dispatched (card 0, gpuq).
- VJ-208: target probe skipped every run (cmake 'help' lists phony aliases; then grep -q + pipefail = SIGPIPE 141),
  fixed e7cb26d/4f5d5dd. Host half PASS (Q8_0 AVX2 1.94 GB/s compressed). GPU return path FAIL: the bench used the
  HIP runtime (hipSetDevice failed) - rewrite onto the KFD runtime dispatched (card 2, gpuq).
  Rewrite NOT green after ~15 card-2 windows: the KFD-only bench segfaults in CpuRingBackend::compute; it also changed
  the engine-wide alloc_userptr_pinned in core/kfd_runtime.cpp. Parked as WIP commit 6ad5e0d on
  wip/vj208kfd-1201 (do not merge without a full GPU regression). Only the harness part shipped (41dd866: keeps the
  bench's stdout/stderr, mode as argument, exit 77 = SKIP; 10 unit tests).
- VJ-201: the writer's "identity" self-check compared it with quant::repack_to_vj_q4_a8, but the frozen oracle's
  upload_fused_q4a8_tcc (ornith_gpu.cpp:475) quantizes inline and uses select_tcc_layout (writer:
  select_tcc_odd256_layout); its Python test oracle had fake Q4_K/IQ2_S decoders. Restarted with a C++ transcription
  identity test.

## 4u. Deployed: sprint/v0.2-base 1a7841c, rig checkout on the same commit (late 2026-12-01)

- **J2 (DEC-010 gate) PASS** on a7032d4: TP=2 32/32, MTP 129/129, Hybrid 129/129, spill 0, UE/DE 0; TP=3 pinned
  (`MoE_ff=352/320/352 | GDN_K=5/5/6` via HOME profile /data/vegajet/hw_profile-tp3-dec010.json + TRUST) 32/32,
  Hybrid 129/129, MTP 4/129 informational.
- **VJ-221 PASS** on 1a7841c (full model, whole rig): health, rig 3 cards, chat, stream, OpenAI + Anthropic SDKs.
- **J4 PASS 20/20** (TP=2 dump, cards 0+2). **VJ-201 pack A/B lossless** (identical result lines), but serves only
  the LM head (833.6 MiB): no load-time gain yet.
- The frozen runner ignores `bench --hw-profile`; pin with HOME profile (one GPU per line) + VEGAJET_TRUST_HW_PROFILE=1.
- Still open: VJ-208 SDMA return (runtime has no SDMA queue), VJ-201 coverage, test_vk_dense on RADV, CWSR fault.
- RAS end of day: UE/DE 0 on all cards; card 45 CE 56 (steady).

## 4t. Owner decisions applied; VJ-221 / J4 / VJ-208 root causes (late 2026-12-01)

Owner decided DEC-010 (Option A), DEC-011 (VJ-205 gates on cosine; max_abs reported), DEC-012 (VJ-201 oracle hook
approved). Wave 5 merged and pushed (d332d3f).
- SUPERSEDED 2026-12-01: "VJ-221 dies silently loading the full model at TP=3 (RAM pressure?)". Real cause: the step
  served the 2-layer micro GGUF; the frozen KFD runner is 48-layer only (`il < 48u`) ->
  `Missing F32 tensor blk.2.attn_norm.weight`. Fix: VJ-221 serves VEGAJET_MODEL_PATH on a whole-rig lease.
  The micro GGUF itself is malformed (block_count 2, nextn_predict_layers 1, no nextn tensors).
- J4 `max_err 1.029e+12`: (1) J3 dumped at TP=3 (whole-rig bench) but vegajet_layer_test is hard-wired to the TP=2
  rank-0 shard -> J3 now `--tp 2` on cards 0,2, test refuses other manifests; (2) the tiled MoE Down kernel gained
  `lff, is_sub32` args the test never passed (cos 0.990 at M>=16). GPU (cards 0+2): **J4 PASS 20/20**, GDN/GQA/MoE
  bit-exact at M=1..512.
- VJ-208-kfd-sdma: bench linked libamdhip64 (`hipSetDevice failed`). KFD-only bench + in-place userptr registration
  (the parked branch's mremap moved the caller's pages -> segfault) + 5 bench bugs (copy args swapped, D2H target
  outside the arena, ...). Card 1, 10000 req: leases 10000/10000, p99 451 us, max_abs 1.19e-7, RAS 0. Still FAIL,
  honestly: no SDMA queue in the runtime (compute-copy return) and 0.004 GB/s with 1 KiB vectors.
- Pack writer real-model bugs (attn_output D rows x q-width; n_ff_exp from metadata) fixed; real pack:
  `tp=2 weights=324 groups=1122 packed=4384555008`, 152 s, verified. First GPU A/B refused correctly:
  `row split mismatch ... pack 0/124256 vs runner 0/133664` (runner read the stale ~/.config hw_profile: card 2 at
  747 GB/s, doctor says 839.7). Pinned profile for packs and the DEC-010 TP=3 gate:
  /data/vegajet/hw_profile-pinned-1201.json (841.2/746.3/839.7).

## 4s. VJ-201 .vjpack writer merged (e45da3a, CPU only)

Writer + verifier + streaming uploader. tests/test_vjpack_oracle_identity re-runs ornith_gpu.cpp's upload code
(transcribed, freeze hash checked) on real GGML Q4_K/Q8_0/IQ2_S blocks: 40 groups byte-identical (45.5 MB).
Real writer bugs fixed against the oracle: select_tcc_layout (+256 swizzle) not select_tcc_odd256_layout, unpadded
dm, vocab split, attn_output/ffn_down_shexp column windows, inline quantizers, ssm_alpha/beta rows. The pack is not
consumed by the engine yet: the minimal frozen-oracle hook is in docs/plan/VJ201_PACK_UPLOAD.md (owner decision).
Gate: 263/263, san 261/261, CI cpu-only PASS, gfx906 44 hsaco.

## 4r. VJ-205 first real GPU parity (universal VM, card 0) - pushed 0af4f08

Universal VM RoPE was hard-coded to base 10000; binder now builds an inv-freq table (ptr3, descriptor ABI unchanged).
Driver loaded hsaco by bare name (cwd) - fixed. Results vs CPU IR, 8 positions, full vocab:
dense Qwen2.5-0.5B (24 layers): cosine 0.999998-0.999999, max_abs 2.0e-3..2.2e-2;
MoE 1-layer Qwen3-30B-A3B (128 experts, top-8): cosine 1.0, max_abs 1.0e-3..3.1e-3.
Masterplan acceptance "logit cosine >= 0.9999" MET for dense + MoE; the job's own stricter max_abs <= 1e-5 FAILS
(FP16 KV; the repo's J5a gate for the same VM is 1e-3 and passes at 4.67e-5). Gate left unchanged pending owner.
J5/J5a regression after the kernel change: PASS.

## 4p. X4 + DEC-010

X4 at GDN 6/5/5 (split from the live probe, so not clean A/B): VERIFY_GEMM_X=0 (MoE 352/320/352) Hybrid 15/129 @12,
MTP 17/129; TP3_EP=0 (384/288/352) Hybrid 129/129, MTP 62/129; both off (352/288/384) Hybrid 18/129 @12, MTP 5/129.
Raw M=1 ~178 tok/s exact in all. No single kernel is the cause: any perturbation flips the token-12 near-tie.
Recorded as DEC-010 in VegaJet docs/NEEDS_DECISION.md (0d38cf0, pushed): recommended default = close A8 at TP=2,
gate TP=3 on raw 32/32 + Hybrid 129/129 at a pinned split, MTP-K4 at TP=3 a known limitation, kernel lane for
batch-invariant M>1 GDN/GEMM. VJ-213 qualified (campaign I). VJ-205 blocked: IR adapter has no qwen35moe; Qwen2.5-0.5B
+ Qwen3-30B-A3B downloading to /data/vegajet/models. sprint/v0.2-base at 0d38cf0.

## 4o. Second root-cause pass (gdn_kernel2.md), verified by hand

- CONFIRMED: the spec "lossless" reference is the same-run raw M=1 greedy (`ornith_gpu.cpp:7413`), and the spec arm
  runs the M>1 kernel chain from the first generated token, so the TP=3 gate measures M>1-vs-M=1 batch invariance.
  Reduction orders differ (GDN Q/K L2 two-wave vs one-wave; GDN recur 16 vs 8-row chains; verify GEMM vs GEMV;
  split-KV vs fused flash) - this is the near-tie mechanism E5 pointed to.
- REFUTED (checked in source): "step_mtp passes unpacked nkv_g -> wrong KV head at TP=3". The unpacked call is in
  the spec_flash branch guarded by `nkv_g == 1u && nq_g == 16u` (TP=2 only); TP=3 takes the else branch with
  `gqa_nkv_packed(g)` (`:5762`, `:5995`). Proposed "fix" D1/D2 not applied.
- The proposed env knobs VEGAJET_RAW_VERIFY_PATH / VEGAJET_LOGIT_TRACE do not exist (would be frozen-oracle code).
  X4 queued with existing knobs (VEGAJET_VERIFY_GEMM_X=0, VEGAJET_TP3_EP=0) at 6/5/5.

## 4m. Campaign H (integration build e0eff13) - merged, TP=3 spec verify NOT lossless

TP=2 0,2: 32/32, MTP 129/129, Hybrid 129/129, 351.99 tok/s, 0 B spill. TP=2 0,1: same parity, 336.65 tok/s.
TP=3 with probe split MoE_ff 352/288/384: Hybrid 122/129, MTP 11/129. TP=3 at G's split 352/320/352 (J2 gpu-matrix):
Hybrid 129/129, MTP 4/129 (first_diff 2), raw 178.90 = campaign G exactly -> no regression from readfirstlane/oracle
batch; pushed a64836c..e0eff13. J2 FAILs correctly (gate requires complete parity). Root cause (read-only analysis,
`~/.hermes/profiles/vegajet/cache/scratch/sub/gdn_kernel.md`): the M>1 verify pass uses different GDN norm/quant/recur
kernels than M=1 and its interior states are committed on any rejection; fix Q1a (frozen oracle, owner) or Q1b
(kernel bit-identity). E4 force-reject A/B queued to confirm. Also: VJ-213 failed only because qualify.json existed
(harness), J4 rc1 and VJ-221 serve death still open. Wave 4 + misc + VJ-205 branches gated on CPU, not yet pushed.

## 4l. Campaign H1 (6e8e350, pinned checkout, 679.6 s) + the 0xffffffbf0000 instruction-fetch fault

H1: VJ-217 PASS, VJ-212 WARN (advisory as designed), J3 PASS, **VJ-220 PASS at the documented ctx 8192 (TP=2)**,
VJ-221 FAIL (serve exited during the 48-layer load, no fault/OOM line), J4 FAIL rc 1, VJ-213 stopped, J2 refused
(`/dev/kfd in use`). RAS UE/DE 0; index-1 card CE +17 (its usual pattern). `caps-changed` = only 2 of 3 caps readable
at release while card 0 was faulting (`read_sample … Device or resource busy` in the guard log), not a cap change.

**GPU page fault, second occurrence today, same signature as J1 (campaign D):** `[gfxhub0] no-retry page fault …
in page starting at address 0x0000ffffffbf0000 … Faulty UTCL2 client ID: SQC (inst) … PERMISSION_FAULTS: 0xb`.
J1: card 48, `vegajet bench`, 14:53. Now: card 0, `vegajet soak` (inside `qualify`), 16:53:28. Order verified from
`MR-VJ-213-ras.log`: the fault came FIRST, then `vj_ras_watch.py` stopped the group (16:53:30). `qualify` exited
130 but its soak child kept `/dev/kfd` (orphan) → J2 refused. Bugs: (1) qualify must stop its children on signal.
(2) the fault itself.
- The address is the kernel's reserved CWSR trap area (TBA/TMA at the top of the GPU VA); an instruction fetch there
  is a wave entering the trap handler (context save). Upstream amd-gfx (2026-09, "second-level trap handler
  infrastructure") fixes stale-TBA page faults; the common workaround is `amdgpu.cwsr_enable=0` (ROCm #5590).
- Context saves happen on queue eviction. The kernel log shows `amdgpu_amdkfd_restore_userptr_worker hogged CPU …
  67 times` during these runs = userptr invalidations. VegaJet allocates queue ring, rw_ptr and kernarg buffers and
  its staging arena as USERPTR (`core/kfd_runtime.cpp:502,659,728,750,788,796`). numa_balancing = 0 (single node);
  `compact_unevictable_allowed = 1` → memory compaction under host RAM pressure (parallel builds, 62 GB host)
  migrates those pages → invalidation → queue eviction → CWSR → fault. HYPOTHESIS, not yet reproduced.
- Negative control: two concurrent soaks on one card (card 2 subset lease, 120 s, bandwidth halved 481/446 GB/s,
  0 mismatches) did NOT fault → plain time-slicing is not enough.
- Mitigations: (a) VegaJet: GTT (kernel-pinned) instead of USERPTR for queue ring/rw_ptr/kernarg — non-frozen, next;
  (b) owner: `vm.compact_unevictable_allowed=0` + mlock; (c) owner: `amdgpu.cwsr_enable=0` (reboot, system-wide).
  Repro plan: soak + controlled host memory pressure (no sudo) and watch for restore_userptr + the fault.

## 4e. gpuq upgraded (installed 2026-12-01 14:18 CET, user request "[quote removed]")

Backup of the previous binary: `~/.local/bin/gpuq.bak-hermes-vj-1201-20261201-141817` (rollback = copy it back).
Drafted by a DeepSeek V4.1 Flash subagent on a copy, reviewed and extended here; tests
`~/.hermes/profiles/vegajet/cache/scratch/gpuq-new/test_gpuq.py`: **13 passed, 0 failed** (re-run independently).

- **F13 root cause found and fixed — StateLock self-deadlock.** `_finish` took `StateLock` again inside its own
  `StateLock` on the residue branch (a KFD process or VRAM still present at release, i.e. right after a GPU job).
  `flock()` belongs to the open file description, so the second `open()+flock()` in the same process waited on
  itself for 10 s and raised `TimeoutError` — the window was released but its ledger entry lost. Regression test
  `test_finish_residue_no_self_deadlock` fails on the old code with the exact live message and passes on the new.
- Campaign windows: `gpuq run --campaign --reason "..." --max-sec ≤21600 --loads ≤16` (same preflight, recorded).
- Built-in RAS watch on every `gpuq run` window: UE/DE/new bad page → SIGINT the group, SIGTERM after 60 s, SIGKILL
  after 10 s more; exit **125**, ledger flag `ras-stop`; CE deltas recorded as `ceDelta`.
- Chains: `gpuq run --file steps.txt` (one command per line, stop at first failure, per-step rc/duration in ledger).
- `gpuq check`: the 100 W-era "> 180 s at 150 W" rule now applies only above the 150 W policy cap.
- Ledger: `over-requested` / `wasted-window` judged by declared vs counted loads and chain steps, not clock alone.
- Optional `~/.omp/run/gpuq/policy.json` + `GPUQ_*` env overrides (defaults unchanged: 1800 s / 4 loads / 150 W).
- Live check after install: `gpuq status` reads 3 cards, `gpuq check --loads 3 --max-sec 1800` legal at 150 W,
  `gpuq check --campaign --loads 12 --max-sec 14400` legal.

## 5. Open

1. Owner: run MANUAL_RUN now / J1+J2 first / owner launches; include <pci-45> in TP=3 or not.
2. Owner: push the fixture fix to `sprint/v0.2-base` after the CPU gate.
3. Owner: zero-RPM idle policy (§4).

## §4v Released: v0.1.3 (2026-12-02 01:2x)
- Tag `v0.1.3` -> 8d0fa86 on `sprint/v0.2-base`; GitHub release with `gate-evidence-v0.1.3-A.tar.gz` (13/13 rows, verify PASS). Source of the bundle: /data/vegajet/gate-evidence-A-src.
- J2 2026-12-02 pinned (campaign W): TP=2 9/9 within 1 %; TP=3 raw 177.54, Hybrid 413.65 (-1.09 % vs 418.2) -> A6 downgraded by owner decision; tg512 420.64.
- SDMA queue works on card 1: return_engine sdma, sdma_qualified true, 7.1 GB/s duplex, err 1.2e-7 (VJ-208-sdma2.json).
- Vulkan RoPE fixed: test_vk_dense passes on MI50 RADV.
- Open: VJ-201 pack serves only LM head on the real model (subagent deleg_78eedcf8 tracing); ~1 % TP=3 Hybrid tg128 drop vs v0.1.2 not root-caused.
- vj_rig_step.sh has no default VJ_TP3_HW_PROFILE: pass /data/vegajet/hw_profile-tp3-dec010.json explicitly.
