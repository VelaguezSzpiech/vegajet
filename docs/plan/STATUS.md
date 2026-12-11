# VegaJet project status

Latest evidence indexed here: **2026-12-11**, on the `feat/universal-engine` lineage. This is the human status index, not a workflow or safety policy. Start with [AGENTS.md](../../AGENTS.md) for guidance and [RIG_POLICY.md](../RIG_POLICY.md) for hardware policy. The [tracked pipeline snapshot](../../.hermes/pipeline_state.json) and [its checklist](../../.hermes/TODO.md) are from an earlier pipeline; neither establishes current spec completion. For the optimization queue see [numbered specs](../specs/), the [loop](../kb/LOOP.md), and the local ledger described in the [KB](../kb/README.md).

## Active frontier campaign: raw decode first

- **Scope:** `M=1` raw decode on 100B–300B+ quantized frontier MoE models. Qwen4-35B-A3B and Flint remain regression references, not primary optimization targets. The calibrated 3× MI50 rig has 96 GiB VRAM, PCIe P2P without XGMI, 1140 MHz HBM2 on all cards and about 2.52 TB/s aggregate warm HBM read. See the [dated calibration](../RIG_POLICY.md#calibration-2026-12-11-1930-all-cards-at-1140-mhz-200-w-caps-warm) and do not compare it as if measured under the older caps and clocks.
- **HY4-Flash anchor:** Spec 08 (`49aafb2`), 71.90 ms/tok raw M=1 with strict 16/16 parity. See the [merged factory and starting queue](../STATE.md).
- **Earlier attestation:** [Spec 00](../qualification/SPEC00_HY4_RAW_M1.md) passed 16/16 strict Hy4 golden parity, repeated token-identically, and passed 16/16 Qwen4 base-vs-candidate. The same record logs the earlier raw-decode timings and blocked cross-checks. Use the [experiment ledger](../qualification/EXPERIMENT_LOG.md) and [TP=3 scorecard](../qualification/SCORECARD_TP3.md) for dated results, not release support claims.
- **North-Star Targets (single-session, single-stream, full `3× MI50` utilization):**
  - **Raw `M=1` Decode (EXCLUSIVE CURRENT FOCUS):** **`200–300 tok/s`**
  - **MTP / Speculative Decode (deferred):** **`600 tok/s`**
  - **Prefill (deferred):** **`2,000 tok/s`**
- **Primary Test & Optimization Model:** **`Hy4-flash-AD-IQ2`** (2-shard GGUF, `80 GB`, 100% VRAM-resident, `hy_v4_flash`, `42` layers, `d=3072`, `512` experts `top-16`, `MLA 256-d`, `iHC`, `Engram`, `IQ2_S/IQ2_XXS`).
- **Secondary Cross-Architecture Verification Model:** **`ERNIE-5.5-Flash-Preview-IQ2_XXS`** is a planned verification target, not a passing cross-check; see the tensor-map blocker in the Spec 00 attestation.
- **Prior campaign evidence:** See the [archived December 9 handoff](../archive/HANDOFF_2026-12-09.md) for the HBM2 microbenchmark across `W4A8`, `W4A4_dot8`, `Q3_dot8` and `Q2_dot8` variants under the older rig conditions.

## Blockers and exclusions

- **Frozen oracle (`DEC-001`):** J1 page fault, golden-capture hardcodes and proposed hooks are recorded in the [oracle staging review](../ORACLE_STAGING_REVIEW.md). The oracle remains frozen; [owner decisions](../NEEDS_DECISION.md) are tracked separately.
- **TP=2 golden recapture (`VJ-105`):** the December 1 PASS used TP=3 despite its label; the archived log records the visibility fix, not a verified TP=2 recapture.
- **Hybrid code-lossless drift:** the December 1 TP=3 run produced 29/129 code-lossless tokens, not the claimed 129/129; see the dated rig runs below. This is separate from the current `M=1` campaign.
- **Card replacement (`DEC-003`):** the historical quarantine concerned the previous card in the x8 slot; see [rig calibration](../RIG_POLICY.md) and the [owner decision queue](../NEEDS_DECISION.md).
- Sprint hardware/Windows exclusions and unwired tickets are managed by [`tools/state_ledger.py`](../../tools/state_ledger.py) (`--summary` / `--filter-runnable`). See the [archived state snapshot](../archive/STATE.md) for the old ticket list, Wave 2 speedups, and GPU queue findings. See [quickstart](../QUICKSTART.md) for current commands.

## Refuted hypotheses

- **HYP-001 (64-multiple theory):** padding or aligning to multiples of 64 did not explain the parity/fault incident. Do not spend rig or worker cycles re-testing it. Record newly refuted hypotheses here and in `tools/state_ledger.py`; see also the [dead-end seed](../kb/DEAD_ENDS_SEED.md).

## Verified Phase B Checkpoint (`1658cb2`, `2026-12-08`)

- **Build & Tree:** `feat/universal-engine` (`e04320b` + `2026-12-08` sub-10 ms `verify_straight` optimizations), built with TheRock 7.12 via `VEGAJET_ROCM_PATH`.
- **Historical hardware conditions:** `3× AMD Instinct MI50 32 GB` (`gfx906`, PCIe BAR0 P2P), under the earlier power and thermal limits. See the [rig policy](../RIG_POLICY.md) for current limits and the separate December 11 calibration.
- **Offline Gates:**
  - `vj_vm_verify_straight_w4.hsaco` / `vj_vm_verify_straight.hsaco` (5 kernels incl. `vj_vm_ple_verify_straight`): `max VGPR=63 / 56`, `0` SGPR spills, `0 B` spill, `max .text=24,140 / 23,796 B`, `lds_dword=0`
  - `EQ1/EQ3 GATE: PASS (13/13 kernels)`
  - `vj_vm_straight.hsaco` (lean): `max VGPR=63`, `0` SGPR spills, `0 B` spill, `.text=23,148 B`, `lds_dword=0`
  - `vj_vm_verify.hsaco` (`M=2..12`): `max VGPR=64`, `0` SGPR spills, `0 B` spill, `.text=22,656 B`, `lds_dword=0`
  - `vj_moe_eq2.hsaco`: `max VGPR=63`, `0` SGPR spills, `0 B` spill, `.text=7,404 B`, `lds_dword=0`
  - `vj_prefill_w4a8.hsaco` / `vj_prefill_seq.hsaco`: `max VGPR=63/54`, `0` SGPR spills, `0 B` spill, `.text=3,064/6,700 B`, `lds_dword=0`
  - CPU `-Werror` `ctest`: `332/336` passed (4 pre-existing unrelated failures: `test_cli_reference`, `test_interp_dense_qwen3`, `test_interp_qwen4exp_e2e`, `test_universal_e2e`); `tools/privacy_audit.sh`: `PASS (rc=0)`
- **Verified `TP=3` Benchmarks (`Qwen4-35B-A3B-UD-Q4_K_XL` & `Flint Q8_0`):**
  - `Qwen4-35B-A3B` Straight-Line Spec Verify (`M=2`, `VEGAJET_DENSE_W4=1`, `2026-12-08`): **`167.04 tok/s`** (`11.15 ms/step` wall, **`9.96 ms` GPU verify** — down `-0.97 ms` from `10.93 ms` at `e04320b`, `0.85 ms` barrier wait, `81/81` launches straight-line / `82` dispatches); uninstrumented `--sweep 4 -n 128` = **`10.90 ms/step`**, **`4/4` token-identical parity**.
  - `Qwen4-35B-A3B` Raw `M=1` Decode (`VEGAJET_MTP_K=0`, default): **`99.6–104.1 tok/s` warm** (`9.60–10.04 ms/tok` wall, `9.18–9.23 ms/tok` GPU), **`4/4` token-identical parity**, `81/81` straight-line launch coverage.
  - `Qwen4-35B-A3B` Batched Prefill (`VEGAJET_SWEEP_PP=512`, `VEGAJET_PREFILL_W4A8=1`): **`924.5 tok/s` (`553.8 ms`)**, `2/2` parity.
  - `Qwen4-35B-A3B` Opt-In Speculative Verify (`M=2..12` unblocked, `2/2` parity): `VEGAJET_MTP_K=1 + VEGAJET_EQ2_MOE_UNION=1` = `64.6 tok/s` warm (`15.47 ms/tok`, `0.55` mean accept); `VEGAJET_MTP_K=2 + VEGAJET_SPEC_CASCADE=1` = `52.0 tok/s` warm (`19.24 ms/tok`, `0.28` mean accept). Keep `VEGAJET_MTP_K=0` and `VEGAJET_EQ2_MOE_UNION=0` default-off until verify super-kernel fusion eliminates the `2.4×` verify step overhead.
  - `Flint Q8_0` Raw `M=1` Decode (cross-architecture): **`73.1 tok/s` (`13.69 ms/tok`)** (~100% Rank 1 HBM2 saturation via double-buffered `vj_vm_gemm.hip`).

---

## Historical `sprint/v0.2-base` Status (Base: `origin/main` @ `8bc6001`, v0.1.2)
Every "done" below means **code + CPU tests pass**; GPU behaviour is unverified until its `MANUAL_RUN.sh` step
has passed on the rig. **First rig contact 2026-12-01** (3x MI50 gfx906, TheRock 7.12, earlier caps, PCIe only, no
XGMI): see "Rig runs" below — only the ids listed there have any rig evidence.

## Rig runs

| Date | Step (MANUAL_RUN) | Result | Notes |
|---|---|---|---|
| 2026-12-01 | J0 build gfx906 (TheRock 7.12) | PASS | 42/42 code objects `hsaco gate PASS`, 0 B private; one GPU-only test needed a GCC 13 fix (`60f0c7d`) |
| 2026-12-01 | VJ-403-devices | PASS | standalone C consumer: 1 device, 240 SIMD, 32 GiB |
| 2026-12-01 | J1 golden capture | PASS (rerun) | first attempt ran `--tp 1` (does not fit 32 GiB) and every engine load was refused by the runtime spill preflight; both fixed. The PASS set was captured at **TP=3** although labelled TP=2 (`bench --tp` did not limit visible GPUs; fixed) — recapture at TP=2 pending |
| 2026-12-01 | J1 doctor | PASS | `doctor --json` 30 PASS / 0 WARN / 0 FAIL on real sysfs, 3 cards, RAS 0 |
| 2026-12-01 | J1 perf (TP=3, unlabelled) | raw tg128 **177.56 tok/s**, Tier-1 code parity **32/32 PASS** | Hybrid tg128 190.83 tok/s with code lossless **29/129** (v0.1.2 notes claim 129/129) — open; MTP K=4 5/129 matches the documented reduction-order drift |
| 2026-12-01 | `doctor --bench` calibration | PASS after fix | HBM stream (`s_memrealtime`) 841.2 / 746.3 / 839.7 GB/s; before the fix it fell back to sysfs estimates silently |

Legend: **Done (CPU)** = implemented, CPU tests pass · **Code-complete, awaiting manual rig run** = all CPU work
done, the GPU check is a step in `MANUAL_RUN.sh` · **Partial** = first steps implemented · **Plan** = technical
plan only · **Owner** = needs a human decision. No task is "blocked" on the rig: agents never connect to it.

Continue on your own PC: **`docs/plan/PLAYBOOK_OWNER_PC.md`** (pull, CPU gate, GPU run, gates, decisions,
lane rules in `docs/plan/LANE_RULES.md`).

## Manual rig run (owner, one sitting)

```bash
cd <vegajet checkout> && git fetch && git switch sprint/v0.2-base && git pull
sudo mkdir -p /var/lock/vegajet /data/vegajet && sudo chown "$USER" /var/lock/vegajet /data/vegajet   # once
export VEGAJET_MODEL_PATH=<Ornith model file> VEGAJET_ROCM_PATH=<TheRock 7.12 prefix>
tmux new -s rig "bash ops/rig_jobs/MANUAL_RUN.sh 2>&1 | tee /data/vegajet/manual_run.log"
```
Return `/data/vegajet/rig-results.tgz`. Every failed step becomes a fix task; then J6 (IR replay of the dumps) runs.
Running it about once a day keeps GPU regressions small.

## Phase A

| ID | Status | What is on the branch | Next step |
|---|---|---|---|
| VJ-100 | Done (CPU) | Contract revision 2 merged (PR #6, `3a79744`): schema-2 Graph IR, device Transport (dtype, submit/wait), fixed-slot `offload.hpp` | — |
| VJ-101 | Done | `docs/archive/REPO_MAP.md`: 30 top-level dirs, subsystems, entry points, targets, per-lane tests; 25 ranked refactor items with evidence | — |
| VJ-102 | Partial (owner actions) | `METRICS_MANIFEST.md`, `DCO.md`, CONTRIBUTING DCO section, `docs/HYGIENE_OWNER_CHECKLIST.md` with exact commands | Owner: branch cleanup, AGPL release, PolyForm decision, PR #1, Discussions, DCO CI |
| VJ-103 | Owner | `TECH_PHASE_D.md` | Licensing decision, hardware order |
| VJ-104 | Done | Owner approved contract PR #6 | — |
| VJ-105 | Rig step PASS (2026-12-01), recapture pending | `tools/golden_capture.py`, `tools/golden_compare.py`; J1 now runs `--tp 2 --cards 0,1` | Recapture J1 at a true TP=2 (the first PASS ran TP=3) |
| VJ-106 | Done (CPU) | `core/config.*`, `core/vj_error.hpp`, `core/log.*` | Wider adoption in CLI |
| VJ-107 | Done (rig 2026-12-01): 10k-dispatch AQL soak PASS, power under load PASS (J2 TELEM) | Zero-spill preflight; AQL header-last release publish, write-index-before-doorbell, bounded waits, negative-signal fix; T-25 power policy tests; mock deadlock regression (TSan clean); 10k-dispatch soak in MANUAL_RUN | Real AQL soak + power under load on the rig |
| VJ-108 | Done (CPU) | Localhost default, LAN opt-in, bearer API key, kernel 6.12–7.0 doctor rule | — |
| VJ-109 | Done (CPU); GPU compile PASS on rig (2026-12-01) | Presets, lint, `unit-cpu` CI; `gpu-gfx906` preset builds rc=0 with TheRock 7.12 | — |
| VJ-110 | Done (CPU) | Oracle `ornith_gpu.cpp` frozen by SHA-256 guard (`tools/oracle_freeze.sha256`); 21 staged refs classified in `docs/archive/plan/VJ110_STAGED_BRANCHES.md`; selected sidecars imported behind 5 default-off flags | Hardware oracle capture (rig) |
| VJ-111 | Done: `v0.1.3` tagged 2026-12-02 (Gate A; A6 TP=3 Hybrid tg128 −1.09 % downgraded by the owner) | GATES.md §1 rows A1–A13; J2 2026-12-02 scored at `--max-drop 1`; gate-evidence bundle attached to the release | — |
| VJ-114 | Done | Test reapers stopped early (poll budget); fixed with a 30 s deadline + yield; 0/500 and 0/500 pinned runs; quarantine and retry wrapper removed | — |

## Phase B

| ID | Status | What is on the branch | Next step |
|---|---|---|---|
| VJ-200 | Done (CPU) | `planner/` (`vj_planner`), 160 fixtures match `tools/vegajet_plan.py` | — |
| VJ-201 | Code-complete (CPU), awaiting manual rig run | `.vjpack` v2, per-tensor placement + per-card capacity, `vegajet plan --write-pack`, streaming CPU materialization (bounded memory, repack, per-rank SHA-256) + `vj_pack_verify` | MANUAL_RUN VJ-201 (plan + pack-verify on the real model); GPU upload + serving wiring next |
| VJ-202 | Done (CPU) | `eval/` vj-eval: KLD, 6-task suite, `--screen 100`, compare | — |
| VJ-203 | Code-complete, awaiting manual rig run | Logprob dump `VEGAJET_LOGITS_DUMP`; KLD reads it | MANUAL_RUN J1 logits |
| VJ-204 | Code-complete (CPU), awaiting manual rig run | `ir/` graph, validator, CPU interpreter; `ir/ornith_capture.*` reads the frozen dump format (IQ2, DOT8, Q4_A8, F16, Q8); `ir/gpu/bind.*` + `ir/gpu/exec.*` bind schema-2 graphs to planned VM descriptors and a KFD executor (CPU-verified, GPU step J5a) and replays L3 attention + L0 MoE (`vj_ir_replay ornith`) | MANUAL_RUN J3 + J6 (J6 runs on the rig CPU; weights stay local). Full-layer parity needs the owner-approved trace hook |
| VJ-205 | Code-complete (CPU); rig jobs written, not yet run | Dense, MoE, gpt-oss lowering; RoPE scaling none/linear/YaRN/Llama3/LongRoPE; GGUF v2/v3 adapter; `vj_ir_run`; 32 parity + 33 rejection cases, worst logit error 8.3e-7; real-model parity drivers `test_vj205_{dense,moe}_gpu` (per-block CPU IR vs schema-2 KFD executor, full-vocab cosine >= 0.9999 + max_abs <= 1e-5 per position, JSON report) with MANUAL_RUN steps VJ205_DENSE / VJ205_MOE | Run both on one card with the reference model (`VJ205_DENSE_LAYER` / `VJ205_MOE_LAYER`); gpt-oss stays SKIP (no model, VM refuses MXFP4/sinks/activation) |
| VJ-206 | Partial (CPU) | 3 screens + 1 full bisection, `.vjscore` v1, isotonic `q(p)` | `serve` must apply `VJ_AUTOCUT_P` (Owner) |
| VJ-207 | Code-complete on draft PR #9, awaiting contract approval | AutoCut estimate/refusal + `--explain`; PR #9 adds measured q(p) input (`autocut --score FILE`) with quality-first/speed-first counterfactuals | Owner: approve AutoCut contract rev 3 (PR #9) |
| VJ-208 | Code-complete (host), awaiting manual rig run | Cold-expert AVX2 path + fixed-slot ring OffloadBackend (PR #8, merged as 0407f11) | MANUAL_RUN VJ-208; KFD/SDMA qualifier harness still to write |
| VJ-209 | Code-complete (CPU), gpt-oss cold path on draft PR #10 awaiting contract approval | `ir/autocut.*`: cut experts masked before routing (family normalization kept), cold experts via `OffloadBackend`, capacity mode (offload before cut, explained refusal); numpy refs max error 7.2e-7 | Concrete quantized cold backend (PR #8), gpt-oss cold path (biases/clamp not in `WeightsView`), schema-2 GPU binding |
| VJ-210 | Done (CPU); rig doctor PASS (2026-12-01) | `core/gpu_family.*`, 7 sysfs fixtures; `doctor --json` 30/0/0 on 3 real MI50s | — |
| VJ-211 | Code-complete, awaiting manual rig run | USERPTR staging transport, injectable KFD ops (PR #7) | Needs an owner-confirmed small-BAR host (SKIP in MANUAL_RUN) |
| VJ-212 | Code-complete, awaiting manual rig run | Blocking `hsaco-upstream` CI (gfx906 + gfx908, upstream clang, minimal HIP shim) with a pinned 113-kernel audit baseline; 4 kernels excluded with documented compiler errors; `ops/rig_jobs/VJ-212-nightly.sh` | MANUAL_RUN VJ-212 audits the TheRock build; fix the 4 excluded kernels (readfirstlane) |
| VJ-213 | Code-complete (CPU), awaiting manual rig run | `vegajet qualify` real steps (parity, 10-min soak, RAS/ECC delta), anonymised report (hashed id, validator), aggregator (community-verified at 3) | MANUAL_RUN qualify step on the rig |
| VJ-214 | Done (CPU) | `vegajet_fit.py`, Ed25519 catalog signing, `catalog/`, `catalog.yml` | Owner: real public key, secrets |
| VJ-215 | Code-complete (CPU) | `ui/` with strict CSP; `/vj/v1/rig`, `/vj/v1/plan` (GET + validated POST), `/vj/v1/logs`, `/vj/v1/advisor` ranks the in-binary planner catalog with explanations; CORS same-origin by default with exact-origin allow-list (`--cors-origin`) | Signed VJ-214 catalog in the C++ advisor; advisor jobs route |
| VJ-216 | Code-complete, awaiting Windows hardware run | `client/win/` remote client; `windows.yml` MSVC build + mock-server test and MinGW cross build green on GitHub (ebcb0bc, 9732a2b, PR #8) | Run `vegajet.exe` against a real node (owner) |
| VJ-217 | Code-complete, awaiting manual rig run | CPack TGZ/DEB/RPM (built in ubuntu:22.04 for the glibc floor), `packaging.yml` CI (install test on Debian 12 + Ubuntu 24.04, hsaco bundle with SHA-256 manifest), fixed user unit path | MANUAL_RUN GPU package step; make packaging.yml blocking after first green; AppImage/OCI |
| VJ-218 | Done (CPU) | `vegajet doctor --fix` (dry run default, user-level fixes only), `tools/vegajet_models.py` signed-catalog pull with resume + SHA-256, wizard wiring | Consent prompt for root fixes; `models rm` |
| VJ-219 | Done (CPU) | Auto serve/bench defaults from the GPU profile + planner (flag > env > auto), `vegajet bench --report/--compare`, VJ-E codes in CLI errors (48 codes) | Real-rig check of the auto defaults via MANUAL_RUN VJ-220 |
| VJ-220 | Code-complete, awaiting manual rig run | `docs/QUICKSTART.md`, `docs/TROUBLESHOOTING.md`, 13 doc tests, CPU blocks PASS on Debian 12, Ubuntu 24.04, Fedora 41 | MANUAL_RUN VJ-220 (GPU half) |
| VJ-221 | Code-complete, awaiting manual rig run | OpenAPI, MIT client, C ABI draft, tested recipes | MANUAL_RUN VJ-221 |
| VJ-222 | Gate B: CPU rows green (2026-12-01), four rig/owner rows open | `docs/release/GATES.md` §2, `GATE_NIGHT.sh B` (B1/B2/B3/B4/B4b MET), draft `docs/release/NOTES_v0.2.0.md` | B5 UI acceptance, B7 advisor accuracy, B8 Windows LAN run, B9 three-distro token; then the integrator's version bump + tag (DEC-009/DEC-004) |

## Phase C / D

| ID | Status | Notes |
|---|---|---|
| VJ-300 | Code-complete, awaiting bridge | XGMI topology parser, ring selection, injectable peer transport, f32/f16 collectives, fake-KFD tests | Runtime adapter; qualification when the bridge exists (SKIP in MANUAL_RUN) |
| VJ-302 | Code-complete (host), awaiting frozen-oracle hook | Suffix pool + governor wired into the batch speculation seam (`--spec off\|suffix\|auto`, default off); lossless on the mock engine | Owner decision: a `n_draft` branch in the frozen engine step() |
| VJ-308 | Code-complete, awaiting image build + rig boot | mkosi recipe `live/`, `tools/live_build.sh`, 34 static tests | Build with mkosi, boot on the rig (SKIP in MANUAL_RUN) |
| VJ-309 | Code-complete (CPU/lavapipe), awaiting RADV | Vulkan layer + kernels (GEMV f32/Q8_0/Q4, RMSNorm, SwiGLU, softmax, embed, add/mul, RoPE, GQA attention + KV append), IR executor; synthetic dense decoder prefill + 5 decode steps match `ir/cpu.cpp` per tensor | RADV/gfx906 run, model-backed bench |
| VJ-311 | Code-complete (CPU), awaiting 2-box run | TCP + loopback + RoCE transports, stage scheduler, conformance suite; 2/3-stage IR pipeline (`core/pp/*`, `vj_pp_stage`) bit-exact vs single graph over loopback and TCP, receiver-side `[pp] hop_us`, 2-slot micro-batching | Two-rig run over 10GbE (SKIP in MANUAL_RUN); GPU executor is single-rank |
| VJ-301 | Blocked: hardware (XGMI bridge) | `ops/rig_jobs/VJ-301.sh`; VJ-300 host code is done; MANUAL_RUN skip `VJ-300/301` | Install an XGMI bridge, then run `VJ-301.sh` |
| VJ-307 | Blocked: hardware (MI100) | `ops/rig_jobs/VJ-307.sh` refuses without gfx908 (rc 77); MANUAL_RUN skip | MI100 card, then MFMA prefill work + qualification |
| VJ-312 | Blocked: hardware (gfx900) | `ops/rig_jobs/VJ-312.sh` refuses without gfx900 (rc 77); MANUAL_RUN skip | gfx900 card (community), then fallback kernels |
| VJ-304 | Code-complete (CPU), awaiting GPU kernels | VJQ3/VJQ2_DOT8 formats, AutoPack `plan_sub4()`, `plan --sub4 --write-pack`, sub4 planes in the streaming materializer + `vj_pack_verify`, default-off bandwidth/KLD promotion gate | GPU sub4 kernels, vj-eval quality, measured bandwidth |
| VJ-303 | Code-complete (CPU), awaiting frozen-engine hook | SlimSpec draft head as IR graph (`VJSLIMH1` sidecar), `sched::Drafter` adapter, `--spec slimspec` (default off), DSpark/D-Loop policy, opt-in AcceptMoE budget; lossless vs spec-off on mock engine | Owner: hidden-state draft hook in the frozen engine; trained head |
| VJ-305 | Code-complete (CPU), awaiting kernel | Weight-major union MoE schedule `core/moe_persistent_plan.*`, bit-exact CPU reference vs token-major, balance + bytes tests | HIP kernel (needs upstream clang toolchain), rig A/B `VJ-305.sh` |
| VJ-306 | Code-complete (CPU), awaiting GPU refill path | Decayed hot-expert promoter with hysteresis + budget, leased sealed-ledger swaps, AutoCut CPU integration; Zipf +44 pp hit rate, uniform 0 churn | GPU DMA/repack refill + rig A/B `VJ-306.sh` |
| VJ-310 | Code-complete (scripts), awaiting hardware | Windows qualification script + offline rejection tests, MANUAL_RUN skip `hw:radeon-vii-windows` | Radeon VII on Windows (owner) |
| VJ-313 | Ready for gate night | `docs/release/GATES.md` §3, `GATE_NIGHT.sh C`, draft `docs/release/NOTES_v0.3.0.md` | Gate C after the rig/hardware rows; the integrator tags `v0.3.0` (DEC-004) |
| VJ-400 | Code-complete (CPU), awaiting manual rig run | Row source (mmap, io_uring O_DIRECT, preadv fallback), bounded streaming loader with prefetch + LRU, exact VRAM/DDR/disk capacity planner, generation-checked upload leases, DDR OffloadBackend bit-exact vs CPU reference | MANUAL_RUN loader bandwidth + GPU upload on the rig |
| VJ-401 | Code-complete (CPU), awaiting RoCE NICs | `RoceTransport` over dlopen'ed libibverbs, fake-verbs conformance suite, VJ-E0049..0052 | 2-host RoCEv2 allreduce <6 us (`hw:roce-nics`) |
| VJ-402 | Code-complete (CPU), awaiting 2-node run | `--role prefill|decode|both`, 48 B `kv_ship` manifest with CRC-32C, KV page shipping over `pp::Link` into the radix cache (use-after-free fixed) | Serve flag that ships KV + 2-node GPU run |
| VJ-403 | Code-complete (CPU); VJ-403-devices PASS on rig (2026-12-01) | `libvegajet-kfd` C ABI (`include/vegajet/kfd.h`), hidden visibility, version script `VEGAJET_KFD_1`, nm + abidiff ABI gates, C consumer | Real-KFD build in MANUAL_RUN, tag `sdk-v1` |
| VJ-404 | Ready for gate night | `docs/release/GATES.md` §4, `GATE_NIGHT.sh rc`, draft `docs/release/NOTES_v1.0-rc.md` | rc gate after the VJ-400/402/403 rig rows; the integrator tags `v1.0-rc` (DEC-004) |

## Checks run on this branch (CPU)

- Baseline `origin/main`: 149/149 CPU tests pass (1 GPU test skipped).
- This branch (local gate on the CPU VM): build + `lint` target + **250/250 ctest** + privacy audit rc 0 +
  `tools/ci_regression.py --cpu-only --stages opt` 249/249. Expected skips: `vegajet_layer_test`, `vj300_links_pcie`.
- GitHub CI: `ci`, `CPU checks`, `packaging`, `Vulkan compute`, `Windows client` all green on `9732a2b`; later heads
  re-run the same workflows (check `gh run list --branch sprint/v0.2-base`).
- Flakes fixed with proof: `test_async_table_prefetch` (VJ-114), `test_grammar_api_swarm` (CPU time, not wall time),
  `api_stress_test` backpressure (gated mock), `test_pp_stage` frame count race, `test_scheduler_remote` use-after-free,
  `fake_verbs` stale iterator under ASan.

## Known issues for the owner

Decisions needed (agents cannot proceed without them):

1. Frozen `ornith_gpu.cpp`: may agents add narrow, flag-gated edits for (a) the AutoCut route mask (`VJ_AUTOCUT_P`,
   percent 0..90; VJ-206 `serve` apply) and (b) a full-layer trace hook for VJ-204 capture? The freeze guard
   (`tools/oracle_freeze.sha256`, VJ-110) must be updated by the owner in the same commit.
2. Draft PR #9 (VJ-207): approve the AutoCut contract rev 3 (measured q(p) curve input).
3. Draft PR #10 (VJ-209): approve the `WeightsView` contract rev 3 (biases + activation clamp for gpt-oss). After
   approval, the PR #8 OffloadBackend adapter must pass `FfnOptions` to `cold::ffn`.
4. VJ-303 / VJ-302: the frozen engine needs a hidden-state draft hook before `--spec slimspec` / suffix decoding run.
5. CI: flip `continue-on-error` off for `build-gfx906/908` after the first green run on TheRock (ROCm 6.4.3 image
   fails the hsaco gate); glibc floor 2.35 (ubuntu:22.04 packaging) or 2.38.
6. VJ-102 owner actions: see `docs/HYGIENE_OWNER_CHECKLIST.md` (branches, AGPL release, PolyForm, PR #1, Discussions).

Other known gaps:

1. `logprobs` on the HTTP wire is not implemented; the debug dump replaces it for KLD.
2. The `.vjpack` cache identity uses metadata and the tensor table, not a hash of the weight content.
3. `vegajet_fit.py` needs `--ram-gb/--ram-bw` because `hw_profile.json` has no host RAM fields yet.
