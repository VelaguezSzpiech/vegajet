# Sprint branch status — `sprint/v0.2-base`

Base: `origin/main` @ `8bc6001` (v0.1.2). Built and tested on a CPU-only machine (no GPU).
Nothing on this branch has run on the rig. Every "done" below means **code + CPU tests pass**;
GPU behaviour is unverified until the owner runs `ops/rig_jobs/MANUAL_RUN.sh` and returns `rig-results.tgz`.

Legend: **Done (CPU)** = implemented, CPU tests pass · **Code-complete, awaiting manual rig run** = all CPU work
done, the GPU check is a step in `MANUAL_RUN.sh` · **Partial** = first steps implemented · **Plan** = technical
plan only · **Owner** = needs a human decision. No task is "blocked" on the rig: agents never connect to it.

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
| VJ-101 | Done | `docs/REPO_MAP.md`: 30 top-level dirs, subsystems, entry points, targets, per-lane tests; 25 ranked refactor items with evidence | — |
| VJ-102 | Partial (owner actions) | `METRICS_MANIFEST.md`, `DCO.md`, CONTRIBUTING DCO section, `docs/HYGIENE_OWNER_CHECKLIST.md` with exact commands | Owner: branch cleanup, AGPL release, PolyForm decision, PR #1, Discussions, DCO CI |
| VJ-103 | Owner | `TECH_PHASE_D.md` | Licensing decision, hardware order |
| VJ-104 | Done | Owner approved contract PR #6 | — |
| VJ-105 | Code-complete, awaiting manual rig run | `tools/golden_capture.py`, `tools/golden_compare.py` | MANUAL_RUN J1 |
| VJ-106 | Done (CPU) | `core/config.*`, `core/vj_error.hpp`, `core/log.*` | Wider adoption in CLI |
| VJ-107 | Code-complete (CPU), awaiting manual rig run | Zero-spill preflight; AQL header-last release publish, write-index-before-doorbell, bounded waits, negative-signal fix; T-25 power policy tests; mock deadlock regression (TSan clean); 10k-dispatch soak in MANUAL_RUN | Real AQL soak + power under load on the rig |
| VJ-108 | Done (CPU) | Localhost default, LAN opt-in, bearer API key, kernel 6.12–7.0 doctor rule | — |
| VJ-109 | Done (CPU) | Presets, lint, `unit-cpu` CI | GPU compile job: see VJ-212 |
| VJ-110 | Done (CPU) | Oracle `ornith_gpu.cpp` frozen by SHA-256 guard (`tools/oracle_freeze.sha256`); 21 staged refs classified in `docs/plan/VJ110_STAGED_BRANCHES.md`; selected sidecars imported behind 5 default-off flags | Hardware oracle capture (rig) |
| VJ-111 | Plan | Gate list in `TECH_PHASE_A_INFRA.md` | Gate night |
| VJ-114 | Done | Test reapers stopped early (poll budget); fixed with a 30 s deadline + yield; 0/500 and 0/500 pinned runs; quarantine and retry wrapper removed | — |

## Phase B

| ID | Status | What is on the branch | Next step |
|---|---|---|---|
| VJ-200 | Done (CPU) | `planner/` (`vj_planner`), 160 fixtures match `tools/vegajet_plan.py` | — |
| VJ-201 | Code-complete (CPU), awaiting manual rig run | `.vjpack` v2, per-tensor placement + per-card capacity, `vegajet plan --write-pack`, streaming CPU materialization (bounded memory, repack, per-rank SHA-256) + `vj_pack_verify` | MANUAL_RUN VJ-201 (plan + pack-verify on the real model); GPU upload + serving wiring next |
| VJ-202 | Done (CPU) | `eval/` vj-eval: KLD, 6-task suite, `--screen 100`, compare | — |
| VJ-203 | Code-complete, awaiting manual rig run | Logprob dump `VEGAJET_LOGITS_DUMP`; KLD reads it | MANUAL_RUN J1 logits |
| VJ-204 | Code-complete (CPU), awaiting manual rig run | `ir/` graph, validator, CPU interpreter; `ir/ornith_capture.*` reads the frozen dump format (IQ2, DOT8, Q4_A8, F16, Q8); `ir/gpu/bind.*` + `ir/gpu/exec.*` bind schema-2 graphs to planned VM descriptors and a KFD executor (CPU-verified, GPU step J5a) and replays L3 attention + L0 MoE (`vj_ir_replay ornith`) | MANUAL_RUN J3 + J6 (J6 runs on the rig CPU; weights stay local). Full-layer parity needs the owner-approved trace hook |
| VJ-205 | Code-complete (CPU) | Dense, MoE, gpt-oss lowering; RoPE scaling none/linear/YaRN/Llama3/LongRoPE; GGUF v2/v3 adapter; `vj_ir_run`; 32 parity + 33 rejection cases, worst logit error 8.3e-7 | Schema-2 GPU binding, then real-model parity jobs |
| VJ-206 | Partial (CPU) | 3 screens + 1 full bisection, `.vjscore` v1, isotonic `q(p)` | `serve` must apply `VJ_AUTOCUT_P` (Owner) |
| VJ-207 | Code-complete on draft PR #9, awaiting contract approval | AutoCut estimate/refusal + `--explain`; PR #9 adds measured q(p) input (`autocut --score FILE`) with quality-first/speed-first counterfactuals | Owner: approve AutoCut contract rev 3 (PR #9) |
| VJ-208 | Code-complete (host), awaiting manual rig run | Cold-expert AVX2 path + fixed-slot ring OffloadBackend (PR #8, merged as 0407f11) | MANUAL_RUN VJ-208; KFD/SDMA qualifier harness still to write |
| VJ-209 | Code-complete (CPU), gpt-oss cold path on draft PR #10 awaiting contract approval | `ir/autocut.*`: cut experts masked before routing (family normalization kept), cold experts via `OffloadBackend`, capacity mode (offload before cut, explained refusal); numpy refs max error 7.2e-7 | Concrete quantized cold backend (PR #8), gpt-oss cold path (biases/clamp not in `WeightsView`), schema-2 GPU binding |
| VJ-210 | Done (CPU) | `core/gpu_family.*`, 7 sysfs fixtures | Real sysfs via MANUAL_RUN J1 doctor |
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
| VJ-222 | Plan | Gate checklist in `TECH_UI_WINDOWS_DOCKING.md` | Gate night |

## Phase C / D

| ID | Status | Notes |
|---|---|---|
| VJ-300 | Code-complete, awaiting bridge | XGMI topology parser, ring selection, injectable peer transport, f32/f16 collectives, fake-KFD tests | Runtime adapter; qualification when the bridge exists (SKIP in MANUAL_RUN) |
| VJ-302 | Code-complete (host), awaiting frozen-oracle hook | Suffix pool + governor wired into the batch speculation seam (`--spec off\|suffix\|auto`, default off); lossless on the mock engine | Owner decision: a `n_draft` branch in the frozen engine step() |
| VJ-308 | Code-complete, awaiting image build + rig boot | mkosi recipe `live/`, `tools/live_build.sh`, 34 static tests | Build with mkosi, boot on the rig (SKIP in MANUAL_RUN) |
| VJ-309 | Code-complete (CPU/lavapipe), awaiting RADV | Vulkan layer + kernels (GEMV f32/Q8_0/Q4, RMSNorm, SwiGLU, softmax, embed, add/mul, RoPE, GQA attention + KV append), IR executor; synthetic dense decoder prefill + 5 decode steps match `ir/cpu.cpp` per tensor | RADV/gfx906 run, model-backed bench |
| VJ-311 | Code-complete (CPU), awaiting 2-box run | TCP + loopback + RoCE transports, stage scheduler, conformance suite; 2/3-stage IR pipeline (`core/pp/*`, `vj_pp_stage`) bit-exact vs single graph over loopback and TCP, receiver-side `[pp] hop_us`, 2-slot micro-batching | Two-rig run over 10GbE (SKIP in MANUAL_RUN); GPU executor is single-rank |
| VJ-301, 307, 312 | Plan | `TECH_HARDWARE.md` |
| VJ-304 | Code-complete (CPU), awaiting GPU kernels | VJQ3/VJQ2_DOT8 formats, AutoPack `plan_sub4()`, `plan --sub4 --write-pack`, sub4 planes in the streaming materializer + `vj_pack_verify`, default-off bandwidth/KLD promotion gate | GPU sub4 kernels, vj-eval quality, measured bandwidth |
| VJ-303 | Code-complete (CPU), awaiting frozen-engine hook | SlimSpec draft head as IR graph (`VJSLIMH1` sidecar), `sched::Drafter` adapter, `--spec slimspec` (default off), DSpark/D-Loop policy, opt-in AcceptMoE budget; lossless vs spec-off on mock engine | Owner: hidden-state draft hook in the frozen engine; trained head |
| VJ-305 | Code-complete (CPU), awaiting kernel | Weight-major union MoE schedule `core/moe_persistent_plan.*`, bit-exact CPU reference vs token-major, balance + bytes tests | HIP kernel (needs upstream clang toolchain), rig A/B `VJ-305.sh` |
| VJ-306 | Code-complete (CPU), awaiting GPU refill path | Decayed hot-expert promoter with hysteresis + budget, leased sealed-ledger swaps, AutoCut CPU integration; Zipf +44 pp hit rate, uniform 0 churn | GPU DMA/repack refill + rig A/B `VJ-306.sh` |
| VJ-310 | Code-complete (scripts), awaiting hardware | Windows qualification script + offline rejection tests, MANUAL_RUN skip `hw:radeon-vii-windows` | Radeon VII on Windows (owner) |
| VJ-313 | Plan | `TECH_PHASE_C.md` | Gate night |
| VJ-400 | Code-complete (CPU), awaiting manual rig run | Row source (mmap, io_uring O_DIRECT, preadv fallback), bounded streaming loader with prefetch + LRU, exact VRAM/DDR/disk capacity planner, generation-checked upload leases, DDR OffloadBackend bit-exact vs CPU reference | MANUAL_RUN loader bandwidth + GPU upload on the rig |
| VJ-401 | Code-complete (CPU), awaiting RoCE NICs | `RoceTransport` over dlopen'ed libibverbs, fake-verbs conformance suite, VJ-E0049..0052 | 2-host RoCEv2 allreduce <6 us (`hw:roce-nics`) |
| VJ-402 | Code-complete (CPU), awaiting 2-node run | `--role prefill|decode|both`, 48 B `kv_ship` manifest with CRC-32C, KV page shipping over `pp::Link` into the radix cache (use-after-free fixed) | Serve flag that ships KV + 2-node GPU run |
| VJ-403 | Code-complete (CPU), awaiting manual rig run | `libvegajet-kfd` C ABI (`include/vegajet/kfd.h`), hidden visibility, version script `VEGAJET_KFD_1`, nm + abidiff ABI gates, C consumer | Real-KFD build in MANUAL_RUN, tag `sdk-v1` |
| VJ-404 | Plan | `TECH_PHASE_D.md` |

## Checks run on this branch (CPU)

- Baseline `origin/main`: 149/149 CPU tests pass (1 GPU test skipped).
- This branch: 187/187 CPU tests pass at the last full gate; the flaky test runs via a 1-retry wrapper.
- `tools/privacy_audit.sh`: PASS (working tree + commits after the baseline in `ops/privacy_baseline.txt`).

## Known issues for the owner

1. Owner decision: may agents add narrow, flag-gated edits to frozen `ornith_gpu.cpp` for (a) the AutoCut route mask
   (`VJ_AUTOCUT_P`, percent 0..90) and (b) a trace hook for full-layer VJ-204 capture? The current dump has only
   L0 MoE and L3 attention.
2. `logprobs` on the HTTP wire is not implemented; the debug dump replaces it for KLD.
3. The `.vjpack` cache identity uses metadata and the tensor table, not a hash of the weight content.
4. `vegajet_fit.py` needs `--ram-gb/--ram-bw` because `hw_profile.json` has no host RAM fields yet.
