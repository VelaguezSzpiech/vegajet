# Sprint branch status — `sprint/v0.2-base`

Base: `origin/main` @ `8bc6001` (v0.1.2). Built and tested on a CPU-only machine (no GPU).
Nothing on this branch has run on the rig. Every "done" below means **code + CPU tests pass**;
GPU behaviour is unverified until the rig commands in the linked plan pass.

Legend: **Done (CPU)** = implemented, CPU tests pass · **Partial** = first steps implemented ·
**Plan** = technical plan only · **Owner** = needs a human decision · **Needs rig** = next step is GPU work.

## How to pick this up on the rig PC

```bash
git fetch origin && git switch sprint/v0.2-base
cmake --preset cpu-release && cmake --build --preset cpu-release && ctest --preset cpu-release   # CPU gate
cmake --preset gpu-gfx906 && cmake --build --preset gpu-gfx906                                     # GPU build
python3 tools/golden_capture.py --model <model-file> --dry-run   # then without --dry-run (VJ-105)
```
Then follow the "Needs rig" items in order: VJ-105 → VJ-107 → VJ-204 → VJ-201/208/210.

## Phase A

| ID | Status | What is on the branch | Next step |
|---|---|---|---|
| VJ-100 | Done (CPU), Owner | `include/vegajet/{planner,autopack,autocut,ir,transport,error,c_api}.hpp`, `docs/CONTRACTS.md`, `.github/CODEOWNERS`. Error value types live in `vegajet::status` (avoids an ODR clash with VJ-106 exceptions). | Owner review = VJ-104 |
| VJ-101 | Plan | `TECH_PHASE_A_INFRA.md` | Repo map |
| VJ-102 | Plan | `TECH_PHASE_D.md` (hygiene section) | Owner actions |
| VJ-103/104 | Owner | `TECH_PHASE_D.md` (owner procedures) | Decide licensing, order hardware, approve contracts |
| VJ-105 | Done (CPU), Needs rig | `tools/golden_capture.py` (dry-run tested), `tools/golden_compare.py` (unit tests) | Run capture on the rig |
| VJ-106 | Done (CPU) | `core/config.*`, `core/vj_error.hpp`, `core/log.*`, env > CLI > file | Wider adoption in CLI |
| VJ-107 | Partial, Needs rig | Zero-spill/scratch preflight in `load_hsaco` (`VJ_ALLOW_SPILLS=1` override) | T-25 power fix + AQL deadlock patch on rig |
| VJ-108 | Done (CPU) | Localhost default, LAN opt-in, bearer API key (constant-time), kernel 6.12–7.0 doctor rule | — |
| VJ-109 | Done (CPU) | `CMakePresets.json`, `.clang-format`, `.clang-tidy`, lint target, `unit-cpu` + gfx906/gfx908 CI jobs | `unit-cpu` passes in GitHub CI. The gfx906/gfx908 compile jobs are non-blocking: the CI ROCm 6.4.3 image fails the hsaco gate (60 B scratch in `vj_gemm_q8_dp4a_tiled_32x32x128_splitk_kernel`, stale VGPR waiver on gfx908). Switch the job to a TheRock 7.12 image, then make gfx906 blocking |
| VJ-110 | Plan | `TECH_UNIVERSAL_IR.md` (oracle freeze; `ornith_gpu.cpp` untouched) | Merge staged branches behind flags |
| VJ-111 | Plan | Gate list in `TECH_PHASE_A_INFRA.md` | Gate night |

## Phase B

| ID | Status | What is on the branch | Next step |
|---|---|---|---|
| VJ-200 | Done (CPU) | `planner/` (`vj_planner`), 160 fixtures match `tools/vegajet_plan.py` exactly | — |
| VJ-201 | Partial, Needs rig | `.vjpack` cache (`core/autopack/cache.*`), `vegajet plan <model> [--cards] [--json]` | Serve wiring + tensor materialization |
| VJ-202 | Done (CPU) | `eval/` vj-eval: KLD, 6-task suite, `--screen 100`, compare | — |
| VJ-203 | Partial, Needs rig | Logprob dump `VEGAJET_LOGITS_DUMP` in sampler; KLD reads it | Reference runs on rig |
| VJ-204 | Partial (critical path), Needs rig | `ir/`: typed SSA graph, validator, CPU interpreter, tensor-dump replay `vj_ir_replay` | Capture Ornith layer dumps from the oracle; replay layer by layer |
| VJ-205 | Plan | `TECH_UNIVERSAL_IR.md` | After VJ-204 |
| VJ-206 | Plan | `.vjscore` format + bisection in `TECH_EVAL_API.md` | Rig |
| VJ-207 | Partial | AutoCut estimate/refusal facade on the planner, `vegajet autocut --explain` | Measured curves (VJ-206) |
| VJ-208 | Partial, Needs rig | CPU cold-expert path: scalar/AVX2/AVX-512 Q4_K/Q8_0/Q4_0 dot, SwiGLU FFN, pinned ring | KFD registration + SDMA adapter |
| VJ-209 | Plan | `TECH_UNIVERSAL_IR.md`, `TECH_PLANNER_AUTOCUT_CORE.md` | After VJ-205/206 |
| VJ-210 | Done (CPU) | `core/gpu_family.*` (MI50-16/32, MI60, Radeon VII, Pro VII, MI100), 7 sysfs fixtures | Check on real sysfs |
| VJ-211 | Plan | USERPTR design in `TECH_HARDWARE.md` | Rig |
| VJ-212 | Plan | `TECH_HARDWARE.md` | gfx908 compile in CI |
| VJ-213 | Partial | `vegajet doctor --report`, `vegajet qualify` (GPU steps = `needs-rig`) | Rig steps |
| VJ-214 | Done (CPU) | `tools/vegajet_fit.py` + SHA-256 catalog manifest | C++ `vegajet fit` subcommand; Ed25519 |
| VJ-215 | Partial | `ui/` (6 pages), served on `GET /` and `/ui/*` with strict CSP | Advisor/Plan/Logs JSON routes |
| VJ-216 | Plan | `TECH_UI_WINDOWS_DOCKING.md` | MinGW build |
| VJ-217 | Partial | CPack TGZ/DEB/RPM, install rules, `tools/hsaco_manifest.py`, AppImage/OCI recipes | Build packages on a GPU build |
| VJ-218 | Partial | `tools/vegajet_setup.py` (dry-run default), `packaging/systemd/vegajet.service` | `doctor --fix`, model download |
| VJ-219 | Partial | `docs/ERRORS.md` + `docs/errors.json` (40 codes) | `vegajet bench`, auto defaults |
| VJ-220 | Plan | `TECH_ADVISOR_QOL.md` | Distro container tests |
| VJ-221 | Done (CPU) | `docs/api/openapi.yaml`, MIT Python client, C ABI draft, router recipes | — |
| VJ-222 | Plan | Gate checklist in `TECH_UI_WINDOWS_DOCKING.md` | Gate night |

## Phase C / D

| ID | Status | Notes |
|---|---|---|
| VJ-302 | Partial (CPU core) | `core/suffix_pool.*`, `core/suffix_governor.*`, default OFF; engine wiring + rig A/B open |
| VJ-300, 301, 307, 312 | Plan | `TECH_HARDWARE.md` |
| VJ-303–306, 308–311, 313 | Plan | `TECH_PHASE_C.md` |
| VJ-400–404 | Plan | `TECH_PHASE_D.md` |

## Checks run on this branch (CPU)

- Baseline `origin/main`: 149/149 CPU tests pass (1 GPU test skipped).
- This branch: 175/175 CPU tests pass (`ctest --test-dir build-cpu -j3`, 3 consecutive runs).
- `test_async_table_prefetch` (io_uring) is flaky on clean `origin/main` too: 2 failures in 40 runs of the
  baseline binary. This branch does not change it. Fix it in a separate PR.
- `tools/privacy_audit.sh`: working-tree scan clean. The full-history scan fails on old commits that
  are already on `origin/main` (the same failure occurs on clean `origin/main`). **Owner decision needed.**

## Known issues for the owner

1. Privacy audit history failure (see above).
2. `logprobs` on the HTTP wire is not implemented (device-side argmax sampler); the debug dump replaces it for KLD.
3. The `.vjpack` cache identity uses metadata and the tensor table, not a hash of the weight content.
5. Flaky `test_async_table_prefetch` (pre-existing).
4. `vegajet_fit.py` needs `--ram-gb/--ram-bw` because `hw_profile.json` has no host RAM fields yet.
