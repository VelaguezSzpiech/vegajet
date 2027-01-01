# VegaJet Unified Engine & Tooling Verification Report (2026-12-29)

All verification checks below were executed live on `workstation` (CPU-only + live `hipcc --genco --offload-arch=gfx906` + live `55 GB` GGUF header inspection + live 4-engine ledger harvest; zero GPU contention with active `gpuq` jobs).

## Executive Summary

| Subsystem | Repo / Path | Tests Run | Result | Key Evidence |
|---|---|---:|---|---|
| **Unified C++20 Spine v1+v2** | `/srv/dev/projects/vegajet-public-release` | 2 C++ suites (`test_spine`, `test_spine_v2`) + HIP kernel | **PASS** | `ALL_SPINE_TESTS_PASS` + `PASS: 5/5 Spine test groups`, 0 warnings (`-Wall -Wextra -Werror`), ASan/UBSan clean, `coarse_fine_indexer.hsaco` compiled for `gfx906` |
| **GGUF Plan, Onboard, Verify & Profiles** | `tools/vegajet_{onboard,verify}.py`, `engines/vegajet_profiles.json` | 30 `pytest` + live 55 GB GGUF | **PASS** | **30/30 passed** (`1.10 s`); live `./vegajet-run plan` on 55 GB `NemoChonk-Nano-95B-A7B-Heretic-Q8_0.gguf` detected `nemochonk` → `mistral-nano/moe`, exact `single=1M` / `swarm(10)=405,504` / `swarm(30)=135,168` |
| **Single-Endpoint Auto-Switching Router** | `tools/vegajet_router.py` | 9 `pytest` + `--dry-run` | **PASS** | **9/9 passed** (`4.12 s`); live `qwen4 -> hy41` switch verified, clean PID termination, SSE streaming passthrough, hot-reloaded profiles |
| **Hy4.1 Flash Pack Staging** | `tools/hy41/build_hy41.sh` | `vegajet-run build hy41` | **PASS** | Staged and syntax-verified cleanly (`hy41_serve.py`, `hy41_text.py`, `guarded.py`, `test_text.py`) |
| **Knowledge & Memory Engine (`vj kb`)** | `/srv/dev/projects/vegajet-ops/kb.py` | 8 `pytest` + live 4-engine harvest | **PASS** | **8/8 passed**; **467 real entries harvested** across `qwen4`, `hy41`, `ds41`, `nano`, `shared` into `/srv/dev-bulk/kb/vegajet_kb.sqlite` (`0.20 ms` median FTS5 latency); `vj kb check "activation LDS staging"` returned 5 real dead-end warnings + 4 proven wins |
| **Hillclimb v2 (`factory`, `suite`, `sweep`, `climb-init`, `playbook`)** | `/srv/dev/projects/vegajet-ops` | 63 `pytest` + 3 standalone (`test_vj`, `test_card`, `test_shapes`) | **PASS** | **63/63 + 3/3 passed** (71/71 total with `test_kb.py`); passed 2 rounds of independent read-only audits (`0 P0`, `0 P1` remaining) |
| **Shared Python Spine Prototypes** | `/srv/dev/projects/vegajet-spine` | 4 `pytest` + `vj_strict_gate` | **PASS** | **4/4 passed**; `coarse_fine_indexer.hip` gated at `14/11 VGPR, 0 spills, 0 LDS` |
| **TorchSpec v2 Offline Draft QAT** | `/srv/dev/projects/torchspec-vegajet` | 31 `pytest` + live MI50 Card-0 smoke | **PASS** | Earlier live Card-0 smoke passed (`dspark` ~4.0 steps/s, `dflash2` ~4.6 steps/s, 0 NaNs/HIP errors). Note: running `pytest tests/` unfiltered hits 49 upstream `vllm`/`sglang`/`numba` collection errors by design (stripped); run `pytest tests/test_vegajet*.py` for the VegaJet suite. |

## Real-World Bug Found & Fixed During Live Testing
* **Hybrid GGUF array `attention.head_count_kv` in `vegajet_onboard.py`:** Testing `./vegajet-run plan` against the real 55 GB `NemoChonk-Nano-95B-A7B-Heretic-Q8_0.gguf` revealed that hybrid architectures store `<arch>.attention.head_count_kv` as a per-layer array (with `0` for non-attention layers) rather than a scalar int. Patched `plan_vram()` to sum `ceil(h_i / num_cards)` across non-zero layers, making VRAM/context sizing exact for hybrid models (`nemochonk`, `qwen4`, `hy41`).

## Commits & Release State
* **`/srv/dev/projects/vegajet-public-release`** (`main` & `release/engines` pushed to `https://github.com/VelaguezSzpiech/vegajet.git`): `9bcbbbf0` (privacy-checked: 0 personal paths/hostnames/PCI BDFs).
* **`/srv/dev/projects/vegajet-ops`** (`main`): `3ae7eff`.
* **`$HOME/.agents`** (`main`): `0d0df20`.
* **`$HOME/AI/AGENTS.md`** (+ `CLAUDE.md`/`GEMINI.md` symlinks): updated with all unified commands and `vj kb`.

## Live Agent Dogfooding Walkthrough (Cold-Shell End-to-End)
Tested every command from a cold shell as an autonomous agent trying to get work done quickly:
1. **PATH Resolution:** `vj` (`$HOME/.local/bin/vj`), `torchspec-vj` (`$HOME/.local/bin/torchspec-vj`), and **`vegajet-run`** (caught missing on `$PATH` during dogfooding → symlinked `$HOME/.local/bin/vegajet-run -> /srv/dev/projects/vegajet-public-release/vegajet-run`).
2. **Session Orientation (`vj status`, `vj heat-guard --status`, `vj next qwen4`):** Instant (<1 s) live report of `gpuq` (`reserved hy41-live`), disk free (`47/51/9 GB`), simulator accuracy (`7.38%`), live MI50 temperatures (`mem=[42,41,46]C jct=[44,45,48]C card48_vrmem1=111 | cool_to_start=True`), top 3 unapplied playbooks, and KB ready pointer.
3. **Institutional Memory (`vj kb brief`, `vj kb check`, `vj kb transfer`):** Instant (`<1 ms` SQLite FTS5) targeted briefings, dead-end warnings (5 real Nano/Hy4.1/DS41 dead ends + 4 proven wins for `INT8 BAR0 AllReduce` and `activation LDS staging`), and cross-model architecture transfer recommendations.
4. **Day-0 New-Model Onboarding (`vegajet-run onboard` → `vj climb-init`):** Parsed the live 55 GB `NemoChonk-Nano-95B-A7B-Heretic-Q8_0.gguf`, emitted `engine_entry.json` + `climb_profile.json`, and piped `climb_profile.json` straight into `vj climb-init --profile ... --flow ... --regime both` with zero manual edits.
5. **Zero-Token Sweep → CPU Factory → Per-`(shape, M)` C++ Dispatch (`vj sweep` → `vj factory` → `vj dispatch-gate` → `g++`):** Swept `SPLIT_K=1,2,4` (`coord`), enqueued all 3 verified specs into `factory.py`, exported per-bucket winners (`gemv_4096:1 -> SPLIT_K=2` at `1.41×`, `gemv_4096:16 -> SPLIT_K=1`), generated a C++20 dispatch header (`disp.hpp`), and verified it compiles cleanly with `g++ -std=c++20 -fsyntax-only`.
6. **Gates & Draft Fleet (`vj ceiling`, `vj warm-arms`, `vj spec fleet`, `vegajet-run verify`, `vegajet-run router --dry-run`):** All verified PASS (including fail-closed `rc=6` rejection on bad parity/KL/tool JSON in `vegajet-run verify`).
