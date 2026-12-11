<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# VegaJet Canonical Project State

> Historical snapshot; see the [project status](../plan/STATUS.md) for current information.

Compact, compaction-proof snapshot of active blockers, proven facts, refuted hypotheses, ticket exclusions, and quickstart commands. Machine-readable exclusion state is managed by `tools/state_ledger.py`.

---

## 1. Active Blockers

| Blocker | Scope | Owner / Next Action |
|---|---|---|
| **Frozen Oracle Batch (`DEC-001`)** | `models/ornith/ornith_gpu.cpp`: J1 page fault (`:4817`), golden-capture hardcodes, 4 feature hooks (`VJ-206`, `VJ-302`, `VJ-303`, `VJ-204`) | Owner approval of `oracle-staging` batched PR (`docs/NEEDS_DECISION.md`) |
| **TP=2 Golden Recapture (`VJ-105`)** | First PASS ran at TP=3 despite TP=2 label (`bench --tp` GPU-visibility bug now fixed) | Recapture J1 at true `--tp 2 --cards 0,1` on rig |
| **Hybrid Code-Lossless Drift** | TP=3 hybrid tg128 hit 190.83 tok/s but code-lossless was 29/129 vs claimed 129/129 | Evidence-gated investigation (CPU/micro-model check first) |
| **Card status (`DEC-003`)** | The former CE-prone card was replaced; all three now run at 1140 MHz with similar warm HBM bandwidth | Reassess the historical quarantine decision against the replacement card (`docs/NEEDS_DECISION.md`) |
| **Open Policy & Contract Decisions (`DEC-002..008`)** | Fan policy, release tags, merge-to-`main` criteria, PR #9 (`VJ-207`), PR #10 (`VJ-209`), CI strictness/glibc floor & `VJ-102` hygiene | Owner quick-approve in `docs/NEEDS_DECISION.md` |

---

## 2. Proven Facts

- **Rig Topology:** 3x AMD MI50 (`gfx906`, 32 GiB each), TheRock 7.12, 200 W caps (1200 W PSU; `docs/RIG_POLICY.md`), PCIe-only (**no XGMI bridge**).
- **GPU Build Gate (J0):** `gpu-gfx906` builds clean with TheRock 7.12; **42/42 code objects** pass `hsaco` gate with **0 B private** (zero register spill).
- **Sysfs & Calibration:** `doctor --json` passes **30 PASS / 0 WARN / 0 FAIL** on 3 real MI50s (RAS 0); `doctor --bench` HBM stream (`s_memrealtime`) calibrated warm at **841.9 / 840.8 / 839.7 GB/s**, all at 1140 MHz (2026-12-11; P2P table in `docs/RIG_POLICY.md`).
- **Baseline Perf & Parity (TP=3):** Raw tg128 **177.56 tok/s**, Tier-1 code parity **32/32 PASS**; standalone C ABI consumer (`VJ-403-devices`) PASS (1 device, 240 SIMD, 32 GiB).
- **CPU Gate:** `sprint/v0.2-base` passes **250/250 ctest**, `tools/ci_regression.py --cpu-only --stages opt` 249/249, and `tools/privacy_audit.sh` `rc=0`.
- **Wave 2 Structural Speedups (`lane/infra/structural-speedups`):**
  - `ccache` auto-detection in CMake for fast incremental rebuilds across worktrees.
  - `MANUAL_RUN.sh --tier fast|heavy` to split rapid daytime smoke/parity checks from heavy multi-card/full-matrix runs.
  - 2-layer micro-model workflow for fast local/rig parity iteration without full-model load overhead.
  - `RuntimeAdapter` shared load/transport seam unifying model loading and transport wiring across entrypoints.
- **`gpuq` Card-Subset Locking Finding:**
  - `gpuq` is strictly a **single-rig global lock** (`holder` is a single object mirrored to one global lease file); `--cards N` exists only on `gpuq load` and `gpuq await-free` as a free-card count check, and `run`/`acquire` do not accept `--cards`.
  - Preflight checks VRAM across all detected cards and rejects if any process is attached to KFD, preventing concurrent disjoint-card jobs.
  - A clean future patch would replace scalar `holder` with per-card/card-set leases, accept `--cards <idx-list>` on `run`/`acquire` (exporting `HIP_VISIBLE_DEVICES`/`ROCR_VISIBLE_DEVICES`), and scope VRAM/KFD preflight and RAS polling to the leased subset.

---

## 3. Refuted Hypotheses (Do Not Re-Investigate)

| ID | Hypothesis | Status | Notes |
|---|---|---|---|
| **HYP-001** | **64-multiple theory** | **REFUTED** | Alignment/padding to multiples of 64 is **not** the root cause of the observed parity/fault behavior. Do not spend subagent or rig cycles re-testing 64-multiple padding theories. |

> Add any newly falsified hypothesis here and in `tools/state_ledger.py` immediately upon refutation.

---

## 4. Ticket Exclusions (Automated via `tools/state_ledger.py`)

Rig campaigns must automatically filter out hardware-impossible and OS-incompatible tickets so queues never waste slots or report false failures.

- **`blocked:hw` (excluded from rig campaigns):**
  - `VJ-301` — requires XGMI bridge
  - `VJ-307` — requires MI100 (`gfx908`)
  - `VJ-312` — requires `gfx900` hardware
  - `VJ-310` — requires Radeon VII on Windows
  - `VJ-401` — requires 2-host RoCEv2 NICs
  - `VJ-402` — requires 2-node GPU run (also `unwired`)
  - `VJ-311` — requires 2-box 10GbE run
- **`blocked:win` (excluded from Linux rig campaigns):**
  - `VJ-216` — requires Windows host run against a real node
- **`unwired` (CPU/lib code exists, missing CLI/GPU/serving wiring per Vertical-Slice DoD):**
  - `VJ-201`, `VJ-304`, `VJ-306`, `VJ-400`, `VJ-402`, `VJ-309`

---

## 5. Quickstart Commands

```bash
# 1. Verify local environment & toolchain
python3 tools/env_check.py

# 2. Run campaign preflight (validates rig readiness, oracle freeze, exclusions)
python3 tools/campaign_preflight.py

# 3. Filter a ticket list to rig-runnable tickets only
python3 tools/state_ledger.py --filter-runnable VJ-105 VJ-107 VJ-216 VJ-301 VJ-307 VJ-402

# 4. Print compact state summary or run ledger self-test
python3 tools/state_ledger.py --summary
python3 tools/state_ledger.py --self-test

# 5. Execute a rig campaign (on rig host only; never from CPU-only agent VMs)
python3 tools/rig_run.py

# 6. Fast local CPU gate & privacy audit
bash tools/vj_fast_gate.sh
bash tools/privacy_audit.sh
```
