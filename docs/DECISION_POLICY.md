<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# VegaJet Decision Policy

This document defines when agents act autonomously versus when they must escalate to the owner, how frozen-oracle edits are batched safely, what "done" means for a vertical slice, and what evidence is required before spending GPU rig time.

---

## 1. Autonomous vs. Owner-Escalation Matrix

Agents must **never stall** on low-stakes engineering calls, and must **never bypass** owner authority on high-stakes, irreversible, or hardware-affecting decisions.

| Category | Autonomous (Agent Executes & Reports) | Owner-Escalation (Queue in `docs/NEEDS_DECISION.md`) |
|---|---|---|
| **Code & Fixes** | Bug fixes, lint/`-Werror` cleanups, unit tests, and refactors strictly inside the agent's owned lane paths. | Any edit to `models/ornith/ornith_gpu.cpp` or `tools/oracle_freeze.sha256`. |
| **Contracts & ABI** | Implementing against existing frozen headers in `docs/CONTRACTS.md` and `include/vegajet/`. | Changing public headers, contract revisions, IR/pack schemas, or `libvegajet-kfd` C ABI symbols. |
| **Rig & Hardware** | Filtering out `blocked:hw` / `blocked:win` tickets via `tools/state_ledger.py`; running CPU preflight and mock-KFD checks; writing `ops/rig_jobs/*.sh` job entries. | Fan curves, power caps, `pp_table`/VBIOS writes, card quarantine status, or physical rig reconfiguration. |
| **Branching & Git** | Committing on `lane/<lane>/<slug>`, rebasing own lane branch, reverting own broken commit, opening draft PRs. | Merging into `main`, force-pushing shared branches, deleting another lane's branch, cutting release tags (`v*`, `sdk-v*`). |
| **CI & Tooling** | Adding/fixing lane tests, preflight scripts, and non-blocking diagnostics; keeping `tools/privacy_audit.sh` at `rc=0`. | Flipping blocking CI gates, changing glibc/distro floors, or updating `ops/privacy_baseline.txt`. |
| **Governance** | Updating lane status notes, `docs/plan/STATUS.md`, and draft release checklists. | Licensing (AGPL/PolyForm), signing keys, repository settings, Discussions, or external announcements. |

### Escalation Rule
When an agent hits an Owner-Escalation item:
1. Add a concise entry to `docs/NEEDS_DECISION.md` with a **Recommended Default** and 2–3 concrete options.
2. Continue all unblocked work in parallel; do not idle the lane waiting for a synchronous reply.

---

## 2. Frozen Oracle Workflow (`oracle-staging` + Batched PR)

`models/ornith/ornith_gpu.cpp` is guarded by `tools/oracle_freeze.sha256` and `tools/check_oracle_freeze.py` (VJ-110). Direct edits on `main` or `sprint/*` break CI and are forbidden.

To avoid opening fragmented, blocked PRs while still unblocking critical fixes and hooks, all oracle changes use a **single `oracle-staging` batch workflow**:

1. **Staging branch (`oracle-staging`)**:
   - Branched from the active sprint integration branch (`sprint/v0.2-base`).
   - Collects all narrow, default-off or bugfix edits to `models/ornith/ornith_gpu.cpp` in one place:
     - J1 page-fault fix (`models/ornith/ornith_gpu.cpp:4817`)
     - Golden-capture hardcode cleanup
     - Four default-off feature hooks: `VJ-206` (`VJ_AUTOCUT_P` route mask), `VJ-302` (`n_draft` suffix speculation), `VJ-303` (SlimSpec hidden-state draft hook), and `VJ-204` (full-layer trace hook)
   - Never weakens `check_oracle_freeze.py` on `main` or `sprint/*`; the freeze check stays strictly green on every integration branch.
2. **One Owner-Reviewable PR**:
   - All staged edits are presented as a single, cleanly split commit series in one PR targeting `sprint/v0.2-base`.
   - The PR includes the full `git diff -- models/ornith/ornith_gpu.cpp`, proof that all hooks default OFF with zero behavioral drift when disabled, and the rig parity verification command.
3. **Single Checksum Refresh (Owner Only)**:
   - Only after explicit owner approval and rig parity pass does the owner refresh `tools/oracle_freeze.sha256`, update `docs/plan/oracle_artifact_manifest.json` and `docs/plan/ORNITH_ORACLE.md`, and merge the batch.

---

## 3. Vertical-Slice Definition of Done (DoD)

No feature or ticket may be marked **code-complete** (or **Done (CPU)**) if it only exists as an isolated library, header, or standalone micro-benchmark. Every vertical slice must satisfy all four gates:

1. **Core Implementation & Unit Tests**:
   - Compiles warning-clean (`-Werror`) under CPU-only build (`-DVEGAJET_CPU_ONLY=ON`) and passes all lane `ctest` / `unittest` suites.
2. **CLI / Registry Wiring**:
   - Reachable through the real user-facing entry point (CLI subcommand/flag, HTTP server route, or runtime/kernel registry).
   - Code that builds and passes unit tests but is not wired into the live execution path MUST be tagged `unwired` in `tools/state_ledger.py` and cannot be counted as feature-complete.
3. **Preflight / Micro-Model Verification**:
   - Exercised end-to-end by a deterministic CPU preflight, mock-KFD test, or synthetic micro-model replay (e.g., `campaign_preflight.py`, `vj_fast_gate.sh`, or `vj_ir_run`) proving the wired path actually executes.
4. **Hygiene & Rig Readiness**:
   - `bash tools/privacy_audit.sh` exits with `rc=0`.
   - Any remaining GPU verification is either registered in `ops/rig_jobs/` or explicitly excluded via `blocked:hw` / `blocked:win` in `tools/state_ledger.py`.

---

## 4. Evidence-Gated Subagent Protocol

GPU rig time is the primary bottleneck. Diagnostic and performance subagents must pass an **evidence gate** before requesting or queuing any GPU rig run:

1. **Exact `file:line` Quotes**:
   - Cite exact source lines or log excerpts demonstrating the suspected bug, bottleneck, or dispatch path. Memory-only summaries or unverified assumptions are rejected.
2. **Falsifiable Prediction**:
   - State a concrete, quantitative prediction before running (e.g., *"With fix X, step Y will drop page faults from N to 0 and match CPU reference within 1e-5; if it still faults at address Z, the hypothesis is falsified"*).
3. **CPU / Micro-Model Check First**:
   - Validate shape math, wiring, flag parsing, and control flow locally on CPU / mock-KFD / micro-model first. Never use the GPU rig to debug CLI parsing, missing wiring, or trivial logic errors.
4. **Log Refuted Hypotheses**:
   - Whenever an experiment falsifies a hypothesis, record it in `docs/plan/STATUS.md` under **Refuted Hypotheses** (and `tools/state_ledger.py`) so future agents and post-compaction sessions never re-run dead ends.
