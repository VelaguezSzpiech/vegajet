<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Owner Decision Queue

Structured queue of currently open owner decisions. Each item includes a **Recommended Default** so the owner can review and approve all items in ~2 minutes.

## Quick-Approve Summary

| ID | Topic | Recommended Default | Status |
|---|---|---|---|
| **DEC-001** | Frozen Oracle Batch (`models/ornith/ornith_gpu.cpp`) | **Option A:** Approve `oracle-staging` single-PR batch workflow | OPEN |
| **DEC-002** | Rig Fan Policy | **Option A:** Host-managed fans + VegaJet thermal-abort guardrail | OPEN |
| **DEC-003** | Card 45 Quarantine / Status | **Option C:** Keep in rotation, RAS/ECC deltas on every job (rig shows the card is sound; TP=2 failure was the split) | OPEN |
| **DEC-004** | Release Tags Policy | **Option A:** Owner-only signed tags after `GATE_NIGHT.sh` pass | OPEN |
| **DEC-006** | Version bump location | **Option A:** owner bumps `project(VERSION)` in the tag commit | OPEN |
| **DEC-005** | Merge to `main` Criteria | **Option A:** Full CI + privacy + oracle freeze + cross-vendor review + rig smoke | OPEN |

> **Fast approval:** Reply with `Approve DEC-001..005 defaults` (or override individual IDs, e.g., `DEC-002: Option B`).

---

## DEC-001: Frozen Oracle Batch (`models/ornith/ornith_gpu.cpp`)

- **Context:** Six narrow edits are currently blocked by the VJ-110 oracle freeze (`tools/oracle_freeze.sha256`):
  1. J1 page-fault fix at `models/ornith/ornith_gpu.cpp:4817`
  2. Golden-capture hardcode cleanup
  3. `VJ-206`: AutoCut route mask (`VJ_AUTOCUT_P`, default off)
  4. `VJ-302`: Suffix speculation `n_draft` branch (`--spec suffix`, default off)
  5. `VJ-303`: SlimSpec hidden-state draft hook (`--spec slimspec`, default off)
  6. `VJ-204`: Full-layer trace hook (default off)
- **Recommended Default (Option A):** Approve the `oracle-staging` batched PR workflow (see `docs/DECISION_POLICY.md` §2). Agents stage all 6 narrow, default-off/bugfix edits on `oracle-staging` without touching `sprint/v0.2-base` or breaking `check_oracle_freeze.py`; owner reviews one consolidated diff, verifies parity, and refreshes `tools/oracle_freeze.sha256` once on merge.
- **Options:**
  - **Option A (Recommended):** Single batched PR from `oracle-staging` with all 6 edits and one owner checksum refresh.
  - **Option B:** Two PRs — Batch 1 for bugfixes (J1 `:4817` + golden hardcodes), Batch 2 for the 4 feature hooks.
  - **Option C:** Keep `models/ornith/ornith_gpu.cpp` strictly frozen; defer all 4 hooks until the schema-2 IR GPU executor replaces the legacy path.

---

## DEC-006: Version bump location

- **Context:** the version lives in `project(VegaJet VERSION 0.1.2)` in the top-level `CMakeLists.txt`, which agents may
  not edit (lane rule), so agents cannot bump the version for a release.
- **Recommended Default (Option A):** the owner bumps `project(... VERSION ...)` in the same signed commit that precedes
  `git tag -s`; agents keep `CHANGELOG.md` "Unreleased" and `docs/release/NOTES_*.md` ready.
- **Options:** **A** owner bumps at tag time (recommended) · **B** move the version into `cmake/version.cmake` once
  (one owner-approved top-level edit) so agents can bump it.

---

## DEC-002: Rig Fan Policy

- **Context:** Unattended daytime PR smoke runs and nightly soaks load 3x MI50 cards (150 W caps). VegaJet's safety rules forbid unapproved hardware/sysfs control writes.
- **Recommended Default (Option A):** Keep fan control **read-only** inside VegaJet (managed by host OS / BMC / owner script). Add a software thermal guardrail in rig runners that logs edge/junction/HBM temperatures to job JSON and aborts cleanly if HBM > 85 C or junction > 95 C.
- **Options:**
  - **Option A (Recommended):** Host-managed fans + VegaJet read-only thermal telemetry and abort guardrail.
  - **Option B:** Permit `rig_run.py` to set a fixed safe PWM floor (e.g., 60%) only when invoked with an explicit `--allow-fan-floor` flag by the owner.
  - **Option C:** Owner manually locks fans before starting each tmux rig session; no automated thermal abort.

---

## DEC-003: Card 45 Quarantine / Status

- **Context (corrected 2026-12-01 from rig evidence):** the card in slot 1 (index 1) measures 746 GB/s at 1000 MHz
  memory clock vs 841 GB/s at 1140 MHz on its siblings, and reports steady correctable HBM errors (UE/DE 0).
  It is **not** the cause of the TP=2 garbage seen on pairs that include it: with a forced even split the same pair
  decoded 32/32 with Hybrid 129/129 (341.9 tok/s); the failure was the uneven 15/17 attention split, fixed in the
  sharder. Its only measured cost is bandwidth.
- **Recommended Default (Option C):** keep it in full rotation with RAS/ECC deltas logged on every job (rig_run.py
  and gpuq already do this) and stop the run on any UE/DE.
- **Options:**
  - **Option A:** Soft quarantine (excluded from default 1-card PR lanes; opt-in for diagnostics & 3-card soak).
  - **Option B:** Hard quarantine (exclude from all automated jobs until physical inspection/reseat/re-paste).
  - **Option C (Recommended):** Keep in full active rotation with elevated RAS/ECC delta logging on every job.

---

## DEC-004: Release Tags Policy

- **Context:** Multiple release milestones (`v0.1.3`, `v0.2.0`, `v0.3.0`, `sdk-v1`, `v1.0-rc`) have draft checklists and `GATE_NIGHT.sh` scripts ready.
- **Recommended Default (Option A):** **Owner-only signed tags** (`git tag -s`), cut only after `GATE_NIGHT.sh <phase>` passes (CPU gate + `privacy_audit.sh` + rig results tarball for GPU rows). Agents prepare draft release notes and checklists but never create or push tags.
- **Options:**
  - **Option A (Recommended):** Owner-only signed tags after full `GATE_NIGHT.sh` pass.
  - **Option B:** Allow unsigned `-rc` pre-release tags on CPU + 1-card smoke green; owner-only signed tags for final semver releases.
  - **Option C:** Skip `v0.1.3` and cut `v0.2.0` as the next signed tag once Phase B gate passes.

---

## DEC-005: Merge to `main` Criteria

- **Context:** Development lands continuously on `sprint/v0.2-base` and lane branches. Clear criteria are needed before promoting changes to `main`.
- **Recommended Default (Option A):** Require all five gates before merging to `main`:
  1. CPU unit tests + `vj_fast_gate.sh` 100% green (`-Werror` clean).
  2. `bash tools/privacy_audit.sh` returns `rc=0`.
  3. `python3 -B tools/check_oracle_freeze.py` passes (or owner-approved `oracle-staging` batch).
  4. Cross-vendor review verdict posted (author vendor != reviewer vendor).
  5. Rig `gpu-smoke` + parity result attached for runtime/kernel changes.
  Owner holds final merge authority into `main`.
- **Options:**
  - **Option A (Recommended):** All 5 gates above + owner merge authority for `main`.
  - **Option B:** Same as Option A, except docs/tooling-only PRs (no runtime/kernel/contract files) may fast-track on CPU CI + privacy + 1 review.
  - **Option C:** Keep `main` frozen until Phase B gate (`v0.2.0`) and integrate everything on `sprint/v0.2-base` first.
