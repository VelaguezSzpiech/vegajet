<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Owner Decision Queue

Structured queue of currently open owner decisions. Each item includes a **Recommended Default** so the owner can review and approve all items in ~2 minutes.

## Quick-Approve Summary

| ID | Topic | Recommended Default | Status |
|---|---|---|---|
| **DEC-001** | Frozen Oracle Batch (`models/ornith/ornith_gpu.cpp`) | **Option A:** Approve `oracle-staging` single-PR batch workflow | OPEN |
| **DEC-002** | Rig Fan Policy | **Option A:** Host-managed fans + VegaJet thermal-abort guardrail | OPEN |
| **DEC-003** | Card 45 Quarantine / Status | **Option A:** Soft quarantine (exclude from 1-card PR lanes; opt-in diagnostics) | OPEN |
| **DEC-004** | Release Tags Policy | **Option A:** Owner-only signed tags after `GATE_NIGHT.sh` pass | OPEN |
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

## DEC-002: Rig Fan Policy

- **Context:** Unattended daytime PR smoke runs and nightly soaks load 3x MI50 cards (150 W caps). VegaJet's safety rules forbid unapproved hardware/sysfs control writes.
- **Recommended Default (Option A):** Keep fan control **read-only** inside VegaJet (managed by host OS / BMC / owner script). Add a software thermal guardrail in rig runners that logs edge/junction/HBM temperatures to job JSON and aborts cleanly if HBM > 85 C or junction > 95 C.
- **Options:**
  - **Option A (Recommended):** Host-managed fans + VegaJet read-only thermal telemetry and abort guardrail.
  - **Option B:** Permit `rig_run.py` to set a fixed safe PWM floor (e.g., 60%) only when invoked with an explicit `--allow-fan-floor` flag by the owner.
  - **Option C:** Owner manually locks fans before starting each tmux rig session; no automated thermal abort.

---

## DEC-003: Card 45 Quarantine / Status

- **Context:** Card 45 has exhibited anomalous behavior / lower measured streaming bandwidth compared to sibling cards and requires a clear scheduling disposition so daytime PR smoke lanes do not suffer spurious failures.
- **Recommended Default (Option A):** **Soft quarantine** — exclude Card 45 from default daytime 1-card PR smoke lanes, while keeping it available via explicit opt-in (`--include-quarantined`) for targeted diagnostics and 3-card whole-rig qualification until a dedicated soak + RAS/ECC check clears it.
- **Options:**
  - **Option A (Recommended):** Soft quarantine (excluded from default 1-card PR lanes; opt-in for diagnostics & 3-card soak).
  - **Option B:** Hard quarantine (exclude from all automated jobs until physical inspection/reseat/re-paste).
  - **Option C:** Keep in full active rotation with elevated RAS/ECC delta logging on every job.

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
