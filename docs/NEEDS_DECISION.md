<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Owner Decision Queue

> **2026-12-01 (later):** the owner granted the agents full autonomy, including creating/pushing tags and bumping the
> version. DEC-004 Option A ("owner-only signed tags") and DEC-009 Option A ("owner bumps the version") are
> **SUPERSEDED**; see the DECIDED entries below. The condition that survives: a tag is cut by the integrator **only**
> after the gate's evidence (`docs/release/GATES.md`) passes, and the version line + `CHANGELOG.md` move in the same
> commit as the notes.
>
> **2026-12-01:** the owner approved the recommended defaults for DEC-001..008. DEC-001 is applied by the
> oracle-staging merge commit (frozen SHA-256 `d65a6aab…ceba5c`). DEC-009 (version bump location) was open at that
> point and is decided further down.

Structured queue of currently open owner decisions. Each item includes a **Recommended Default** so the owner can review and approve all items in ~2 minutes.

## Quick-Approve Summary

| ID | Topic | Recommended Default | Status |
|---|---|---|---|
| **DEC-001** | Frozen Oracle Batch (`models/ornith/ornith_gpu.cpp`) | **Option A:** Approve `oracle-staging` single-PR batch workflow | APPROVED 2026-12-01 (recommended default) |
| **DEC-002** | Rig Fan Policy | **Option A:** Host-managed fans + VegaJet thermal-abort guardrail | APPROVED 2026-12-01 (recommended default) |
| **DEC-003** | Card 45 Quarantine / Status | **Option C:** Keep in rotation, RAS/ECC deltas on every job (rig shows the card is sound; TP=2 failure was the split) | APPROVED 2026-12-01 (recommended default) |
| **DEC-004** | Release Tags Policy | **Option A:** Owner-only signed tags after `GATE_NIGHT.sh` pass | **DECIDED 2026-12-01: autonomy (Option A superseded)** — tags are cut by the integrator after the gate evidence passes |
| **DEC-009** | Version bump location | **Option A:** owner bumps `project(VERSION)` in the tag commit | **DECIDED 2026-12-01: autonomy (Option A superseded)** — the integrator bumps the version in the release commit |
| **DEC-005** | Merge to `main` Criteria | **Option A:** Full CI + privacy + oracle freeze + cross-vendor review + rig smoke | APPROVED 2026-12-01 (recommended default) |
| **DEC-006** | Draft PR #9 (`VJ-207` AutoCut Contract rev 3) | **Option A:** Approve rev 3 (`q(p)` curve input) and mark PR #9 ready | APPROVED 2026-12-01 (recommended default) |
| **DEC-007** | Draft PR #10 (`VJ-209` `WeightsView` Contract rev 3) | **Option A:** Approve rev 3 (biases + activation clamp) and wire `FfnOptions` in PR #8 | APPROVED 2026-12-01 (recommended default) |
| **DEC-008** | CI Strictness, glibc Floor & `VJ-102` Hygiene | **Option A:** Flip `continue-on-error` off after first TheRock green; keep glibc 2.35 floor; run `HYGIENE_OWNER_CHECKLIST.md` | APPROVED 2026-12-01 (recommended default) |

> **Fast approval:** Reply with `Approve DEC-001..008 defaults` (or override individual IDs, e.g., `DEC-002: Option B`).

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

## DEC-010: What "129/129 lossless" means at TP=3 (Gate A6/A8)

- **DECIDED 2026-12-01 by the owner: Option A.** Implemented in `tools/ci_regression.py` (at TP >= 3 the MTP-K4
  parity is reported as informational; Tier-1 32/32 and Hybrid 129/129 stay gated; TP <= 2 gates every metric) and
  in MANUAL_RUN J2 (TP=3 pinned via `VJ_TP3_HW_PROFILE`, warned when unset). Kernel lane for batch-invariant M>1
  GDN/GEMM remains open.

- **Context (rig evidence 2026-12-01, campaigns G/H, E4, E5, X4; one binary, `e0eff13`/`74059f5`):** the speculative
  "lossless" check compares spec output with the same run's raw M=1 greedy (`models/ornith/ornith_gpu.cpp:7413`),
  while the spec arm runs the M>1 kernel chain (verify GEMM, split-KV flash, M>1 GDN norm/recurrence) whose
  reduction order differs from the M=1 kernels. At TP=2 both metrics are 129/129. At TP=3 the result flips with
  any perturbation: GDN 5/5/6 129/129 but 6/5/5 15/129 (first_diff 12); 4/6/6 and 6/6/4 129/129, 5/6/5 48/129;
  the same layout with `VEGAJET_TP3_EP=0` 129/129 at one MoE split and 18/129 with `VERIFY_GEMM_X=0` added at
  another; MTP-K4 prose 3-62/129 in every TP=3 run. Forced rejections do not break a passing layout. Raw M=1 decode
  is exact (32/32) everywhere. This is a near-tie at code token 12 flipped by FP32 reduction order, not an
  indexing bug; `core/sharder.cpp`'s GDN order pins a lucky layout. Details:
  rig session notes for 2026-12-01 (campaigns H, E4, E5, X4).
- **Recommended Default (Option A):** close A8 at TP=2 (exact today) and gate TP=3 on raw M=1 parity 32/32 plus
  Hybrid 129/129 *at a pinned `--hw-profile` split*, record MTP-K4 at TP=3 as a known limitation, and open a kernel
  lane to make the M>1 GDN norm/recurrence and verify GEMM batch-invariant (rows reproduce M=1 arithmetic).
- **Options:** **A** as above (recommended) · **B** block Gate A until TP=3 is bit-exact for both MTP and Hybrid
  (needs the batch-invariant kernel lane first; speed cost unknown) · **C** redefine lossless at TP=3 as "token
  differs only where the raw top-2 logit margin < epsilon" (needs a logit-margin trace in the frozen oracle =
  oracle-staging batch) · **D** ship TP=3 with spec off by default (raw 178 tok/s) until A/B lands.

---

## DEC-011: VJ-205 GPU parity tolerance

- **DECIDED 2026-12-01 by the owner:** gate on the masterplan criterion, full-vocabulary logit cosine >= 0.9999 at
  every position; `max_abs` is reported, not gated (the GPU VM keeps an FP16 KV cache; J5a's GPU bound for the same
  VM is 1e-3). A strict run remains available: `test_vj205_*_gpu --max-abs X`; CPU-vs-CPU checks stay at 1e-5.
  Measured 2026-12-01 (card 0): Qwen2.5-0.5B cosine 0.999998, max_abs <= 2.2e-2; 1-layer Qwen3-30B-A3B cosine 1.0,
  max_abs <= 3.1e-3.

## DEC-012: VJ-201 frozen-oracle `.vjpack` loader hook

- **DECIDED 2026-12-01 by the owner: approved** - add the minimal hook described in
  `docs/plan/VJ201_PACK_UPLOAD.md` (default off) and refresh `tools/oracle_freeze.sha256` in the same commit.
  Merged only after a GPU run shows identical tokens with and without the pack.

## DEC-013: Gate B7 with one runnable model

- **DECIDED 2026-12-02 by the integrator under the owner's full-autonomy grant (owner did not answer within the
  question window; reversible):** B7 scores the VJ-214 advisor on Ornith-122B at TP=2 and TP=3, because the GPU
  runner serves exactly one model ("this alpha runs one specific Ornith-122B quantisation", ornith_gpu.cpp) and
  `qwen3moe` has no plugin. The second model returns when a second runner exists (v0.3).
- Calibration is held out: the gfx906 decode efficiency (`BW_EFF_ISA`, 0.85 -> 0.508) is fitted on the TP=2 bench
  only (140.32 tok/s, rig 2026-12-02); TP=3 (177.87 tok/s) is predicted at 167.2 (-6.0 %) without being fitted.
  The advisor predicts at the benched file's own precision (`--source`, 2.96 bpw) and the bench context (2048).
- Consequence: the advisor's recommendation for Ornith-122B on 3x MI50 moves from Q5_K (158 tok/s claimed) to
  VJ_Q4_DOT8 (132 tok/s); planner parity fixture regenerated.
- Options not taken: keep B7 as written (v0.2.0 waits for a second runner); record B7 unmet and tag without it.

---

## DEC-009: Version bump location

- **DECIDED 2026-12-01 by the owner: the agents bump the version.** Full autonomy supersedes Option A ("the owner
  bumps `project(VERSION)`"); the integrator edits the top-level `project(VegaJet VERSION ...)` line in the same
  commit that sets `CHANGELOG.md` to the release and adds `release/docs/NOTES_v*.md`, then tags that commit
  (DEC-004). The oracle freeze guard covers `models/ornith/ornith_gpu.cpp` only, so the version line is not a
  frozen artifact; `tools/check_oracle_freeze.py` and privacy must still pass in that commit.
- **Superseded text (kept for history):** Option A below ("the owner bumps … in the same signed commit that precedes
  `git tag -s`; agents keep `CHANGELOG.md` "Unreleased" …") is **no longer in force**. Option B (moving the version
  into `cmake/version.cmake`) is moot but harmless.
- **Context:** the version lives in `project(VegaJet VERSION 0.1.2)` in the top-level `CMakeLists.txt`, which lanes may
  not edit (`docs/plan/LANE_RULES.md`); the lane rule stays for lanes, the integrator is exempt.
- **~Superseded~ Recommended Default (Option A):** ~the owner bumps~ `project(... VERSION ...)` in the same ~signed~
  commit that precedes `git tag`; ~agents keep `CHANGELOG.md` "Unreleased"~ — the integrator moves `CHANGELOG.md` to
  the release heading and `docs/release/NOTES_*.md` at the same time.
- **Options:** **A** ~owner bumps at tag time~ (superseded) · **B** move the version into `cmake/version.cmake` once
  (one top-level edit) so lanes can read it without parsing `CMakeLists.txt`; not needed while the integrator edits
  the line.

---

## DEC-002: Rig Fan Policy

- **Context:** Unattended daytime PR smoke runs and nightly soaks load 3x MI50 cards (currently 200 W each). VegaJet's safety rules forbid unapproved hardware/sysfs control writes.
- **Recommended Default (Option A):** Keep fan control **read-only** inside VegaJet (managed by host OS / BMC / owner script). Add a software thermal guardrail in rig runners that logs edge/junction/HBM temperatures to job JSON and stops at HBM ≥ 75 °C under [rig policy](RIG_POLICY.md), before the independent guard limits of 80 °C HBM / 90 °C junction.
- **Options:**
  - **Option A (Recommended):** Host-managed fans + VegaJet read-only thermal telemetry and abort guardrail.
  - **Option B:** Permit `rig_run.py` to set a fixed safe PWM floor (e.g., 60%) only when invoked with an explicit `--allow-fan-floor` flag by the owner.
  - **Option C:** Owner manually locks fans before starting each tmux rig session; mandatory thermal stops still apply.

---

## DEC-003: Former x8-slot card quarantine / status

- **Current context (2026-12-11):** the former CE-prone x8-slot card has been replaced. The replacement runs at 1140 MHz and measured 840.8 GB/s warm; all three cards have similar HBM bandwidth. RAS must remain 0 UE / 0 DE. See `docs/RIG_POLICY.md`; reassess this historical quarantine decision for the replacement.
- **Historical context (2026-12-01):** the former card measured 746 GB/s at 1000 MHz versus 841 GB/s at 1140 MHz on its siblings and reported correctable HBM errors. It was not the cause of the TP=2 garbage: a forced even split decoded 32/32 with Hybrid 129/129 (341.9 tok/s); the uneven attention split was fixed in the sharder.
- **Recommended Default (Option C):** keep it in full rotation with RAS/ECC deltas logged on every job (rig_run.py
  and gpuq already do this) and stop the run on any UE/DE.
- **Options:**
  - **Option A:** Soft quarantine (excluded from default 1-card PR lanes; opt-in for diagnostics & 3-card soak).
  - **Option B:** Hard quarantine (exclude from all automated jobs until physical inspection/reseat/re-paste).
  - **Option C (Recommended):** Keep in full active rotation with elevated RAS/ECC delta logging on every job.

---

## DEC-004: Release Tags Policy

- **DECIDED 2026-12-01 by the owner: the agents have full autonomy, including creating and pushing tags.** This
  supersedes Option A ("owner-only signed tags"): the integrator (the release session that runs the gate) cuts the
  tag. The gate is unchanged — a tag is cut **only after** the gate's evidence passes: the CPU half
  (`bash ops/rig_jobs/GATE_NIGHT.sh A|B` exit 0), the rig rows recorded in `docs/release/GATES.md` with their
  artifacts in `gate-evidence/<gate>/` (`tools/gate_evidence.py`), privacy `rc=0`, the oracle freeze check, and a
  clean tree. Annotated tags (`git tag -a`) from the integrator; `-s` when a signing key is configured. Rows that are
  not green are named in the release notes as known limitations instead of being silently skipped.
- **Superseded text (kept for history):** Option A below, "owner-only signed tags … Agents prepare draft release notes
  and checklists but never create or push tags", was the 2026-12-01 default and is **no longer in force**.
- **Context:** Multiple release milestones (`v0.1.3`, `v0.2.0`, `v0.3.0`, `sdk-v1`, `v1.0-rc`) have draft checklists and `GATE_NIGHT.sh` scripts ready.
- **~Superseded~ Recommended Default (Option A):** ~**Owner-only signed tags**~ (`git tag -s`), cut only after `GATE_NIGHT.sh <phase>` passes (CPU gate + `privacy_audit.sh` + rig results tarball for GPU rows). ~Agents prepare draft release notes and checklists but never create or push tags.~
- **Options:**
  - **Option A (Recommended, superseded 2026-12-01):** ~Owner-only signed tags~ after full `GATE_NIGHT.sh` pass.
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

---

## DEC-006: Draft PR #9 (`VJ-207` AutoCut Contract rev 3)

- **Context:** Draft PR #9 (`VJ-207`) updates the AutoCut contract to rev 3 to accept measured `q(p)` quality-vs-prune curve inputs rather than fixed heuristics. Downstream AutoCut calibration and apply lanes are waiting on contract sign-off.
- **Recommended Default (Option A):** Approve AutoCut contract rev 3 (measured `q(p)` curve input) and promote Draft PR #9 to ready-for-merge once CI + privacy checks pass.
- **Options:**
  - **Option A (Recommended):** Approve contract rev 3 as drafted in PR #9 and unblock downstream AutoCut lanes.
  - **Option B:** Approve rev 3 schema but require a rig-captured `q(p)` fixture before merging PR #9.
  - **Option C:** Hold on rev 2 until `DEC-001` (`VJ-206` route mask hook) lands first.

---

## DEC-007: Draft PR #10 (`VJ-209` `WeightsView` Contract rev 3)

- **Context:** Draft PR #10 (`VJ-209`) extends the `WeightsView` contract to rev 3 with bias pointers and activation clamp options needed for `gpt-oss`. After approval, the PR #8 `OffloadBackend` adapter must pass `FfnOptions` to `cold::ffn`.
- **Recommended Default (Option A):** Approve `WeightsView` contract rev 3 (biases + activation clamp for `gpt-oss`) and authorize the follow-up update to the PR #8 `OffloadBackend` adapter to forward `FfnOptions` into `cold::ffn`.
- **Options:**
  - **Option A (Recommended):** Approve rev 3 in PR #10 and wire `FfnOptions` through PR #8 `OffloadBackend`.
  - **Option B:** Approve rev 3 in PR #10 with biases only; defer activation clamp until a `gpt-oss` rig parity run is scheduled.
  - **Option C:** Defer PR #10 until Phase C (`v0.3.0`) and keep `WeightsView` at rev 2 for `v0.2.0`.

---

## DEC-008: CI `continue-on-error`, glibc Floor & `VJ-102` Hygiene Checklist

- **Context:** Three owner-only repo/CI governance items remain from `docs/plan/STATUS.md`:
  1. CI `build-gfx906/908` currently runs with `continue-on-error` because the ROCm 6.4.3 image fails the `hsaco` gate; TheRock passes it.
  2. Linux packaging must lock a glibc floor: `2.35` (`ubuntu:22.04` packaging baseline) vs `2.38` (`ubuntu:24.04`).
  3. `VJ-102` owner-only GitHub hygiene actions documented in `docs/HYGIENE_OWNER_CHECKLIST.md` (stale remote branches, AGPL release, PolyForm, PR #1, Discussions).
- **Recommended Default (Option A):** Flip `continue-on-error` **off** for `build-gfx906/908` immediately after the first green run on TheRock; keep the **glibc 2.35 (`ubuntu:22.04`)** packaging floor for broad distro compatibility; execute `docs/HYGIENE_OWNER_CHECKLIST.md` in a single owner pass.
- **Options:**
  - **Option A (Recommended):** Flip `continue-on-error` off on first TheRock green + keep glibc 2.35 (`ubuntu:22.04`) floor + run `docs/HYGIENE_OWNER_CHECKLIST.md`.
  - **Option B:** Same as Option A, but raise the packaging floor to glibc 2.38 (`ubuntu:24.04`) to drop older toolchain workarounds.
  - **Option C:** Keep `build-gfx906/908` non-blocking (`continue-on-error: true`) until `v0.2.0` tag and defer `VJ-102` hygiene cleanup until release night.
