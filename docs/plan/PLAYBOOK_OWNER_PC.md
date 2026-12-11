<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Owner playbook: continue the sprint on your own PC (Threadripper + MI50 rig)

> Historical owner playbook for `sprint/v0.2-base`, written before that sprint's first rig contact. See [project status](STATUS.md) for the recorded rig results and [rig policy](../RIG_POLICY.md) for current hardware limits.

## 1. Get the code

```bash
git clone https://github.com/VelaguezSzpiech/vegajet.git && cd vegajet     # or: cd <checkout> && git fetch
git switch sprint/v0.2-base && git pull --ff-only
git log --oneline -1                                                       # compare with the head named in STATUS.md
```

Open pull requests that are not in the branch:

| PR | Content | Action |
|---|---|---|
| #9 (draft) | VJ-207 AutoCut measured q(p) curves, contract rev 3 proposal | Review the header change, then merge with `--merge` |
| #10 (draft) | VJ-209 `WeightsView` biases + activation clamp (gpt-oss cold path), contract rev 3 proposal | Review, merge, then wire `FfnOptions` into the PR #8 OffloadBackend adapter |

## 2. CPU gate (same as the VM; about 10 minutes on a Threadripper)

```bash
cmake -S . -B build-cpu -G Ninja -DVEGAJET_CPU_ONLY=ON
cmake --build build-cpu -j"$(nproc)"
cmake --build build-cpu --target lint            # clang-format-18 / clang-tidy-18 must be on PATH
ctest --test-dir build-cpu -j"$(nproc)"          # expected: 100 %, 2 skips (vegajet_layer_test, vj300_links_pcie)
bash tools/privacy_audit.sh; echo rc=$?          # must print rc=0; never pipe it to read the verdict
python3 tools/ci_regression.py --cpu-only --jobs "$(nproc)" --report ci-report.json   # same as GitHub "CPU checks"
```

The last command runs the `-O3 -Werror` and ASan/UBSan builds that GitHub runs. The plain build does not catch
those warnings, so run it before every push.

## 3. GPU run (the one script that needs the rig)

```bash
sudo mkdir -p /var/lock/vegajet /data/vegajet && sudo chown "$USER" /var/lock/vegajet /data/vegajet   # once
export VEGAJET_MODEL_PATH=<Ornith model file>  VEGAJET_ROCM_PATH=<TheRock 7.12 prefix>
tmux new -s rig "bash ops/rig_jobs/MANUAL_RUN.sh 2>&1 | tee /data/vegajet/manual_run.log"
```

- The script refuses to start without `/var/lock/vegajet` or when another program holds `/dev/kfd`.
- It stops at the first failure and writes only under `/data/vegajet`.
- Every id has a GPU step or a `skip` line with the reason. `SUMMARY.txt` lists them.
- Result: `/data/vegajet/rig-results.tgz` (weights excluded). Each failed step becomes a fix task.
- Per-id job specs are in `ops/rig_jobs/VJ-*.sh` (pass criteria in the comments).

Order that gives the most information first: J0 build → J1 goldens/logits (VJ-105, 203) → J2 TP matrix →
J5/J5a IR binding (VJ-204) → VJ-201 pack verify → VJ-107 AQL soak → VJ-400 loader bandwidth → the rest.

## 4. Gate nights and tags

`docs/release/GATES.md` lists every row of each gate with its command. `ops/rig_jobs/GATE_NIGHT.sh A|B|C|rc`
runs the CPU rows (gate A needs about 36 minutes for `ci-cpu` on the VM; use `timeout 3600`). Rig rows come from
`MANUAL_RUN.sh`. Draft release notes: [v0.2.0](../release/NOTES_v0.2.0.md), [v0.3.0](../release/NOTES_v0.3.0.md), [v1.0-rc](../release/NOTES_v1.0-rc.md)
(`v0.1.3` is the last entry of `release/ALPHA_NOTES.md`, which keeps VJ-111's own naming).
Tags are cut by the integrator session after the gate evidence passes (`git tag -a vX.Y.Z`, or `-s` when a signing
key is configured); the owner decision of 2026-12-01 gives the agents that autonomy (`docs/NEEDS_DECISION.md`
DEC-004/DEC-009). A lane never tags.

## 5. Decisions only you can make

The full list is in `docs/plan/STATUS.md` → "Known issues for the owner". In short:

1. Narrow flag-gated edits to frozen `models/ornith/ornith_gpu.cpp` (AutoCut route mask for VJ-206 `serve`,
   full-layer trace hook for VJ-204, hidden-state draft hook for VJ-302/303). Update `tools/oracle_freeze.sha256`
   in the same commit (`docs/plan/ORNITH_ORACLE.md`).
2. PR #9 and PR #10 contract changes.
3. CI: turn `continue-on-error` off for `build-gfx906/908` once TheRock builds pass; glibc floor 2.35 or 2.38.
4. Hardware-only ids: VJ-301 (XGMI bridge), VJ-307 (MI100), VJ-312 (gfx900), VJ-310 (Radeon VII on Windows),
   VJ-401 (RoCE NICs), VJ-402 / VJ-311 (second node).
5. VJ-102 hygiene: `docs/HYGIENE_OWNER_CHECKLIST.md`.

## 6. How the sprint was run (to continue with agents)

- One integration branch (`sprint/v0.2-base`); one worktree + one branch per task (`p/<id>`); no pushes to `main`.
- Lane rules for every agent: `docs/plan/LANE_RULES.md` (owned files, `cmake/lanes/<lane>.cmake`, privacy rules,
  `Agent: <name>` trailer, GPU work only as `ops/rig_jobs/<id>.sh` + a `MANUAL_RUN.sh` step or skip).
- Merge rule: merge a green lane at once; after each merge run the gate in section 2 (including `ci_regression`
  opt stage), then push. Conflicting lanes are rebased by the lane, not resolved in the integration tree.
- Contract changes (`include/vegajet/*`) go to a draft PR with the proposal as commit 1 and the code that uses it
  stacked as commit 2.
- Orchestration background: `docs/ORCHESTRATION_PLAYBOOK.md`, `docs/archive/masterplan/`, `docs/CONDUCTOR_PROMPT.md`,
  `docs/WORKER_PROMPT.md`. See the [sprint technical plans](TECHNICAL_IMPLEMENTATION.md) and the [current repository map](../../REPO_MAP.md).

## 7. Lessons from the CPU VM (avoid repeating them)

- The local `ctest` gate is not enough: GitHub `CPU checks` builds with `-O3 -Werror` and ASan/UBSan, and GCC 13
  reports warnings there (`-Warray-bounds`, `-Wmismatched-new-delete`, missing `<algorithm>`) that the plain build
  does not. Run `ci_regression.py` before you push.
- Timing tests must not depend on wall-clock time or on a fast runner: measure CPU time, gate mocks with latches,
  count events before the send that can complete the run.
- Error codes: when you add `VJ-E` codes to `docs/errors.json`, also add them to `docs/ERRORS.md` and
  `docs/TROUBLESHOOTING.md`, then run `python3 tools/gen_error_catalog.py --check`.
