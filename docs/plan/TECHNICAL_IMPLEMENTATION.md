# VegaJet technical implementation — index

> Historical index for the `sprint/v0.2-base` campaign. For current work, start with [AGENTS.md](../../AGENTS.md) and [project status](STATUS.md).

This was the entry point for implementing `docs/archive/masterplan/03_ROADMAP_v3_SPRINT.md`
(task list: `backlog/ISSUES_v3_SPRINT.csv`, fleet procedure: `docs/archive/masterplan/04_HARNESS_RUNBOOK.md`).
Every task id has one primary technical document. Each document gives: current state in code,
target design, exact files and interfaces, PR-sized steps (<= 600 lines), CPU tests vs rig tests
with commands, the iteration loop, and risks. What is already implemented on this branch is in
`docs/plan/STATUS.md`.

## Documents

| Document | Scope |
|---|---|
| [TECH_PHASE_A_INFRA.md](../archive/plan/TECH_PHASE_A_INFRA.md) | VJ-101, 102 (part), 105, 106, 107, 108, 109, 110 (part), 111 |
| [TECH_PLANNER_AUTOCUT_CORE.md](../archive/plan/TECH_PLANNER_AUTOCUT_CORE.md) | VJ-100, 200, 201 (planner/cache side), 207, 209 (planner side) |
| [TECH_UNIVERSAL_IR.md](../archive/plan/TECH_UNIVERSAL_IR.md) | VJ-204, 205 (critical path), 208, 209, 201 (serve wiring), 110 |
| [TECH_EVAL_API.md](../archive/plan/TECH_EVAL_API.md) | VJ-202, 203, 206, 221 |
| [TECH_HARDWARE.md](../archive/plan/TECH_HARDWARE.md) | VJ-210, 211, 212, 213, 300, 301, 307, 312 |
| [TECH_ADVISOR_QOL.md](../archive/plan/TECH_ADVISOR_QOL.md) | VJ-214, 217, 218, 219, 220 |
| [TECH_UI_WINDOWS_DOCKING.md](../archive/plan/TECH_UI_WINDOWS_DOCKING.md) | VJ-215, 216, 222 |
| `TECH_PHASE_C.md` | VJ-302, 303, 304, 305, 306, 308, 309, 310, 311, 313 |
| [TECH_PHASE_D.md](../archive/plan/TECH_PHASE_D.md) | VJ-400, 401, 402, 403, 404, plus owner steps VJ-102, 103, 104 |
| `../CONTRACTS.md` + `include/vegajet/*.hpp` | Frozen lane interfaces (VJ-100); change only by `contract` PR |

## Fastest integration order (from the dependency graph)

1. **Owner, Day 1:** review `docs/CONTRACTS.md` + `include/vegajet/` (VJ-104). Merge this branch
   into `main` as a sequence of PRs (one per lane merge commit) or as one squash, after the rig checks below.
2. **Rig, night 1:** `tools/golden_capture.py` (VJ-105) to fill `rig-results/golden/<date>/`.
   All later parity/perf checks compare to these files.
3. **Critical path:** VJ-204 → VJ-205 → VJ-209. Start from `ir/` (graph, validator, CPU interpreter,
   replay harness are in place). Next step: capture Ornith layer activations from the frozen oracle
   with the dump format in [TECH_UNIVERSAL_IR.md](../archive/plan/TECH_UNIVERSAL_IR.md) ("Done in branch" section), then replay layer by
   layer with `vj_ir_replay` until the first mismatching tensor is gone.
4. **With slack, in parallel:** AutoPack serve wiring (VJ-201, `.vjpack` cache is done), cold-expert
   KFD/SDMA adapter (VJ-208, CPU kernels are done), gfx906 profiles in serve/plan (VJ-210),
   USERPTR (VJ-211), packaging builds (VJ-217), UI/advisor routes (VJ-215/214).
5. **Phase C/D:** only when no A/B task is ready (rule 12 of the roadmap).

## The iteration loop (all lanes)

- **CPU first:** every lane registers its tests in `cmake/lanes/<lane>.cmake`; the top-level
  `CMakeLists.txt` includes them. Fast loop:
  `cmake --preset cpu-release && cmake --build --preset cpu-release --target <lane targets> && ctest --preset cpu-release -R '^<lane>'`.
  Most new code is in small static libraries (`vj_planner`, `vj_ir`, `vj_suffix`, ...) that do not link
  `vegajet_core`, so one lane builds in seconds.
- **Rig second:** only bit-exact parity, perf, spill, ECC and soak need the GPU. Run them through
  `tools/rig_queue.sh --cards 1 --label <id> -- <cmd>` and compare with `tools/golden_compare.py`.
- **Debug a parity break:** dump tensors from the oracle and the new path, run `vj_ir_replay`,
  bisect by layer and then by op; tolerance rules are in [TECH_UNIVERSAL_IR.md](../archive/plan/TECH_UNIVERSAL_IR.md).
- **Full CPU gate before a PR:** `cmake -S . -B build-cpu -G Ninja -DVEGAJET_CPU_ONLY=ON && cmake --build build-cpu && ctest --test-dir build-cpu`.

## Known gate issue

`tools/privacy_audit.sh` scans the full git history (`git log --all -p`). It fails on old commits that
are already on `origin/main` (PCI addresses, model paths). The working-tree scan of this branch is
clean. The owner must decide: rewrite history, or limit the history scan to commits after a baseline.
