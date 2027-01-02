---
name: writing-plans
description: Use for a nontrivial multi-step implementation plan before code changes; specify exact files, interfaces, acceptance checks and recoverable milestones. Skip trivial edits.
license: MIT
---

# Writing plans — standalone omp

Write a plan that another model can execute without the original chat. Record decisions the implementer cannot safely infer: exact targets, interfaces, constraints and how success will be observed. Keep it shorter than the implementation it describes.

This skill does not install or invoke the full Superpowers workflow. Preserve native goal/todo/checkpoint handling. Do not create branches/worktrees, commit, change models or spawn agents merely because a plan exists.

## Scope before planning

1. Read the user's requirements and relevant repository instructions. Separate requested outcomes from assumptions/non-goals. Resolve facts with tools; ask only for a material ambiguity that blocks safe work.
2. Inspect the actual implementation and existing conventions. Use `find` for unknown behavior, LSP for code intelligence, and focused reads/text searches as appropriate. Do not guess filenames, signatures or dependencies.
3. Map the files to change and shared contracts before decomposing work. Reuse existing boundaries; do not turn a small fix into a new framework or repository reorganization.
4. Reuse the current native goal's acceptance criteria and checkpoint for implementation work. Planning-only requests stay in planning mode; do not start/resume autonomous execution without authorization.

## Plan shape

State these facts once, using real values rather than placeholders:

- **Outcome:** requested observable result and exact repo/CWD.
- **Constraints/non-goals:** user decisions, compatibility, dependencies, data/privacy boundaries and required approvals.
- **Acceptance:** every named requirement, with the command or observed scenario proving it and expected output/state.
- **Tasks:** independently testable deliverables with exact files and interfaces. Fold setup/docs into the deliverable they support rather than inventing scaffold-only tasks.
- **Recovery:** existing native goal and concrete checkpoint/plan location, completed evidence, blockers and next action.

For each task, include:

1. The behavior it delivers and acceptance items it owns.
2. Files/symbols to modify/create; important callers, inputs/outputs, types/signatures and dependencies on other tasks. Refresh line/hash anchors before actual edits.
3. The minimal implementation decision when existing contracts leave several choices. Include code only for an algorithm or exact value the implementer cannot infer.
4. The covering check, expected result and any necessary real-surface smoke verification. For a bug, preserve failing-before/passing-after evidence; choose permanent tests only for meaningful behavior/boundaries, not copies, wiring or source text.
5. A stop/approval boundary only when genuinely needed. Identify security, concurrency, migrations, money and destructive-operation risks for an independent review under existing policy.
Verify API contracts through actual calls and behavior, not exact `inspect.signature` strings, source snapshots, formatting, implementation wording or duplicated existing cases. Add a test only when it can catch a distinct consumer-visible failure.

One step means one checkable action. A task must be complete enough to deliver useful behavior, not a TODO or a file of placeholders. Keep the implementation focused; avoid duplicating the same code in several task descriptions.

## Self-review once

- Does every user acceptance item have an owner and observable check?
- Do shared names, signatures, types and exact values agree across tasks?
- Are file ownership, true dependencies and possible independent slices clear?
- Have you covered the plausible consumer-visible boundary failures, rather than padding tests with incidental assertions?
- Does any step decide nothing, ask the implementer to guess a key contract, or prescribe unnecessary boilerplate?
- Can a fresh model recover the next action from the plan and checkpoint without "as above" references?

Fix gaps directly; do not start an endless plan-review loop.

## Save and execute using native omp

Prefer the active native plan/checkpoint location or the repository's established plan convention. Use a new session-local `local://implementation-plan-<unique-task-slug>.md` when a durable plan is warranted but no repository document was requested. Never overwrite unrelated plans. Put the actual chosen path in the native goal/checkpoint so it survives compaction.

For execution, continue in this session by default. Delegate only when the task/parent instructions justify it; user-requested parallel work uses native `task`, scoped file ownership and explicit shared interfaces. Do not import framework-specific workers or override models. Subagents follow the parent's check/verification policy; the integration owner verifies the actual result.

Do not ask again for implementation already authorized. If a genuinely new approval is required, explain the proposed action, tradeoff and blocking reason once, then continue independent safe work. Plans do not authorize git commits, branch/worktree changes, external submissions or destructive operations.

Use native todos/checkpoints to track execution. Reload the goal, plan and checkpoint after compaction or a model switch; inspect current files/check freshness. Complete only after all requested deliverables and acceptance checks have current evidence.

## Provenance

Adapted from https://github.com/LoneExile/omp-superpowers/tree/a1f573b444afafe96839bed5fd112fb9ed331478/skills/writing-plans (derived from obra/superpowers). Copyright (c) 2025 Jesse Vincent; MIT license included alongside this file. Local changes replace full-framework handoffs, automatic git actions and model seats with native omp goals, tools, consent and proportional verification.
