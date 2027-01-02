---
name: systematic-debugging
description: Use for bugs, failing checks or unexpected behavior before proposing a fix; trace evidence to root cause, change one hypothesis, then verify.
license: MIT
---

# Systematic debugging — standalone omp

Find the root cause before fixing symptoms. This is a targeted adaptation, not the Superpowers workflow controller: keep native goals, todos, checkpoints, tool permissions and model settings. No extra agents, branch/worktree setup, commits or framework skills are required.

## 1. Locate the failure

- Read the actual error, stack, expected behavior and relevant boundary conditions. User-reported failures are ground truth; do not rerun a check merely to confirm their report. For a newly discovered bug, establish a reproducible failing path before changing it.
- Use `find` for an unknown implementation, LSP for code symbols/references/types, `grep` for known text and `glob` for names. Read focused sections and reuse observed state; no shell substitutes for file inspection.
- Trace the failing value or transition backwards to its source. For multi-component work, check the relevant input/output/config boundary to locate the first divergence. Inspect useful recent changes only when they could explain the failure.
- Distinguish evidence from assumptions. If reproduction is intermittent, collect the smallest useful evidence instead of guessing. Never dump secrets or unrelated data into logs.

## 2. Compare with working behavior

Find a working example in this repository and compare its contracts, callers, state transitions and configuration with the failing path. Reuse existing patterns. Inspect the exact dependency/API documentation when necessary; do not invent interfaces from memory.

Write one testable hypothesis: the cause, the supporting evidence, and the smallest observation/change that would disprove it. Do not stack several speculative fixes.

## 3. Test one hypothesis

Make the smallest scoped experiment or correction. Change one cause at a time, then exercise the affected behavior.

- If evidence supports it, proceed to the fix and acceptance checks.
- If it fails, record the result in the existing native goal checkpoint, revise the hypothesis, and return to the relevant boundary.
- After three failed approaches without new evidence, stop and identify the missing prerequisite or architectural question. Do not attempt a fourth blind fix, redesign the system without approval, or reset the goal to evade its budget.

## 4. Fix and verify

1. Preserve the failing-before/passing-after regression when it catches a plausible consumer-visible bug and fits existing test conventions. Otherwise use a bounded throwaway reproduction/smoke script. Tests should fail for the actual behavior, not merely a missing function/import, source wording, wiring or a mock echo.
2. Correct the root cause; migrate affected callers/contracts and remove code made obsolete by this correction. No unrelated refactor, speculative validation, retries, telemetry or error suppression.
3. Run the covering check and exercise the real changed path. UI work requires observing the rendered surface through `skill://computer-use`; dispatch success alone is not proof.
4. Compare current evidence against every requested acceptance condition. Check relevant adjacent boundaries, not the entire repository by habit.
5. Update native todos/checkpoint with files, observed results, rejected hypotheses, blockers and next action. Reload these after compaction or uncertain memory. Complete the native goal only when all deliverables are verified.

If evidence establishes an environmental/external cause, report the exact cause and dependency. Add handling only if it is part of the requested contract; do not disguise missing prerequisites with a fake fallback.

## Guardrails

- A plausible explanation or green unrelated test is not completion.
- Do not weaken/delete valid acceptance tests to make a result pass.
- If changing a public symbol, inspect references before editing; use semantic refactors where available.
- Ask only for a materially different decision or inaccessible fact. Continue independent unblocked work.
- Do not invoke `superpowers:*` skills or full-framework agents. This installation uses the bare native skills `skill://systematic-debugging` and `skill://writing-plans`; choose other skills only from the current live catalog.

## Provenance

Adapted from https://github.com/LoneExile/omp-superpowers/tree/a1f573b444afafe96839bed5fd112fb9ed331478/skills/systematic-debugging (derived from obra/superpowers). Copyright (c) 2025 Jesse Vincent; MIT license included alongside this file. Local changes remove full-framework dependencies and align verification, native tools, consent and goal recovery with this omp setup.
