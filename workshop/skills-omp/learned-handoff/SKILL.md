---
name: learned-handoff
description: Use when the user asks for a handoff, checkpoint, or continuation by another agent. Produce cited diagnosis files, a concise handoff, and an auto-loaded agent-native Markdown pointer so the next agent resumes without repeating completed probes.
origin: auto
created: 2026-09-23
---

# Evidence-first handoff

A handoff is a deliverable, not an invitation to investigate again. Finish reachable work first. Never commit or push merely because a handoff was requested; do so only when separately authorized. Do not invent measurements, citations, or a diagnosis.

Use project-relative pointers where possible so a handoff can move between PC and laptop. On resume, compare the current workspace/worktree, relevant source/input versions and artifact edits with the handoff. Mark invalidated claims stale; repeat only affected checks. Keep unknowns and hypotheses distinguishable from observed results.

1. **Capture durable evidence.** For each material claim, cite its source beside the claim: `path:line` for code/config, a stable URL and access date for external material, or the exact command/query, target, UTC time, exit/verdict, and a short observed output for runtime evidence. Record whether it was observed this session, copied from a cited prior file, or remains a hypothesis. A negative finding names the search scope. Do not refer solely to transient chat/tool output that the next agent cannot access.
2. **Write diagnosis files when debugging.** Create or update `.omp/diagnoses/<issue-slug>.md` per distinct active issue. Include symptom/reproduction, confirmed cause versus hypotheses, relevant files and line ranges, tests/queries already run with results and environment, ruled-out paths, current blocker, and the *next discriminating action*. Cite each assertion. Reuse an existing project diagnosis location if it is already conventional; do not create an empty diagnosis for non-debugging work.
3. **Write one handoff.** In the project's existing handoff location, or `.omp/handoffs/<date>-<slug>.md`, include requested outcome, current state, completed changes with evidence, links to diagnosis files, verification and exact results, active/parked todos, open approvals/blockers, changed or uncommitted files, and the first executable next step. Add a short paste-ready continuation prompt naming the workspace, branch if any, handoff path, and first action. Mark unknowns explicitly. Keep it compact enough to read once, not a transcript dump.
4. **Make it agent-native.** Update the project's already-effective loaded context file (`AGENTS.md`, `.omp/AGENTS.md`, or an existing equivalent) rather than selecting a filename by convention alone. Add or refresh a bounded `## Active handoff` section with date/status, handoff and diagnosis paths, the next action, and: “[quote removed]” Preserve existing instructions. OMP loads only the nearest native `.omp` context and deduplicates same-depth providers; creating `.omp/AGENTS.md` can shadow existing guidance. If no project context exists, prefer a project-root `AGENTS.md`, then verify the pointer appears in the effective context of a fresh session. Do not put project task state in user-wide guidance or overwrite protected source files.
5. **Finish.** Check that every linked file exists and citations point to real sources; scan the handoff and diagnoses for sensitive values and personal data. Report only the paths, current blocker (if any), and the paste-ready continuation prompt. Do not claim a pushed checkpoint unless it actually was pushed.
