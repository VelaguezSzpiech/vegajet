---
name: compact-ready
description: Write a verified continuation point before compaction or a fresh session.
---
# Prepare continuation

Finish reachable work. Read [learned-handoff](../learned-handoff/SKILL.md).
Record the current workspace, branch, changed files, goals, approvals and active processes.
Write the evidence and the first next action before compacting. Mark unknown results as unknown.
Update existing documentation rather than creating duplicate task records.

Use the native compaction interface documented in `xd://` when available.
Do not assume a `session_compact` extension exists. The fused release uses native compaction.
For a fresh session, give the user a continuation prompt with the workspace and handoff path.
Never start, close or replace a session without the user's authority.
Check each handoff link and remove sensitive values before delivery.
