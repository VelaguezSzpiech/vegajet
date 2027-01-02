---
name: vj-shared-workflow
description: One command `vj` for all VegaJet engines since 2026-12-28, user wants one clean workflow instead of per-engine scripts
metadata:
  type: project
---
`vj` (source `/srv/dev/projects/vegajet-ops`) is the one workflow for Hy4.1, Qwen4, DeepSeek and Nano: status, next, check, run, why, save, backup.

**Why:** the user asked on 2026-12-28 to unify infrastructure and workflows into one clean workflow, and chose it before the Hy4.1 1M work.
**How to apply:** use and extend `vj`, do not write another card script. Next on the list: Hy4.1 search check at 1M, then shared runtime code. See [[vegajet-backup]], [[no-small-gpu-tests]].
