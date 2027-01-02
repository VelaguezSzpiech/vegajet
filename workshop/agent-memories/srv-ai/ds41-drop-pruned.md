---
name: ds41-drop-pruned
description: User rule 2026-12-23 - ignore the pruned DeepSeek pack (GIGA FITQ); all DeepSeek work is IQ1_M/IQ1_S with all experts, target 200 tok/s average and 300 on code with drafts
metadata:
  type: feedback
---
On 2026-12-23 the user called the pruned DeepSeek setup sloppy and said to ignore it, after asking to be more ambitious about IQ1 speed (200-300 tok/s with drafts).
**Why:** they want the full model with all experts, not a 41 % pruned one.
**How to apply:** do not use the pruned pack as baseline, plan or fallback. Leave its files and live engine in place unless told to delete them. Work goes to [[ds41-iq1m-engine]]; draft measurements live in /srv/dev/projects/ds41-iq1m/draft.
Later the same evening the user switched the 200 tok/s plan from IQ1_M to IQ1_S (PLAN-200.md in the project; the M version is PLAN-200-M.md). The RTX 3070 idea is rejected.
31.5 GiB per card approved by the user on 2026-12-23 for this plan (was 30.2).

2026-12-23 late: M files deleted, S downloading to `$MNT/ai-active/models/deepseek/v4.1-flash-1214-gsq-rco-iq1s/` (usable once `VERIFIED` exists). S bring-up state and next step: `/srv/dev/projects/ds41-iq1m/iq1s/STATUS.md`. Split: this work owns `iq1s/`, the coordinator session owns the four lanes (6-row step). See [[ds41-iq1m-engine]].
