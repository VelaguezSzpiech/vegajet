# Week 1 (Dec 1 – Dec 7) — v0.1.3 "Hygiene + What can I run?"

Run these first, before cleanup. The audit was reconstructed from logs up to Nov 29 23:29 CET:
```bash
git fetch --all --prune && git ls-remote --heads origin   # confirm the 6 leaked branches are gone
gh release list                                           # confirm AGPL-3.0-only releases
gh run list --limit 20                                    # confirm CI state on every ref
grep -rn "PolyForm" . ; ./scripts/privacy_audit.sh        # both must come back empty / exit 0
```

| Day | Must ship | Issue |
|---|---|---|
| Mon | Branch cleanup verified · stale PR #1 closed · Discussions on · "gfx906 testers wanted" post | VJ-001, VJ-004 |
| Tue | AGPL release text · **licensing decision (DCO? permissive SDK?)** · METRICS_MANIFEST.json | VJ-002, VJ-003, VJ-010 |
| Wed | T-25 power telemetry fix · AQL ring deadlock patch + soak | VJ-005, VJ-006 |
| Thu | ELF note parser zero-spill assert in `load_hsaco` · `doctor` Linux 7.0 checks | VJ-007, VJ-008 |
| Fri | `contrib/os/` templates sanitized · API keys + localhost default | VJ-009, VJ-011 |
| Sat | `vegajet fit` ported from `tools/vegajet_plan.py` (predict 175.6 tok/s ±3%) | VJ-012 |
| Sun | Tag **v0.1.3** — CI green on all refs | — |

Start AutoPack design review (specs/AUTOPACK.md) Friday evening so Monday of Week 2 starts coding.
