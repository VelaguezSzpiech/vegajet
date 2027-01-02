# VegaJet / MI50 — single documentation folder

**Entry point:** `00-GOLDEN-mi50-vegajet-knowledge.md`. Read it first, then open only the file that settles the fact you need.

## How this folder works

Every other `.md` here is a **live symlink** to the original in its repo or under `~/local-ai`. Nothing is copied, so you cannot end up with two versions that disagree. Edit the original (via its repo) and this folder shows the change immediately.

- The golden file is also the real file: it moved here, and `~/local-ai/docs/system/mi50-vegajet-golden-knowledge.md` is now a symlink back to it, so old references keep working.
- Repo files stay owned by their repos. Do not edit them through this folder without committing in the repo.
- Links follow each repo's **current working tree**, not the commits the golden file cites. For a mismatched branch, uncommitted edits, or pinned wording/line numbers, read the original instead: `git --no-optional-locks -C <repo> show <commit>:<path>`.
- Archive exports (the two ZIPs) are **not** copied here; they are indexed in the golden file's source register.

## Reading order

- **00** — Start here: Golden synthesis: read this first.
- **10–19** — Workstation / rig: What the machine is, what was changed, and why.
- **20–29** — Prior measurements: Real-use and per-model reports; check the engine named in each.
- **40–49** — Current Universal engine: Contracts, constitution, status, scorecard, release notes.
- **50** — Native Qwen4 lane: Current TP=3 measurements and parity caveats.
- **60–69** — Ornith historical lane: v0.1.x/`8f23ebb` evidence and verified lever list.

## Precedence when two files disagree

1. Live sysfs/service/`journalctl` state — what is true now.
2. The file's own commit/tag + code path — what is implemented or shipped.
3. Raw run artifacts (scorecards, `report.json`, logs) + their pass rule.
4. Dated notes and plans — history and intent.
5. The archive exports — background only.

A newer file is not automatically right, and a plan is not a result.

## Files

| Link | Purpose | Live source |
|---|---|---|
| `10-workstation-mi50-system-setup.md` | **Pre-swap** slot map and boot history (written Dec 6 11:04); its `0c` entry is stale — the golden file and live sysfs settle current card identity | `$HOME/local-ai/docs/system/workstation-mi50-system-setup.md` |
| `11-mi50-changelog-2026-11-26.md` | 3-card bring-up changelog and rollback points | `$HOME/local-ai/docs/system/mi50-changelog-and-findings-2026-11-26.md` |
| `12-mi50-newcard-45-acceptance-2026-12-04.md` | Slot 45 replacement, VBIOS flash, inherited limits | `$HOME/local-ai/docs/system/mi50-newcard-45-acceptance-2026-12-04.md` |
| `13-mi50-vrmem1-clock-collapse.md` | Older single-card hidden-sensor diagnosis (not transferable by symptom) | `$HOME/local-ai/docs/mi50-vrmem1-clock-collapse.md` |
| `14-vegajet-status-2026-11-26.md` | Older VegaJet state snapshot | `$HOME/local-ai/docs/system/vegajet-status-2026-11-26.md` |
| `15-vegajet-sprint-v02-rig-2026-12-01.md` | First rig contact, campaign results, page-fault history | `$HOME/local-ai/docs/system/vegajet-sprint-v02-rig-2026-12-01.md` |
| `16-qwen4-setup-2026-12-04.md` | Qwen4 setup and early modes | `$HOME/local-ai/docs/system/qwen4-setup-2026-12-04.md` |
| `17-ornith-real-use-plan.md` | Real OMP acceptance rule and baseline | `$HOME/local-ai/docs/ORNITH-REAL-USE-PLAN.md` |
| `18-engine-strategy-ornith-vs-flash-next.md` | Engine choice reasoning | `$HOME/local-ai/docs/engine-strategy-ornith-flash-next-9de4c4.md` |
| `19-2x-mi50-60-70-tps-plan.md` | Older 2-card speed plan | `$HOME/local-ai/docs/2x-mi50-60-70-tps-plan.md` |
| `20-castagna-deepseek-v4-reproduction.md` | External setup reproduction analysis | `$HOME/local-ai/docs/castagna-veloce-deepseek-v4-mi50-analysis-59afbb.md` |
| `21-ornith-v2-real-omp-2026-11-15.md` | Real OMP measurement (Strata q36, not VegaJet) | `$HOME/local-ai/results/ornith-v2-real-omp-2026-11-15.md` |
| `22-ornith-mtp-omp-qualification.md` | MTP qualification, incomplete arms | `$HOME/local-ai/results/ornith-mtp-omp-qualification-d40a54.md` |
| `23-ornith-122b-mi50-report.md` | Ornith 2-card report | `$HOME/local-ai/results/ORNITH-122B-MI50-REPORT.md` |
| `24-deepseek-v4.1-3xmi50-plan.md` | DeepSeek placement plan | `$HOME/local-ai/results/DEEPSEEK-V4.1-3xMI50-PLAN.md` |
| `25-mi50-findings-digest.md` | Earlier findings digest | `$HOME/local-ai/results/mi50-findings-digest.md` |
| `26-flint-v3-reference.md` | Flint v3 reference | `$HOME/local-ai/results/flint-v3-complete-reference-b66928.md` |
| `27-flint-v3-omp-integration.md` | Flint v3 OMP integration | `$HOME/local-ai/results/flint-v3-omp-integration-b66928.md` |
| `28-gpuq-broker-readme.md` | GPU window broker protocol | `$MNT/coding/projects/gpu-broker/README.md` |
| `40-universal-CONTRACTS.md` | IR/pack contracts and refusal rules | `/srv/dev/projects/vegajet-universal/docs/CONTRACTS.md` |
| `41-universal-PERMANENT-DIRECTIVE.md` | Engineering constitution | `/srv/dev/projects/vegajet-universal/docs/PERMANENT_DIRECTIVE.md` |
| `42-universal-plan-STATUS.md` | Rig run status and open items | `/srv/dev/projects/vegajet-universal/docs/plan/STATUS.md` |
| `43-universal-TECH-PHASE-C.md` | Phase C technical plan | `/srv/dev/projects/vegajet-universal/docs/plan/TECH_PHASE_C.md` |
| `44-universal-scorecard-TP3.md` | Raw two-prompt scorecard | `/srv/dev/projects/vegajet-universal/docs/qualification/SCORECARD_TP3.md` |
| `45-universal-handoff-2026-12-06.md` | Dec 6 handoff: t1-t4, parity, attach | `/srv/dev/projects/vegajet-universal/.hermes/HANDOFF_2026-12-06.md` |
| `46-release-NOTES-v0.1.3.md` | Latest local tag notes | `/srv/dev/projects/vegajet-universal/release/docs/NOTES_v0.1.3.md` |
| `47-release-NOTES-v0.2.0-draft.md` | Draft, untagged | `/srv/dev/projects/vegajet-universal/docs/release/NOTES_v0.2.0.md` |
| `48-universal-README.md` | Current engine README and license | `/srv/dev/projects/vegajet-universal/README.md` |
| `50-native-QWEN4EXP-TP3.md` | Qwen4 TP=3 measurements and parity | `/srv/dev/projects/vegajet-qwen4exp/docs/models/QWEN4EXP_TP3.md` |
| `60-ornith-kb-INDEX.md` | Ornith verified metrics index | `/srv/dev/projects/vegajet-v011-integration/tp-x16/docs/kb/INDEX.md` |
| `61-ornith-kb-EXPERIMENT-HISTORY.md` | Ornith experiment ledger | `/srv/dev/projects/vegajet-v011-integration/tp-x16/docs/kb/EXPERIMENT_HISTORY.md` |
| `62-ornith-kb-GOTCHAS.md` | Ornith pitfalls | `/srv/dev/projects/vegajet-v011-integration/tp-x16/docs/kb/GOTCHAS.md` |
| `63-ornith-kb-ACTIVE-LEVERS.md` | Ornith active flags | `/srv/dev/projects/vegajet-v011-integration/tp-x16/docs/kb/ACTIVE_LEVERS.md` |
| `64-ornith-bench-tp2-x16.md` | 151.84 tok/s two-card bench | `/srv/dev/projects/vegajet-v011-integration/tp-x16/bench/tp2-x16/README.md` |
| `65-ornith-release-ALPHA-NOTES.md` | v0.1.2 released numbers | `/srv/dev/projects/vegajet-v011-integration/public-v012/release/ALPHA_NOTES.md` |

## Refresh checks

```bash
# confirm every link still resolves
find $HOME/local-ai/docs/vegajet-truth -maxdepth 1 -type l ! -exec test -e {} \; -print

# current branch tips behind the repo docs
for p in /srv/dev/projects/vegajet-universal /srv/dev/projects/vegajet-qwen4exp \
         /srv/dev/projects/vegajet-v011-integration/tp-x16; do
  git --no-optional-locks -C "$p" log -1 --format='%h %cs %s'
done
```

## Not in this folder, deliberately

- `/etc/workstation/STORAGE.md` and the workstation rules (`rule://pc-operations`) — operating constraints, not evidence.
- Model files and GGUF headers — check them where they live; do not add multi-GB files to a docs folder.
- `~/local-ai/scripts`, systemd units, and repo code — inspect at the source.
