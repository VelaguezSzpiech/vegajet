---
name: vibe-panel-audit
description: Run a universal, repo-agnostic 5-lens adversarial code, PR, architecture, or release audit using 5 parallel read-only headless Mistral Vibe workers (`mistral-5-0-nano` / `mistral-5-0-flash`), independently verify every finding against real source lines, produce an Audit Scorecard with Go/No-Go verdict, and implement & re-test verified fixes. Use whenever the user asks for a multi-perspective audit, parallel Vibe audit, pre-merge / pre-release / adversarial review, or a `nano`, `flash`, or `hybrid` audit panel on any codebase or diff.
---

# Vibe Panel Audit (`vibe-panel-audit`)

A universal, repo-agnostic 5-lens adversarial audit workflow powered by 5 concurrent, strictly **read-only** headless `vibe` workers, followed by independent parent-session verification, triage, fixing, and re-testing.

## Core Principles
1. **Strict Read-Only Workers:** Workers only inspect code (`--enabled-tools read_file --enabled-tools grep`, with all mutating/shell tools explicitly disabled). They never edit files or run commands.
2. **Single Verifier & Fixer:** The parent session independently verifies every reported `file:line` against real source code before accepting a finding or applying any edit.
3. **Zero Rubber-Stamping:** Reject hallucinations, deduplicate overlapping reports, and elevate findings corroborated independently by multiple lenses.

## Smart Model Routing Policy

Select a profile via `--profile auto|nano|hybrid|flash` and reasoning depth via `--thinking medium|high|max` (or `--thorough` for `flash` + `max`). Explicit user preference always overrides `auto`.

| Profile | Worker Allocation (5 Parallel Lenses) | When to Use |
| :--- | :--- | :--- |
| **`nano`** | 5× Mistral 5 Nano (`high`) | Rapid PR diffs, iterative fix-verify loops, wide codebase sweeps, low-risk refactors. |
| **`hybrid`** *(default `auto` for standard repos)* | 2× Mistral 5 Flash (`high`) on deep-reasoning lenses (`state-concurrency`, `logic-correctness`) + 3× Mistral 5 Nano (`high`) on wide-sweep lenses (`interfaces-contracts`, `test-honesty`, `blast-radius-ops`) | Standard feature PRs, service changes, general pre-merge reviews. |
| **`flash`** *(default `auto` for high-stakes domains)* | 5× Mistral 5 Flash (`high`; `max` with `--thorough`) | Auth/crypto/payments, DB migrations, prod infra/IaC, bare-metal/firmware/kernel/systems, or final release sign-off. |

> Model aliases are auto-resolved from `~/.vibe/config.toml` and `~/.vibe/model_catalog_cache.json` (defaults: `mistral-5-0-nano` and `mistral-5-0-flash`). Never print API keys or secrets.

## 4-Phase Workflow

### Phase 1: Scope & Auto-Detect Domain
1. Identify the target path(s) (`--target`, repeatable), optional git diff/commit range (`--diff`, e.g. `main...HEAD`), and any user-specified focus areas (`--focus`).
2. Let `scripts/run_audit_panel.py` auto-detect domain overlays from repository markers (`web-frontend`, `backend-api`, `infra-devops`, `data-ml`, `systems-embedded`, `cli-library`; see [references/domains.md](references/domains.md)) or override explicitly with `--domain`.
3. Select `--profile` (`auto`, `nano`, `hybrid`, or `flash`) and `--thinking` (`medium`, `high`, `max`).

### Phase 2: Parallel Fan-Out (5 Read-Only Headless `vibe` Workers)
Run the bundled stdlib runner:

```bash
python3 ~/.claude/skills/vibe-panel-audit/scripts/run_audit_panel.py \
  --target /path/to/repo \
  --profile auto \
  --thinking high
```

Useful options:
- `--diff main...HEAD` — scope the panel to a git diff range (includes diff stat + changed file list in worker prompts).
- `--target pathA --target pathB` — audit multiple directories/repos in one panel.
- `--domain systems-embedded` — force specific domain checklist(s) (repeatable).
- `--focus "extra instructions"` — inject targeted scrutiny points.
- `--max-turns 25 --max-tokens 120000 --max-price 1.00 --timeout 300` — per-worker safety caps.
- `--dry-run` — generate prompts and print exact resolved `vibe` commands without invoking `vibe`.

The 5 parallel lenses (defined in [references/lenses.md](references/lenses.md)):
1. **`state-concurrency`** — State safety, memory/resource bounds, races, locking, caching, lifecycle leaks.
2. **`logic-correctness`** — Edge cases, invariants, overflow/precision, control flow, error paths, ABI/types.
3. **`interfaces-contracts`** — API/OS/DB/protocol contracts, auth/input boundaries, schema & repo hygiene.
4. **`test-honesty`** — Weak assertions, mocks hiding missing wiring, stubs vs. real behavior, doc-vs-code drift.
5. **`blast-radius-ops`** — Irreversible writes, rollback/bypass safety, performance/cost cliffs, observability & failure recovery.

All worker outputs, prompt files, `export.json` telemetry, and a consolidated `summary.json` are written to `/tmp/vibe-audit-<timestamp>/`.

### Phase 3: Independent Verification & Triage (Parent Session)
1. Read `<output-dir>/summary.json` and each worker's parsed output under `<output-dir>/<lens>/`.
2. **Verify every single finding directly against the real source `file:line`** using your own read/search tools:
   - Confirm the file, line range, and quoted code actually exist.
   - Trace callers/callees/types to confirm the bug is genuinely reachable and not already guarded.
   - **Reject** false positives and hallucinations explicitly (record why).
   - **Deduplicate** overlapping findings and mark **multi-lens consensus** (2+ lenses flagging the same root cause).
3. Present a concise **Audit Scorecard**:
   - Counts by severity: `CRITICAL` / `HIGH` / `MEDIUM` / `LOW`
   - Verification tally: `Verified` vs. `Rejected (false positives)` + `Multi-lens consensus` items
   - Telemetry: profile, per-lens model aliases, total tokens/cost (if reported), wall time
   - **Verdict:** `GO` (0 `CRITICAL`, 0 `HIGH`), `CONDITIONAL GO` (0 `CRITICAL`, minor `HIGH`/`MEDIUM` with clear mitigations), or `NO-GO` (any `CRITICAL` or unresolved `HIGH` blocker).

### Phase 4: Implement Verified Fixes & Re-Verify (Parent Session)
Unless the user requested `--report-only` (or audit-only):
1. Implement all verified `CRITICAL` and `HIGH` fixes (plus safe, surgical `MEDIUM` fixes) cleanly in one pass.
2. Run the project's actual build, lint, and test suite — report real exit codes and observed results.
3. **Follow-up Diff-Check:** If any `CRITICAL` issue was fixed, run a fast targeted follow-up check (e.g., `nano` for standard repos or `flash` for high-stakes domains) scoped to `--diff HEAD` (or the modified files) to confirm zero regressions.
4. Report the updated Scorecard, final Go/No-Go verdict, and modified files.

## Reference Files
- [references/lenses.md](references/lenses.md) — 5 universal adversarial lens rubrics and required JSON finding schema.
- [references/domains.md](references/domains.md) — 6 auto-detected pluggable domain checklists.
- [scripts/run_audit_panel.py](scripts/run_audit_panel.py) — Zero-dependency Python 3 runner for parallel read-only `vibe` fan-out.
