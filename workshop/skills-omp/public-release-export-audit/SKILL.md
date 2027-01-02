---
name: public-release-export-audit
description: "Prepare a clean single-commit public export of a private repo: stdlib leak/license/identity auditor, docs+CI overlay, and a dry run that exercises every shipped CI step"
---

# Public release export + audit

Use when turning a private development repo into a publishable single-commit public repo (license change,
history scrub, docs overlay, templates).

## Structure that works

```
release-prep/
  docs_draft/            # files overlaid onto the export root (nested paths allowed: hardware/README.md)
  github_templates/.github/
  tools/release_audit.py # stdlib-only auditor, installed into the export
  patches/               # optional, only if source fixes are in scope
  export_public_alpha.sh
  dry-run-export/        # proof, not published
```

Exporter: `git archive HEAD | tar -x -C "$OUT"` (never the working tree) → drop rig/agent files
(`CLAUDE.md`, `.claude/`, scratch dirs) → overlay docs+templates → placeholder gate → `git init -b main` →
one commit → audit → build+ctest → the rest of the shipped CI job → assert clean tree + 1 commit.
Refuse a non-empty out dir without `--force`; abort on unset/invalid identity env.

## Auditor pitfalls (all hit in practice)

- **Self-matching:** a scanner's own rule literals match its own source (paths, vendor part numbers, license
  acronyms, city names). Fragments assembled at runtime (`"/m" "nt/"`, `"Leip" "zig"`, `"G" "PL"`, `"." "gguf"`)
  keep the source clean. Do **not** exempt the scanner's file from content rules — that hides real leaks.
  Verify with a self-scan (must PASS) and a positive-control fixture (must FAIL with the expected categories).
- **Commit messages:** `git log -p` includes bodies; a `--format=...%B` pass (or a `%x1f%B` list) is required, or
  subjects like "document VBIOS 113-..." slip through.
- **Metadata ≠ content:** a commit-identity check does not scan the tree for the account/host name. Add a content
  rule built from runtime tokens **plus** fixed fragments (CI `getuser()` is `runner`, so runtime tokens alone
  check nothing).
- **Allowlists:** strip the allowlisted phrase and keep scanning the rest of the line; an `audit-allow` marker
  should exempt only documentation/example rules, never credentials or copyleft.
- **Exemptions age badly:** prefer sanitising the offending file via a docs overlay (e.g. drop measured clock
  values from a benchmark header) over a path-based rule exemption; the gate stays unconditional.
- **Commit identity in exports:** ignore global git config (`GIT_CONFIG_GLOBAL=/dev/null`, explicit
  `GIT_AUTHOR_*`/`GIT_COMMITTER_*`), require a GitHub noreply address (or explicit domain opt-in), reject
  corporate-looking domains, and have the auditor check `%an/%ae/%cn/%ce`.
- `.git`-independent of scratch: keep temp logs under a workspace `.scratch/`, not `/tmp`, when the task forbids
  writes outside the workspace.

## CI parity (the part that actually bites)

The export can inherit a second workflow. Run **every** step of every shipped workflow during the dry run
(`privacy_audit.sh`, self-tests, `verify_model.py`, sanitizer build). A Debug ASan/UBSan job may fail on real UB
in a test (e.g. `x << 3` with negative `x`). If making it green requires a source change that is out of scope,
**drop that workflow in the exporter with a logged reason**, list it in the audit report's open blockers, and add
a "re-add after qualifying" item to the publish checklist. Never weaken the sanitizer flags to hide it.

## Docs honesty

After any "don't touch the code" override, re-read every doc claim against HEAD: thresholds that FAIL vs WARN,
where an unsupported config is rejected (early vs late), checks that exist vs don't, untested fallbacks. Fix the
docs to describe current behaviour and list pending source fixes explicitly.

## Publish gate

Checklist step 0: `gh auth status` + `gh auth switch --user`, `gh api user --jq .login`, private repo creation,
SSH alias vs HTTPS, explicit `git remote add`. Tests: missing env, corporate email, placeholder, non-empty out
dir, wrong commit identity — each must abort non-zero. Stop before `git push` / `gh repo create`; the operator
verifies the account.
