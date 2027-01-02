---
name: vegajet-public-release-export
description: "Prepare and dry-run a clean-history public release of VegaJet (docs overlays, leak/identity audit, single-commit export, private-account gates) without touching the source repo."
---

# VegaJet public release export

Use when packaging a VegaJet alpha/beta for GitHub from the private tree. Work only in a separate workspace
(`$MNT/coding/projects/vegajet-release-prep`); treat the source repo as read-only, run no GPU/`hipcc`/`/dev/kfd`
work, and never push or create the remote.

## Layout

```
snapshot/            git archive HEAD of the source (read-only reference)
tools/release_audit.py   stdlib auditor: tree + git log -p + commit messages + identity
docs_draft/          LICENSE, README, THIRD_PARTY_NOTICES, CHANGELOG, CONTRIBUTING, SECURITY,
                     release notes, hardware/README.md, benchmarks/ overlay
github_templates/.github/  ci.yml, PR template, issue templates
export_public_alpha.sh    single-commit exporter + gates
dry-run-export/      proof output (throwaway identity)
```

## Procedure

1. Snapshot: `git -C <src> archive HEAD | tar -x -C snapshot` (uncommitted edits are never published).
2. Audit read-only: `python3 tools/release_audit.py --repo <src> --json <file>` and write AUDIT_REPORT.md with
tree vs history findings, identity status, and open source-level blockers (docs cannot fix code).
3. Write docs that describe **actual HEAD behavior** — never the behavior you wish a patch had produced. Check
claims against `core/doctor.cpp`, `models/ornith/ornith_gpu.cpp`, `cli/main.cpp` (serve), and the tracked
benchmark report before publishing numbers. Use only measured values already committed in `benchmarks/`.
4. Dry run: `PUBLIC_GIT_NAME=… PUBLIC_GIT_EMAIL=…@users.noreply.github.com PUBLIC_GH_USER=… ./export_public_alpha.sh --allow-placeholders --force <src> dry-run-export`.
It drops CLAUDE.md/.claude/scratch, overlays docs+templates, refuses placeholders unless allowed, commits once
with an explicit identity (global git config ignored), audits, then builds CPU-only, runs ctest and the rest of
the CI job (privacy audit, self-tests, verify_model).
5. Ship checklist: gh auth status + `gh auth switch --user "$PUBLIC_GH_USER"` + `gh api user --jq .login`,
repo created `--private`, tag, atomic push, `gh release create --prerelease`, visibility flip only after green CI.

## Pitfalls (verified)

- The legacy `tools/privacy_audit.sh` greps the whole tree and history for `.gguf`/`.rom`/`.bin`/`GPL`. Docs and
tools must not contain those literals: use `<model>`, "GGUF" without the dot, and fragment tokens
(`"G" "PL"`, `"." + "gguf"`). It also means no filename examples in README.
- The auditor must not match its own source: fragment every pattern that could hit the rule table, or it fails
the export on itself.
- Do not exempt a file class from the rig-clock rule; sanitize the one report overlay instead.
- Allowlisted phrases must be stripped from a line, not skip the line; `audit-allow` markers must not bypass
secret/copyleft rules.
- Commit bodies are part of `git log -p`: scan them (`--format=%H%x1f%B`), or a leaked part number in a commit
subject survives the audit.
- Keep scratch inside the workspace (`.scratch/`), not `/tmp`.
- Under ASan a 0.1 s test can take 145 s; measure before declaring a sanitizer job red or dropping it.
