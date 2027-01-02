---
name: public-release-package-from-private-repo
description: "Prepare a spotless single-commit public release repo from a private source tree: audit tree+history+identity, overlay docs/templates, export with an explicit identity, and prove the shipped CI locally."
---

# Public release package from a private repo

Use when shipping a private git repository as a first public release (fork history must disappear, no personal
or rig data may leak, CI must be green on the first push).

## 1. Freeze what you package

- Export `git archive HEAD`, never the working tree; warn loudly when the source tree is dirty (other sessions
  may be editing it) and state in the report that only committed HEAD is published.
- Record the source SHA in the report and print it from the exporter.

## 2. Audit before and after

Write one stdlib-only auditor with three passes: working tree (tracked + untracked non-ignored), full
`git log -p` **including commit-message bodies** (`--format=%H%x1f%B`), and commit identity
(`%an %ae %cn %ce`). Fail non-zero; print locations and masked snippets only.

Rules worth having: local username/hostname (runtime tokens + fixed fragments), `/home/`, private mounts,
private/link-local IPs, PEM/API/SSH key material, firmware part numbers, rig PCIe BDFs, fixed-frequency clocks,
copyleft headers, blocked binaries/models, and rig-specific agent files (`CLAUDE.md`, `.claude/`).

Non-negotiables learned the hard way:

- The auditor must be **self-clean by construction**: build every matching literal from fragments. Do not
exempt its own file — that can hide a real leak in a comment.
- `audit-allow` markers exempt example/documentation rules only; keep credential and copyleft checks running.
- Allowlisted phrases (author bio, model credit) are **stripped** from the line, then the remainder is scanned.
- Provenance records must not be exempted either: sanitize the published measurement report by overlay
  (drop rig clock columns) so the clock rule stays unconditional.
- Always run a positive-control fixture per rule (one line each) plus a self-scan; a passing audit means
  nothing without them.

## 3. Export one clean commit

`export_public_alpha.sh <src> <out>`: `git archive HEAD | tar -x`, drop agent/scratch files, overlay docs and
GitHub templates, install the auditor, optional `patches/*.patch`, refuse unfilled `[FILL_...]` placeholders
(unless `--allow-placeholders` for a dry run), then `git init -b main` + exactly one commit and assert
`rev-list --count HEAD == 1`.

Identity isolation: require `PUBLIC_GIT_NAME`, `PUBLIC_GIT_EMAIL`, `PUBLIC_GH_USER`; abort if unset, if the
e-mail domain is not a GitHub noreply address (or an explicitly allowed domain), or if it looks corporate. Run
git with `GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null` and explicit `GIT_AUTHOR_*`/`GIT_COMMITTER_*`
so a work account can never leak. Never add a remote or push from the exporter.

## 4. Prove the shipped CI, not just the build

After the commit: run the auditor on the export, then the CPU build, the full test suite, and **every step of
every shipped workflow** (privacy script, tool self-tests, verification harness). Inherited workflows count:
error out of an unqualified job with logged evidence rather than shipping a red first push (a sanitizer job may
fail on a pre-existing test — that is a source fix, not a packaging decision to paper over).

## 5. Checklist for the operator

Private repo first; `gh auth status` + `gh auth switch --user "$PUBLIC_GH_USER"` + `gh api user --jq .login`
before anything. Five commands: fill placeholders, export, tag, push `--atomic`, create prerelease. Flip repo
visibility only after CI is green. Re-export after any new upstream commit, and re-check every behavioural claim
in the docs against the new HEAD (test counts, tool exit codes, failure ordering).
