<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Hygiene owner checklist (VJ-102)

These are the VJ-102 actions that a lane may not perform: remote branch deletion,
GitHub settings, releases/tags, Discussions, branch protection and any history
rewrite. The lane produced the in-repo artifacts (`DCO.md`, the DCO section in
`CONTRIBUTING.md`, `METRICS_MANIFEST.md`, `REPO_MAP.md`) and this checklist.
Nothing here was executed against GitHub from the lane.

Observed state below is from the worktree at revision `74d343c`
(`origin` = `https://github.com/VelaguezSzpiech/vegajet`). Re-run every read-only
command before acting: branches and releases move.

Run all commands from a fresh clone or from the worktree root. `gh` must be
authenticated as the owner; `-R VelaguezSzpiech/vegajet` is explicit so the
repository cannot be inferred wrongly.

## 0. Preflight (read-only)

```sh
git fetch --all --prune
git remote -v
gh auth status
git ls-remote --heads origin
gh release list -R VelaguezSzpiech/vegajet
gh pr list -R VelaguezSzpiech/vegajet --state all
```

Expected: `origin` is the repository above, `gh` is authenticated, and
`git ls-remote --heads origin` prints only `refs/heads/main` if the remote cleanup
is already done. At this revision it prints `main` plus the four `p/*` heads and
`sprint/v0.2-base` listed in §1; those are the ones to review, not blind-delete.

## 1. Stale branches

Rules: never delete another agent's branch while its worktree is active; never
force-push; deleting a merged branch is safe only after its PR is merged or its
commits are contained in `main`.

### 1.1 Merged into `origin/main` (safe-delete candidates after a second look)

```sh
git branch -r --merged origin/main
```

Observed at `74d343c`:

```
origin/HEAD -> origin/main
  origin/main
```

That is the whole merged set: there is no merged remote branch to delete. On the
local side the same command reports `license/agpl-3.0` and `main` only. If the
owner wants the local branch gone:

```sh
# owner only; confirms the branch is contained in origin/main first
git branch --merged origin/main | grep -qx '  license/agpl-3.0' && git branch -d license/agpl-3.0
```

Pass: the branch disappears from `git branch`; `git log origin/main..license/agpl-3.0`
was empty before deletion.

### 1.2 Not merged into `origin/main` (do not delete without reading the branch)

```sh
git branch -r --no-merged origin/main
```

Observed at `74d343c`:

```
  origin/p/contract
  origin/p/vj208
  origin/p/vj211
  origin/p/vj308
  origin/sprint/v0.2-base
```

(Exact list: `p/contract`, `p/vj208`, `p/vj211`, `p/vj308`, `sprint/v0.2-base`.)
For each, check whether its PR is closed or its content landed under another
commit before considering deletion:

```sh
for b in p/contract p/vj208 p/vj211 p/vj308 sprint/v0.2-base; do
  echo "== $b"; gh pr list -R VelaguezSzpiech/vegajet --head "$b" --state all
  git log --oneline origin/main.."origin/$b" | head -5
done
```

Only after that, and only for a branch with no open PR and no unmerged work:

```sh
# owner only, one branch at a time, never --force
git push origin --delete p/contract
```

Pass: `git ls-remote --heads origin` no longer lists the deleted head, and no
open PR points at it. If a branch is another agent's active work, leave it.

Optional archiving instead of deletion (keeps provenance without a live head):

```sh
git tag archive/p/contract origin/p/contract
git push origin archive/p/contract
git push origin --delete p/contract
```

## 2. AGPL release state

Current expectation from `docs/archive/plan/TECH_PHASE_D.md` §7: `v0.1.2-agpl` is the
AGPL release; the `v0.1.0-alpha.1` pre-release still carries the withdrawn bundle
and must be removed **with its tag**.

```sh
gh release list -R VelaguezSzpiech/vegajet
gh release view v0.1.2-agpl -R VelaguezSzpiech/vegajet
gh release view v0.1.0-alpha.1 -R VelaguezSzpiech/vegajet
```

Expected before cleanup: `v0.1.2-agpl` exists and its body carries AGPL wording;
`v0.1.0-alpha.1` exists. Then, owner only:

```sh
gh release delete v0.1.0-alpha.1 -R VelaguezSzpiech/vegajet --yes --cleanup-tag
gh release view v0.1.0-alpha.1 -R VelaguezSzpiech/vegajet   # must return 404
git ls-remote --tags origin | grep 'v0.1.0-alpha.1' || echo "tag gone"
```

Pass: the `view` command prints a 404/`release not found`, `release list` no
longer shows it, and the tag grep prints nothing. Do not delete `v0.1.2-agpl`;
do not create a new release or tag from this lane.

## 3. PolyForm text and the licensing decision

`grep -rn "PolyForm" .` currently returns one first-party hit,
`CONTRIBUTING.md:7`, plus plan/brief references that quote the history. The
`CONTRIBUTING.md` hit is the relicensing provenance note, not a license claim.

```sh
grep -rn "PolyForm" . --exclude-dir=.git ; echo "hits=$?"
```

Decision (owner): whether the provenance note may say "the previous
noncommercial licence" instead of naming PolyForm. That reword makes
`grep -rn "PolyForm" .` return 0, which is the checklist gate. It is a one-line
edit to `CONTRIBUTING.md:7`; this lane did not make it because the wording is a
licensing statement.

If the owner approves the reword:

```sh
# edit CONTRIBUTING.md line 7: "PolyForm Noncommercial 1.0.0" -> "the previous noncommercial licence"
grep -rn "PolyForm" . --exclude-dir=.git ; echo "hits=$?"   # must print hits=1 (grep: no match)
```

Pass: `hits=1` (grep's "no match" exit status), and `LICENSING.md` either does
not exist yet or records the same decision. Do not remove the provenance
paragraph: it is what establishes sole authorship before `3362577`.

## 4. PR #1

Current expectation: PR #1 (`release/v1.2`) is closed, not merged, and should
carry a one-line comment saying it was superseded so the history is legible.

```sh
gh pr view 1 -R VelaguezSzpiech/vegajet --json number,title,state,merged,headRefName,comments
gh pr comment 1 -R VelaguezSzpiech/vegajet --body "Superseded by the v0.2 sprint integration; closed without merging. The branch is kept for provenance."
```

Only comment if the history does not already say this. Pass: `state` is `CLOSED`,
`merged` is `false`, and the comment list contains the superseded note. Do not
reopen, merge or delete the branch as part of this action.

## 5. Discussions

Discussions are GraphQL-only; there is no REST endpoint. First confirm the flag
and read the category id (Discussions → a category → copy the id, or query):

```sh
gh api repos/VelaguezSzpiech/vegajet --jq '.has_discussions'
gh api graphql -f query='
  query($owner:String!,$name:String!){
    repository(owner:$owner,name:$name){
      discussionCategories(first:20){nodes{id,name,slug}}
    }
  }' -f owner=VelaguezSzpiech -f name=vegajet
```

Expected: `true`, and a category such as `Announcements` or `General`. Then post
and pin the tester thread (owner only; body should point at `vegajet doctor
--report` and say the results are for gfx906 testers):

```sh
REPO_ID=$(gh api repos/VelaguezSzpiech/vegajet --jq .node_id)
CATEGORY_ID=<category-id-from-the-query>
gh api graphql -f query='
  mutation($r:ID!,$c:ID!,$t:String!,$b:String!){
    createDiscussion(input:{repositoryId:$r,categoryId:$c,title:$t,body:$b}){
      discussion{id url}
    }
  }' -f r="$REPO_ID" -f c="$CATEGORY_ID" \
     -f t="gfx906 testers wanted" \
     -f b="Run vegajet doctor --report on your MI50/MI60/Radeon VII host and post the sanitized report. State the card model, driver version and kernel release; remove host names and serial numbers."
```

Pin it in the web UI (GraphQL has no pin mutation exposed here). Pass: the
discussion URL opens, it is pinned, and `has_discussions` is `true`. Do not enable
Discussions if it is already enabled, and do not change repository visibility.

## 6. DCO enforcement (after §3's licensing decision)

`DCO.md` and the `CONTRIBUTING.md` section are in the tree, but no check runs in
CI. Owner actions, in order:

1. Decide the inbound rule (`DCO.md` assumes DCO; option C in
   `docs/archive/plan/TECH_PHASE_D.md` §8.1 would need a CLA instead). Do not ship the bot
   before that decision.
2. Add a DCO workflow (`.github/workflows/dco.yml`) or install the Probot DCO
   app. A workflow change is owner-only and is not part of this lane.
3. Require the check on `main`:

```sh
gh api -X PUT repos/VelaguezSzpiech/vegajet/branches/main/protection \
  -F required_status_checks.strict=true \
  -F required_status_checks.contexts[]='dco' \
  -F enforce_admins=true \
  -F required_pull_request_reviews.required_approving_review_count=1 \
  -F restrictions=
```

(Adjust the context name to the check the workflow actually reports, and do not
drop existing required contexts; read the current protection first with
`gh api repos/VelaguezSzpiech/vegajet/branches/main/protection`.)

4. Prove it once: open a test PR with one unsigned commit, confirm the check
   fails, then close the PR. Pass: red on the unsigned commit, green after
   `git commit --amend -s`.

## 7. METRICS_MANIFEST.json and README counts

`METRICS_MANIFEST.md` documents the metrics; the machine-readable JSON and the
README generator are code changes that were intentionally not hand-written here.

Owner/lane follow-up:

1. Add `tools/metrics_manifest.py` that counts files, lines, tests and kernel
   sources and writes `METRICS_MANIFEST.json` deterministically (sorted keys, no
   timestamps).
2. Generate the README benchmark cells from the JSON, or from the recorded
   scorecards the JSON points at; never hand-edit a number.
3. Add a CI job that runs the generator and fails on a dirty diff.

Pass: two consecutive generator runs produce byte-identical JSON, and CI fails
when the checked-in file is stale. This is VJ-102/VJ-109 implementation work, not
a docs edit.

## 8. Privacy audit and history

Current working tree and the branch range are clean:

```sh
bash tools/privacy_audit.sh; echo "rc=$?"
```

Observed at `74d343c`: `PRIVACY AUDIT: PASS`, `rc=0`. The audit also scans git
history; old commits already on `main` are the known exception described in
`docs/plan/TECHNICAL_IMPLEMENTATION.md` ("Known gate issue"). Owner decision:
rewrite history, or limit the history scan to commits after a recorded baseline.
Do not rewrite history from a lane. If a baseline is chosen, record its commit in
`tools/privacy_audit.sh` and re-run until `rc=0` on a fresh clone.

Pass: `rc=0` on a fresh clone, and the chosen policy is written in the script's
header so the next auditor does not rediscover it.

## 9. Order of operations and what is not done here

Recommended order (each is a separate small PR except the release deletion):
release/tag cleanup → PolyForm wording decision → DCO workflow + protection →
METRICS_MANIFEST generator + CI → Discussions thread → branch cleanup.

Not done in this lane, deliberately:

- no branch deleted, no tag moved, no release deleted;
- no GitHub setting, branch protection or Discussion changed;
- no commit pushed, no PR opened;
- no history rewritten;
- no `.github/workflows/*` edit (lane rules reserve workflows for their owner).
