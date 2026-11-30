#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Regression test for tools/privacy_audit.sh. The audit must scan the working tree plus only the commits
# added after the reviewed baseline in ops/privacy_baseline.txt:
#   - a bad commit that is already at/under the baseline is ignored (history is not re-litigated),
#   - a bad commit above the baseline fails the audit, whether the finding is in a file or in a message,
#   - commits that only exist on another local branch are not scanned (no --all),
#   - a missing baseline file fails closed, and a clone without the baseline commit degrades to a
#     working-tree-only scan with a note.
# The fake hardware addresses are assembled from fragments so this file is not itself a finding.
set -uo pipefail

script="$(cd "$(dirname "$0")/.." && pwd)/tools/privacy_audit.sh"
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT

# Hermetic git: no user/system config, hooks, templates or signing.
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_SYSTEM=/dev/null
export GIT_AUTHOR_NAME=privacy-test GIT_AUTHOR_EMAIL=privacy-test@invalid \
    GIT_COMMITTER_NAME=privacy-test GIT_COMMITTER_EMAIL=privacy-test@invalid
export VJ_PRIVATE_TERMS=
unset VJ_PRIVATE_TERMS

seg1=0000 seg2=03 seg3=00 seg4=7      # a card address, never written out in one piece
pci_a="${seg1}:${seg2}:${seg3}.${seg4}"
seg2=0a seg3=1f                        # a second one, so each finding line is distinguishable
pci_b="${seg1}:${seg2}:${seg3}.${seg4}"

fails=0
pass() { printf 'ok   %s\n' "$1"; }
bad() { printf 'FAIL %s\n' "$1"; fails=$((fails + 1)); }

repo="$work/repo"
mkdir -p "$repo"
git -C "$repo" init -q -b main

commit() { git -C "$repo" add -A && git -C "$repo" commit -q -m "$1"; }

audit() { ( cd "$1" && bash "$script" ) 2>&1; }

expect() {  # <dir> <PASS|FAIL> <label> [required output substring]
    local dir=$1 want=$2 label=$3 extra=${4:-} out rc want_rc
    [[ $want == PASS ]] && want_rc=0 || want_rc=1
    out=$(audit "$dir"); rc=$?
    if [[ $rc == $want_rc ]] && grep -q "PRIVACY AUDIT: ${want}" <<< "$out" \
        && [[ -z $extra || $out == *"$extra"* ]]; then
        pass "$label"
    else
        bad "$label (rc=$rc, want $want${extra:+, output containing '$extra'})"
        sed 's/^/     | /' <<< "$out" | tail -n 15
    fi
}

# ---- history: a clean commit, then a bad pre-baseline commit, then the baseline commit itself -----------
printf 'clean\n' > "$repo/README.md"
commit 'init: clean tree'
printf 'legacy notes: card %s\n' "$pci_a" > "$repo/legacy.txt"
commit "legacy: notes from the old card ${pci_a}"                 # bad content AND bad message, below the baseline
base=$(git -C "$repo" rev-parse HEAD)
git -C "$repo" rm -q legacy.txt
mkdir -p "$repo/ops"
printf '# reviewed baseline\nbaseline %s\n' "$base" > "$repo/ops/privacy_baseline.txt"
commit 'baseline: reviewed history starts here'

expect "$repo" PASS 'pre-baseline bad commit is ignored, clean working tree passes'

# ---- only the current branch is scanned (the audit must not use git log --all) -------------------------
git -C "$repo" checkout -q -b side
printf 'side note: card %s\n' "$pci_b" > "$repo/side.txt"
commit 'side: unrelated local work'
git -C "$repo" checkout -q main
expect "$repo" PASS 'bad commit on a local side branch is not scanned'

# ---- a bad commit above the baseline fails, and disappears again when it is dropped ---------------------
printf 'board notes: card %s\n' "$pci_b" > "$repo/notes.txt"
commit 'add board notes'
expect "$repo" FAIL 'post-baseline bad file content fails the audit'
git -C "$repo" reset -q --hard HEAD~1
expect "$repo" PASS 'audit passes again once the bad commit is dropped'

# ---- a clean tree with a bad commit message still fails (messages and authors are scanned) --------------
printf 'clean\n' > "$repo/notes.txt"
git -C "$repo" add -A
git -C "$repo" commit -q -m "notes: written on ${pci_b}"
expect "$repo" FAIL 'post-baseline bad commit message fails the audit'
git -C "$repo" reset -q --hard HEAD~1

# ---- fail closed without a baseline file ---------------------------------------------------------------
mv "$repo/ops/privacy_baseline.txt" "$work/privacy_baseline.txt"
expect "$repo" FAIL 'missing ops/privacy_baseline.txt fails closed'
mv "$work/privacy_baseline.txt" "$repo/ops/privacy_baseline.txt"

# ---- shallow clone: baseline commit unavailable -> working tree only, with a note -----------------------
git -C "$repo" commit -q --allow-empty -m "empty: notes from ${pci_b}"
expect "$repo" FAIL 'bad commit message at HEAD fails in the full clone'
git clone -q --depth 1 "file://$repo" "$work/shallow"
expect "$work/shallow" PASS 'shallow clone without the baseline commit scans only the working tree' \
    'is not in this clone'

printf 'privacy_audit_selftest: %d failure(s)\n' "$fails"
[[ $fails == 0 ]]
