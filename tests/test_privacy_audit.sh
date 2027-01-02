#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Regression test for tools/privacy_audit.sh. The audit must scan the working tree plus only the commits
# added after the reviewed baseline in ops/privacy_baseline.txt:
#   - a bad commit that is already at/under the baseline is ignored (history is not re-litigated),
#   - a bad commit above the baseline fails the audit, whether the finding is in a file or in a message,
#   - commits that only exist on another local branch are not scanned (no --all),
#   - a missing baseline file fails closed, and a clone without complete history exits with a
#     failure unless explicit source-only mode is chosen;
#   - matching lines are never echoed, even for private literal and git history findings.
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

audit() { local dir=$1; shift; ( cd "$dir" && bash "$script" "$@" ) 2>&1; }

expect() {  # <dir> <PASS|FAIL> <label> [required output substring]
    local dir=$1 want=$2 label=$3 extra=${4:-} mode=${5:-} out rc want_rc
    [[ $want == PASS ]] && want_rc=0 || want_rc=1
    if [[ -n $mode ]]; then out=$(audit "$dir" "$mode"); else out=$(audit "$dir"); fi; rc=$?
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

# ---- shallow clone: history fails closed; explicit source-only remains available ------------------------
git -C "$repo" commit -q --allow-empty -m "empty: notes from ${pci_b}"
expect "$repo" FAIL 'bad commit message at HEAD fails in the full clone'
git clone -q --depth 1 "file://$repo" "$work/shallow"
expect "$work/shallow" FAIL 'shallow clone cannot certify history' 'complete Git history required'
expect "$work/shallow" PASS 'shallow clone explicitly scans source only' 'NOT CHECKED' --source-only

# ---- export without Git, with synthetic canaries ------------------------------------------
mkdir "$work/export"
printf 'public source\n' > "$work/export/README.md"
expect "$work/export" FAIL 'export cannot certify history' 'complete Git history required'
expect "$work/export" PASS 'clean source export' 'NOT CHECKED' --source-only
canary="CANARY_${seg1}_${seg2}_${seg3}_${seg4}"
printf 'synthetic address %s; %s\n' "$pci_a" "$canary" > "$work/export/sample.txt"
out=$(VJ_PRIVATE_TERMS="$canary" audit "$work/export" --source-only); rc=$?
if [[ $rc == 1 && $out == *'sample.txt:1: pci-address'* && $out == *'sample.txt:1: private-literal'* &&
      $out != *"$canary"* && $out != *"$pci_a"* ]]; then
    pass 'source diagnostics reveal only location/category, never matching text'
else
    bad 'source diagnostics leaked or lost a synthetic finding'
fi
printf 'synthetic address %s\n' "$pci_a" > "$work/export/$canary.txt"
out=$(VJ_PRIVATE_TERMS="$canary" audit "$work/export" --source-only); rc=$?
if [[ $rc == 1 && $out == *'[redacted path]:1: pci-address'* && $out != *"$canary"* ]]; then
    pass 'private literal in a diagnostic filename is redacted'
else
    bad 'diagnostic filename leaked or lost a finding'
fi
out=$(audit "$repo"); rc=$?
if [[ $rc == 1 && $out == *'[history metadata]:'* && $out == *'pci-address'* && $out != *"$pci_b"* ]]; then
    pass 'Git history diagnostics redact matching content'
else
    bad 'Git history diagnostics leaked or lost a finding'
fi

# A normal merge commit may add content that neither parent had. Remove the
# synthetic marker afterwards: the current tree is clean, history must still fail.
git -C "$repo" checkout -q -b combined
printf 'base side\n' > "$repo/left"
commit 'left'
git -C "$repo" checkout -q main
git -C "$repo" reset -q --hard HEAD~1  # drop the synthetic metadata-only commit
printf 'base main\n' > "$repo/right"
commit 'right'
# branch combined branched from the old dirty message; test the *patch* label.
git -C "$repo" merge -q --no-ff --no-commit combined >/dev/null 2>&1
printf 'synthetic %s\n' "$pci_a" > "$repo/merged-only"
commit 'merge with a resolution-only change'
git -C "$repo" rm -q merged-only
commit 'remove the synthetic line'
out=$(audit "$repo"); rc=$?
if [[ $rc == 1 && $out == *'[history patch]:'* && $out != *"$pci_a"* ]]; then
    pass 'merge-only added content survives later removal as a redacted history finding'
else
    bad 'merge-only history finding was lost or exposed'
fi

# Raw binary literals remain in scope even when the checkout has many text files.
printf 'zero\0%s\n' "$canary" > "$work/export/blob"
out=$(VJ_PRIVATE_TERMS="$canary" audit "$work/export" --source-only); rc=$?
if [[ $rc == 1 && $out == *'blob:1: private-literal'* && $out != *"$canary"* ]]; then
    pass 'batched source scan retains binary private literal detection'
else
    bad 'binary private literal finding was lost or exposed'
fi

mkdir "$work/empty-export"
touch "$work/empty-export/$canary"
out=$(VJ_PRIVATE_TERMS="$canary" audit "$work/empty-export" --source-only); rc=$?
if [[ $rc == 1 && $out == *'[redacted path]:0: filename-private-literal'* && $out != *"$canary"* ]]; then
    pass 'empty private-named file fails without echoing its name'
else
    bad 'filename-only private literal was lost or exposed'
fi

# Guard the context contract even on CPU-only hosts without a Docker daemon.
source_root="$(dirname "$script")/.."
for path in state/ runs/ docs/kb/EXPERIMENT_LEDGER.tsv docs/kb/DEAD_ENDS.md \
    docs/kb/.EXPERIMENT_LEDGER.tsv.'*' docs/kb/.DEAD_ENDS.md.'*' .claude/ .hermes/repo.lock workshop/ '**/*.tar.zst' '**/runs' '**/rig-results'; do
    if ! grep -Fxq -- "$path" "$source_root/.dockerignore"; then
        bad "Docker context must exclude $path"
    fi
done
if grep -Fq 'RUN bash tools/privacy_audit.sh --source-only' "$source_root/Dockerfile"; then
    pass 'Docker CPU target invokes the explicit source audit'
else
    bad 'Docker CPU target omitted the source audit'
fi

printf 'privacy_audit_selftest: %d failure(s)\n' "$fails"
[[ $fails == 0 ]]
