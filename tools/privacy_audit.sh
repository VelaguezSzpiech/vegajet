#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Release leak audit: fails if the working tree or the commits added on top of the reviewed baseline
# (ops/privacy_baseline.txt) contain personal identifiers, private mount paths, PCI addresses,
# firmware/model file references or copyleft headers.
# History is scanned as `git log -p <baseline>..HEAD` (current branch only, never --all, so unrelated
# local side branches cannot break the gate), including commit messages and authors.
# Removed patch lines ("-...") are not scanned: they are content that no longer exists in any published
# tree, and they are exactly what a cleanup commit shows as its diff, so scanning them would make a leak
# impossible to remove. Added lines, context lines and every commit message are still scanned.
# Patterns are assembled from fragments so this script does not match itself.
# The models-mount pattern only matches an absolute path (not preceded by a path character), so the repository's own
# models/ directory and the public OpenAI-compatible model-list route are not findings.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
home='/ho''me/'
mount='/mn''t/'
bdf='(^|[^[:xdigit:]])[[:xdigit:]]{4}:[[:xdigit:]]{2}:[[:xdigit:]]{2}\.[0-7]([^[:xdigit:]]|$)'
models="(^|[^[:alnum:]_./-])/mod""els([/\"'[:space:]]|$)"
rom='\.r''om([^[:alnum:]]|$)'
gguf='\.gg''uf([^[:alnum:]]|$)'
copyleft_header='SPDX-License-Identifier:.*(LG''PL|(^|[^A])G''PL)-'
re="${home}|${mount}|${models}|${bdf}|${rom}|${gguf}|${copyleft_header}"
# Materialize inputs so a Git failure or SIGPIPE cannot masquerade as a clean scan.
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT

# Reviewed baseline: everything reachable from this commit is already public history and is not re-scanned.
# A missing or malformed baseline file fails closed (no range would mean "nothing was checked").
baseline_file=ops/privacy_baseline.txt
if [[ ! -f $baseline_file ]]; then
    echo "PRIVACY AUDIT: FAIL ($baseline_file missing: no reviewed baseline to scan from)"
    exit 1
fi
base=$(sed -n 's/^baseline[[:space:]][[:space:]]*\([0-9a-f]\{40\}\)[[:space:]]*$/\1/p' "$baseline_file" | head -n 1)
if [[ -z $base ]]; then
    echo "PRIVACY AUDIT: FAIL ($baseline_file has no 'baseline <full 40-hex sha>' line)"
    exit 1
fi
if ! git rev-parse --verify -q HEAD > /dev/null; then
    echo 'PRIVACY AUDIT: FAIL (HEAD is unborn: there is no commit to scan from)'
    exit 1
fi
history=0
if git cat-file -e "${base}^{commit}" 2> /dev/null; then history=1; fi

git ls-files -co --exclude-standard -z > "$tmp/files"
if [[ $history == 1 ]]; then
    commits=$(git rev-list --count "${base}..HEAD")
    git log --no-color -p --format='commit %H' "${base}..HEAD" > "$tmp/patch_raw"
    awk '!/^-/' "$tmp/patch_raw" > "$tmp/patch"
    git log --no-color --format='commit %H%n%an <%ae>%n%cn <%ce>%n%B' "${base}..HEAD" > "$tmp/messages"
else
    echo "NOTE: baseline ${base} is not in this clone (shallow?), so only the working tree is scanned." \
         'Bump ops/privacy_baseline.txt to a commit this clone has to restore the history scan.'
fi

# Optional newline-separated private literals supplied by the release owner, never committed.
scan() {
    local term rc
    while IFS= read -r term; do
        [[ -n $term ]] || continue
        if LC_ALL=C grep -Fq -- "$term" "$1"; then echo 'private literal matched'; fail=1; else
            rc=$?; [[ $rc == 1 ]] || exit "$rc"
        fi
    done <<< "${VJ_PRIVATE_TERMS:-}"
    if LC_ALL=C grep -nIE -- "$re" "$1"; then fail=1; else
        rc=$?; [[ $rc == 1 ]] || exit "$rc"
    fi
}
fail=0
echo '== working tree'
while IFS= read -r -d '' path; do
    [[ -f "$path" && ! -L "$path" ]] || { echo "unexpected non-file: $path"; exit 1; }
    scan "$path"
done < "$tmp/files"
if [[ $history == 1 ]]; then
    echo "== git history ${base}..HEAD (${commits} commit(s)): added patches, messages and authors"
    scan "$tmp/patch"
    scan "$tmp/messages"
else
    echo '== git history: SKIPPED (baseline commit unavailable; working tree only)'
fi
if [[ $fail == 0 ]]; then echo 'PRIVACY AUDIT: PASS'; else echo 'PRIVACY AUDIT: FAIL'; exit 1; fi
