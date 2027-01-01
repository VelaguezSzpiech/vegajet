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
# Default mode requires a complete Git checkout and a reviewed ancestor. --source-only is explicit
# and works in a source distribution (e.g. Docker context), but does not certify history.
# Diagnostics never print matching text, private terms, or raw git-log records.
# Patterns are assembled from fragments so this script does not match itself.
# The models-mount pattern only matches an absolute path (not preceded by a path character), so the repository's own
# models/ directory and the public OpenAI-compatible model-list route are not findings.
set -euo pipefail
export LC_ALL=C
mode=history
case "${1:-}" in
    '') ;;
    --source-only) mode=source; shift ;;
    *) echo 'usage: privacy_audit.sh [--source-only]' >&2; exit 2 ;;
esac
[[ $# == 0 ]] || { echo 'unexpected arguments' >&2; exit 2; }
in_git=0
if root=$(git rev-parse --show-toplevel 2>/dev/null); then
    cd "$root"
    in_git=1
fi
home='/ho''me/'
mount='/mn''t/'
bdf='(^|[^[:xdigit:]])[[:xdigit:]]{4}:[[:xdigit:]]{2}:[[:xdigit:]]{2}\.[0-7]([^[:xdigit:]]|$)'
models="(^|[^[:alnum:]_./-])/mod""els([/\"'[:space:]]|$)"
rom='\.r''om([^[:alnum:]]|$)'
gguf='\.gg''uf([^[:alnum:]]|$)'
copyleft_header='SPDX-License-Identifier:.*(LG''PL|(^|[^A])G''PL)-'
patterns=("$home" "$mount" "$models" "$bdf" "$rom" "$gguf" "$copyleft_header")
categories=(private-home private-mount model-mount pci-address firmware-file model-file license-header)
re=$(IFS='|'; echo "${patterns[*]}")

# Materialize inputs so a Git failure or SIGPIPE cannot masquerade as a clean scan.
tmp=$(mktemp -d)
chmod 700 "$tmp"
trap 'rm -rf -- "$tmp"' EXIT

if [[ $mode == history ]]; then
    if [[ $in_git == 0 || $(git rev-parse --is-shallow-repository) == true ]]; then
        echo 'PRIVACY AUDIT: FAIL (complete Git history required; use --source-only for an explicitly limited check)'
        exit 1
    fi
    baseline_file=ops/privacy_baseline.txt
    if [[ ! -f $baseline_file ]]; then
        echo 'PRIVACY AUDIT: FAIL (reviewed baseline missing)'
        exit 1
    fi
    base=$(sed -n 's/^baseline[[:space:]][[:space:]]*\([0-9a-f]\{40\}\)[[:space:]]*$/\1/p' "$baseline_file" | head -n 1)
    if [[ -z $base ]] || ! git merge-base --is-ancestor "$base" HEAD 2>/dev/null; then
        echo 'PRIVACY AUDIT: FAIL (reviewed baseline is invalid or not an ancestor)'
        exit 1
    fi
    commits=$(git rev-list --count "${base}..HEAD")
    git log --no-color -p --format='commit %H' "${base}..HEAD" > "$tmp/patch_raw"
    awk '!/^-/' "$tmp/patch_raw" > "$tmp/patch"
    git log --no-color --format='commit %H%n%an <%ae>%n%cn <%ce>%n%B' "${base}..HEAD" > "$tmp/messages"
fi

if [[ $in_git == 1 ]]; then
    git ls-files -co --exclude-standard -z > "$tmp/files"
else
    # In a source export, scan all files (including hidden ones); symlinks are rejected below.
    find . -mindepth 1 ! -type d -print0 > "$tmp/files"
fi

# Optional newline-separated literals supplied locally. Never write these to audit diagnostics.
label_for() {
    local term
    # A path can itself contain a private literal (or control characters). Suppress it too.
    if [[ $1 =~ [[:cntrl:]] ]] || grep -Eq -- "$re" <<< "$1"; then
        printf '[redacted path]'
        return
    fi
    while IFS= read -r term; do
        [[ -n $term ]] || continue
        if [[ $1 == *"$term"* ]]; then printf '[redacted path]'; return; fi
    done <<< "${VJ_PRIVATE_TERMS:-}"
    printf '%s' "$1"
}

# grep output is captured first; only numeric line positions can reach stdout.
# Never pipe raw matching lines to logs (even on failure).
report_matches() {
    local flag=$1 pattern=$2 file=$3 label=$4 category=$5 rc line_no
    if grep -n "$flag" -- "$pattern" "$file" > "$tmp/matches" 2>/dev/null; then
        while IFS= read -r line_no; do
            printf '%s:%s: %s\n' "$label" "$line_no" "$category"
        done < <(cut -d : -f 1 "$tmp/matches" | grep -E '^[0-9]+$')
        fail=1
    else
        rc=$?
        [[ $rc == 1 ]] || exit "$rc"
    fi
}

scan() {
    local file=$1 label=$2 term i rc
    while IFS= read -r term; do
        [[ -n $term ]] || continue
        report_matches -aF "$term" "$file" "$label" private-literal
    done <<< "${VJ_PRIVATE_TERMS:-}"
    # Fast path for files containing none of the public policy patterns.
    if grep -IqE -- "$re" "$file" 2>/dev/null; then
        for i in "${!patterns[@]}"; do
            report_matches -IE "${patterns[$i]}" "$file" "$label" "${categories[$i]}"
        done
    else
        rc=$?; [[ $rc == 1 ]] || exit "$rc"
    fi
}
fail=0
echo '== source files'
while IFS= read -r -d '' path; do
    label=$(label_for "$path")
    if [[ ! -f "$path" || -L "$path" ]]; then
        printf '%s: unexpected non-regular file\n' "$label"
        exit 1
    fi
    scan "$path" "$label"
done < "$tmp/files"
if [[ $mode == history ]]; then
    echo "== git history: added patches, messages and authors ($commits commit(s))"
    scan "$tmp/patch" '[history patch]'
    scan "$tmp/messages" '[history metadata]'
else
    echo '== git history: NOT CHECKED (explicit source-only mode)'
fi
if [[ $fail == 0 ]]; then
    echo "PRIVACY AUDIT: PASS ($mode mode)"
else
    echo "PRIVACY AUDIT: FAIL ($mode mode)"
    exit 1
fi
