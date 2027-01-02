#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Release leak audit: fails if the working tree or the commits added on top of the reviewed baseline
# (ops/privacy_baseline.txt) contain personal identifiers, private mount paths, PCI addresses,
# firmware/model file references or copyleft headers.
# History is scanned as `git log -p <baseline>..HEAD` (current branch only, never --all, so unrelated
# local side branches cannot break the gate), including commit messages and authors.
# Removed lines are not new additions; older commits that introduced them remain in scope.
# Added lines, context, merge resolutions and every commit message are still scanned.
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
    if [[ $1 =~ [[:cntrl:]] || $1 =~ $re ]]; then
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
    if grep -n "$flag" -- "$pattern" "$file" 2>/dev/null | cut -d : -f 1 > "$tmp/line_numbers"; then
        while IFS= read -r line_no; do
            printf '%s:%s: %s\n' "$label" "$line_no" "$category"
        done < <(grep -E '^[0-9]+$' "$tmp/line_numbers")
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
# Validate names and file types once, then prefilter in batches with the
# unchanged expressions. Workshop imports can add tens of thousands of files.
: > "$tmp/regular"
private_terms=()
while IFS= read -r term; do
    if [[ -n $term ]]; then private_terms+=("$term"); fi
done <<< "${VJ_PRIVATE_TERMS:-}"
while IFS= read -r -d '' path; do
    # A filename can disclose a private literal even in a zero-byte file. It
    # must be a finding itself, not just redacted when its contents match.
    if [[ $path =~ $re ]]; then
        for i in "${!patterns[@]}"; do
            if [[ $path =~ ${patterns[$i]} ]]; then
                printf '[redacted path]:0: filename-%s\n' "${categories[$i]}"
                fail=1
            fi
        done
    fi
    for term in "${private_terms[@]}"; do
        if [[ $path == *"$term"* ]]; then
            echo '[redacted path]:0: filename-private-literal'
            fail=1
            break
        fi
    done
    if [[ ! -f "$path" || -L "$path" ]]; then
        printf '%s: unexpected non-regular file\n' "$(label_for "$path")"
        exit 1
    fi
    printf './%s\0' "${path#./}" >> "$tmp/regular"
done < "$tmp/files"
# GNU grep treats '-' alone as stdin: paths above are always prefixed with ./.
# Preserve fixed-string private literal checks on binary files as before.
printf '%s\n' "${VJ_PRIVATE_TERMS:-}" | awk 'length' > "$tmp/literals"
export re
export VJ_AUDIT_LITERALS_FILE="$tmp/literals"
if ! xargs -0 -r -n 128 bash -c '
    grep -IlZE -- "$re" "$@" 2>/dev/null || [[ $? == 1 ]] || exit 2
    if [[ -s $VJ_AUDIT_LITERALS_FILE ]]; then
        grep -alZF -f "$VJ_AUDIT_LITERALS_FILE" -- "$@" 2>/dev/null || [[ $? == 1 ]] || exit 2
    fi' _ < "$tmp/regular" | sort -zu > "$tmp/candidates"; then
    echo 'PRIVACY AUDIT: FAIL (could not read all source files)'
    exit 1
fi
while IFS= read -r -d '' path; do
    scan "$path" "$(label_for "${path#./}")"
done < "$tmp/candidates"

if [[ $mode == history ]]; then
    echo "== git history: added patches, messages and authors ($commits commit(s))"
    # Stream history; do not persist a second copy of raw private lines on disk.
    # first-parent merge diffs also catch material introduced by merge resolution,
    # without excluding commits reached through the other parent.
    export VJ_AUDIT_PATTERNS VJ_AUDIT_CATEGORIES
    VJ_AUDIT_PATTERNS=$(printf '%s\n' "${patterns[@]}")
    VJ_AUDIT_CATEGORIES=$(printf '%s\n' "${categories[@]}")
    history_scan() {
        awk -v mode="$1" 'BEGIN {
            n=split(ENVIRON["VJ_AUDIT_PATTERNS"], p, "\n")
            split(ENVIRON["VJ_AUDIT_CATEGORIES"], c, "\n")
            k=split(ENVIRON["VJ_PRIVATE_TERMS"], terms, "\n")
        }
        mode == "patch" && /^-/ {next}
        {
            for (i=1;i<=n;i++) if ($0 ~ p[i]) printf "[history %s]:%d: %s\n",mode,NR,c[i]
            for (i=1;i<=k;i++) if (length(terms[i]) && index($0,terms[i]))
                printf "[history %s]:%d: private-literal\n",mode,NR
        }'
    }
    # Keep only category/position records. Fail closed if Git or the reader fails.
    git log --no-ext-diff --no-textconv --no-color --diff-merges=first-parent -p --format='commit %H' "${base}..HEAD" |
        history_scan patch > "$tmp/history-findings"
    git log --no-color --format='commit %H%n%an <%ae>%n%cn <%ce>%n%B' "${base}..HEAD" |
        history_scan metadata >> "$tmp/history-findings"
    if [[ -s "$tmp/history-findings" ]]; then
        cat "$tmp/history-findings"
        fail=1
    fi
else
    echo '== git history: NOT CHECKED (explicit source-only mode)'
fi
if [[ $fail == 0 ]]; then
    echo "PRIVACY AUDIT: PASS ($mode mode)"
else
    echo "PRIVACY AUDIT: FAIL ($mode mode)"
    exit 1
fi
