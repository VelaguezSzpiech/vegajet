#!/usr/bin/env bash
# Reversible quarantine only. No deletion, cross-device copy or Git operations.
set -euo pipefail
export LC_ALL=C PATH=/usr/bin:/bin
fail() { printf 'STOP: %s\n' "$*" >&2; exit 1; }
execute=0
case $# in
  0) ;;
  1) [[ $1 == --dry-run ]] || fail 'Use --dry-run or --execute --confirm-giga-verified' ;;
  2) [[ ( $1 == --execute && $2 == --confirm-giga-verified ) ||
         ( $2 == --execute && $1 == --confirm-giga-verified ) ]] || fail 'Invalid or conflicting flags'
     execute=1 ;;
  *) fail 'Invalid flags' ;;
esac
readonly bulk=${VJ_SWARM_ROOT:-$HOME/.local/state/vegajet-ds41}
readonly ai=${VJ_MODEL_ROOT:-$bulk/packs}
readonly giga=$ai/v4.1-flash-1214-giga-fitq
readonly marker=$giga/PACK_VERIFIED
certified() {
  local file
  [[ -f $marker && ! -L $marker && $(realpath -e -- "$marker") == "$marker" ]] || return 1
  [[ ! -e $giga/pack.resume && ! -L $giga/pack.resume ]] || return 1
  for file in "$giga"/{pack-0000.vjdata,pack.idx,pack.json}; do
    [[ -f $file && -s $file && ! -L $file && ! $file -nt $marker ]] || return 1
  done
}
if (( execute )); then
  certified || fail "Missing/unsafe/stale $marker or incomplete GIGA pack"
  printf 'EXECUTE: reversible quarantine only. Save the RESTORE lines.\n'
else
  printf 'DRY RUN: no changes.\n'
  certified || printf 'BLOCKED: %s missing/unsafe/stale or pack incomplete.\n' "$marker"
fi
# Each host has different allocated sizes and scratch builds. Require an audited
# allowlist, never discover targets by glob. Recipe E always moves last.
plan=${VJ_CLEANUP_PLAN:-$bulk/cleanup.plan}
if [[ ! -f $plan ]]; then
  (( ! execute )) || fail "Missing $plan"
  printf 'No targets. Set VJ_CLEANUP_PLAN to a reviewed list: model|scratch ALLOCATED_BYTES RELATIVE_PATH\n'
  exit 0
fi
[[ ! -L $plan && -O $plan ]] || fail 'Require an owned, regular cleanup plan'
models=() scratch=() fallback=()
while read -r kind bytes rel extra || [[ -n $kind ]]; do
  [[ -n $kind && $kind != '#'* ]] || continue
  [[ $bytes =~ ^[1-9][0-9]*$ && $rel =~ ^[a-zA-Z0-9_][a-zA-Z0-9_./-]*$ && ! $rel == *..* && -z $extra ]] || fail 'Invalid cleanup row'
  case $kind:$rel in
    model:v4.1-flash-1214-recipe-d|model:v4.1-flash-1214-mtp-overlay) models+=("$bytes:$rel");;
    model:v4.1-flash-1214-recipe-e) fallback+=("$bytes:$rel");;
    scratch:*/build*|scratch:*/cpu|scratch:*/cpu-release|scratch:*/base-build|scratch:build*) scratch+=("$bytes:$rel");;
    *) fail "Not an allowed quarantine target: $kind $rel";;
  esac
done < "$plan"
show() { awk -v b="$1" -v label="$2" 'BEGIN {printf "%12.9f GiB  %12.0f B  %s\n", b/1073741824,b,label}'; }
quarantine() { printf '%s/.giga-hold-%s' "${1%/*}" "${1##*/}"; }
check_path() {
  local p=$1 dest=$2 volume=$3 kind=$4
  [[ -d $p && ! -L $p && $(realpath -e -- "$p") == "$p" ]] || fail "Missing or redirected: $p"
  [[ ! -e $dest && ! -L $dest ]] || fail "Quarantine name occupied: $dest"
  [[ -n $volume ]] && mountpoint -q -- "$volume" && [[ $(findmnt -rn -T "$p" -o TARGET) == "$volume" ]] || fail "Pin the expected mount for $p (VJ_MODEL_MOUNT / VJ_SWARM_MOUNT)"
  if [[ $kind == scratch ]]; then
    [[ $p != "$ai" && $p != "$ai/"* && $ai != "$p/"* && ${p##*/} =~ ^(build[^/]*|cpu|cpu-release|base-build)$ && -f $p/CMakeCache.txt ]] || fail "Not an isolated CMake build: $p"
  else
    [[ -s $p/pack-0000.vjdata ]] || fail "Not a pack: $p"
  fi
}
paths=() ids=() volumes=() kinds=() total=0
mounts=$(findmnt -rn -o TARGET)
mounts=$'\n'$mounts$'\n'
preview() {
  local root=$1 volume=$2 kind=$3 entry p prev bytes bad subtotal=0
  shift 3
  for entry in "$@"; do
    p=$root/${entry#*:}
    check_path "$p" "$(quarantine "$p")" "$volume" "$kind"
    for prev in "${paths[@]}"; do
      [[ $p != "$prev" && $p != "$prev/"* && $prev != "$p/"* ]] || fail "Overlapping targets: $p and $prev"
    done
    [[ $mounts != *$'\n'"$p"$'\n'* && $mounts != *$'\n'"$p/"* ]] || fail "Mounted at or under $p"
    bad=$(find -P "$p" -xdev \( -name .git -o \( -type f -links +1 \) \) -print -quit)
    [[ -z $bad ]] || fail "Git or shared content: $bad"
    bytes=$(du -sx -B1 -- "$p")
    bytes=${bytes%%$'\t'*}
    show "$bytes" "$p"
    [[ $bytes == "${entry%%:*}" ]] || fail "Size changed; review and re-audit $p"
    paths+=("$p"); volumes+=("$volume"); kinds+=("$kind")
    ids+=("$(stat -c '%d:%i:%Z' -- "$p")")
    subtotal=$((subtotal + bytes))
  done
  show "$subtotal" "SUBTOTAL $root"
  total=$((total + subtotal))
}
printf 'Potential reclaim AFTER off-volume archive and local release:\n'
preview "$bulk" "${VJ_SWARM_MOUNT:-}" scratch "${scratch[@]}"
preview "$ai" "${VJ_MODEL_MOUNT:-}" model "${models[@]}" "${fallback[@]}"
show "$total" TOTAL
printf 'Immediate free space from quarantine: 0 GiB.\n'
(( execute )) || exit 0
for i in "${!paths[@]}"; do
  p=${paths[i]}
  dest=$(quarantine "$p")
  check_path "$p" "$dest" "${volumes[i]}" "${kinds[i]}"
  [[ $(stat -c '%d:%i:%Z' -- "$p") == "${ids[i]}" ]] || fail "Changed during preview: $p"
  certified || fail "GIGA gate changed: $marker"
  printf 'RESTORE if moved: mv --no-copy -nT -- %q %q\n' "$dest" "$p"
  mv --no-copy -nT -- "$p" "$dest"
  [[ ! -e $p && ! -L $p && -d $dest ]] || fail "Rename failed: $p"
done
