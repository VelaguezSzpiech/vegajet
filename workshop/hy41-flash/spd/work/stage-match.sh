#!/bin/bash
# Certification only. Never copy over or delete the measuring tree.
set -euo pipefail
cd /srv/dev/projects/hy41-flash/spd/src
b=$DEV_BULK/builds/hy41; o=$b/s1227b/spd; w=$DEV_PROJECTS/hy41-flash/spd/work
export TMPDIR=$o/tmp VJ_LANE=spd
if [[ ${1:-} == --drill ]]; then
  b=$(mktemp -d "$TMPDIR/drill.XXXXXXXX"); o=$b/test; mkdir -p "$o/live-candidate" "$b/prod/live"; tag=drill
  echo measuring > "$b/prod/live/COMMIT"; echo drill > "$o/live-candidate/COMMIT"; echo "DRILL $b"
else
  tag=$1; [[ $tag =~ ^[0-9a-f]{8}$ ]] || exit 2
  exec 9>>"$w/live.lock"; flock -n 9 || exit 2
  [[ $tag == bab54646 && $2 =~ ^cert-match-B[0-9]+$ ]]
  python3 -B "$w/match_b.py" preflight "$2" "${@:3}"
fi
live=$b/prod/live; keep=$b/prod/live.measuring-keep-1227b; staged=$o/live-candidate; final=$staged
[[ -d $live && -d $staged && ! -L $live && ! -L $staged && ! -e $keep && ! -L $keep ]]
if [[ $tag != drill ]]; then
 [[ $(stat -c '%d:%i' "$live") == "$(<"$w/measuring-precert.inode")" && $(stat -c '%d:%i' "$staged") == 2065:2815189 ]]
 sha256sum -c "$w/measuring-precert.sha256"
fi
orig=$(stat -c '%d:%i' "$live"); cand=$(stat -c '%d:%i' "$staged"); [[ ${orig%:*} == ${cand%:*} ]]
move_exact() {
  [[ -d $1 && ! -L $1 && $(stat -c '%d:%i' "$1") == "$3" && ! -e $2 && ! -L $2 ]] || return 1
  mv -nT -- "$1" "$2" && [[ ! -e $1 && $(stat -c '%d:%i' "$2") == "$3" ]]
}
restore() {
  rc=$?; trap - EXIT; trap '' INT TERM HUP; set +e
  if [[ -d $live && $(stat -c '%d:%i' "$live") == "$cand" ]]; then
    move_exact "$live" "$final" "$cand" || { echo 'STOP: could not safely move candidate; original protected in keep' >&2; exit 97; }
  fi
  if [[ -d $keep ]]; then move_exact "$keep" "$live" "$orig" || { echo 'STOP: measuring folder still in keep' >&2; exit 98; }; fi
  [[ $(stat -c '%d:%i' "$live") == "$orig" ]] || exit 99
  echo "RESTORED $orig original, candidate $cand, status $rc"; exit "$rc"
}
trap restore EXIT
trap 'exit 130' INT TERM HUP
move_exact "$live" "$keep" "$orig"
if [[ $tag == drill && ${2:-} == early ]]; then exit 71; fi
move_exact "$staged" "$live" "$cand"
if [[ $tag == drill ]]; then exit "${2:-0}"; fi
python3 -B "$w/match_b.py" B "$2" "${@:3}"
