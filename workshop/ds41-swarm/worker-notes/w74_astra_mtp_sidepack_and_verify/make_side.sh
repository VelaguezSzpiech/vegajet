#!/usr/bin/env bash
# Usage: bash make_side.sh PATCHED_VJ_FP8_PACK SOURCE NEW_SIDE_DIRECTORY
# Never let the converter truncate an existing shard (including via a symlink).
set -euo pipefail
[[ $# == 3 && -x $1 && -d $2 && -n $3 ]] || { echo 'usage: make_side.sh PACKER SOURCE NEW_DIR' >&2; exit 2; }
pk=$1; src=$2; out=$3
mkdir -- "$out"
free=$(df --output=avail -B1 -- "$out" | tail -1)
(( free >= 7516192768 )) || { echo 'Need >=7 GiB free; no pack written.' >&2; exit 1; }
args=("$src" --out "$out" --only-prefix mtp. --fmt q3 --group 64 --trunk-w4 --head-w4 --threads 2)
# --write-index is a separate operation that needs an existing pack.json.
nice -n15 "$pk" "${args[@]}"
nice -n15 "$pk" "${args[@]}" --write-index
nice -n15 "$pk" "${args[@]}" --verify-index
nice -n15 "$pk" "${args[@]}" --verify-pack
(cd "$out" && sha256sum pack.json pack.idx *.vjdata > SHA256SUMS && sha256sum -c SHA256SUMS)
