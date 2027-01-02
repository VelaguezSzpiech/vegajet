#!/bin/bash
# One-card multi-arm job. Run --cpu before queueing. The two role-specific
# launchers call no compiler, allocate no suffix weights, and set card args.
set -eu
cd /srv/dev/projects/hy41-flash/q8/work
D=/srv/dev-bulk/builds/hy41/q8
export VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1
if [[ $1 == --cpu ]]; then
  for p in hy41_q8s_probe7 rot heads; do grep -aq 'VJ_CODE_VRAM=1:' "$D/bin/$p"; done
  for check in rot_pass heads_pass ref_pass; do grep -qx 0 "$D/$check"; done
  for d in "$D"/hs/{rot,heads,s,plain,plain_heads} /srv/dev-bulk/builds/hy41/kexp/hs/{b1,base}; do
    (cd "$d"; while read -r sha size file; do test "$(stat -c%s "$file")" = "$size"; test "$(sha256sum "$file" | cut -d' ' -f1)" = "$sha"; done <SHA256SUMS)
  done
  python3 -I pre3.py
  . ./arms.sh
  "$D/bin/hy41_q8s_probe7" --cpu "$ARMS"
  ./rot.sh --cpu
  ./heads.sh --cpu
  exit
fi
[[ $1 == --gpu ]]
./r3.sh
./rot.sh --gpu
./heads.sh --gpu
