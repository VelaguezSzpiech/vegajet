#!/bin/bash
# Same input and weight ring for every kernel arm. Step4 decided code placement:
# one process, code and args in card memory, no second host-code comparison.
set -eu
cd /srv/dev/projects/hy41-flash/q8/work
D=/srv/dev-bulk/builds/hy41/q8
export VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1
if [[ $1 == --cpu ]]; then
  for check in real_roles_pass role3_pass short4_pass switch_pass rot_pass ties_pass ref_pass bundle_pass; do grep -qx 0 "$D/$check"; done
  test "$D/bin/bundle" -nt ../src/ops/kernels/hsaco_gates.txt
  test "$D/obj/hsaco_gate.o" -nt "$D/core/generated/hsaco_gates.inc"
  for d in "$D"/hs/{short,role,plain,plain_heads,rot} /srv/dev-bulk/builds/hy41/kexp/hs/b1; do
    (cd "$d"; while read -r sha size file; do test "$(stat -c%s "$file")" = "$size"; test "$(sha256sum "$file" | cut -d' ' -f1)" = "$sha"; done <SHA256SUMS)
  done
  grep -aq 'VJ_CODE_VRAM=1:' "$D/bin/bundle"
  grep -q '^PASS' "$D/real_roles.log"
  grep -q '^PASS' "$D/short4.log"
  grep -q '^PASS all 72 cases' "$D/role3.log"
  export ROCM_PATH=/opt/rocm-6.4.1
  python3 -I ../src/tools/vj_strict_gate.py --max-vgpr 48 --src ../src/ops/kernels/vj_hy41_q8_short.hip "$D/hs/short/all.hsaco"
  python3 -I ../src/tools/vj_strict_gate.py --max-vgpr 48 --src ../src/ops/kernels/vj_hy41_q8_role.hiph "$D/hs/role/roles.hsaco"
  ./bundle.sh --cpu
  exit
fi
[[ $1 == --gpu ]]
exec ./bundle.sh --gpu
