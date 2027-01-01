#!/bin/bash
# Run from ffn/src after both light jobs finish. Refuse stale/partial output.
set -euo pipefail
O=/srv/dev-bulk/builds/hy41/ffn/next
[[ $O/hy41_ffn_probe_ab -nt tools/hy41_ffn_probe.cpp && $O/cmake/generated/hsaco_gates.inc -nt ops/kernels/hsaco_gates.txt ]]
[[ $O/rank/ffn_emu -nt tests/test_hy41_ffn_emu.cpp ]]
[[ $(tail -1 "$O/real4.log") == 0 && $(tail -1 "$O/rank4.log") == 0 ]]
[[ $(grep -c 'real router .* vs double: ids exact' "$O/real4.log") == 4 ]]
[[ $(grep -c '^PASS$' "$O/rank4.log") == 2 ]]
! grep -E 'WRONG|FAIL' "$O/real4.log" "$O/rank4.log" || exit 1
for f in real4 rank4; do grep -v '^0$' "$O/$f.log"; done
"$O/hy41_ffn_probe_ab" --cpu
python3 -IB proofs/hy41_ffn_rank/check.py
[[ $(tail -1 "$O/test5.log") == 0 && $(tail -1 "$O/real5.log") == 0 ]]
grep -q '^PASS$' "$O/real5.log"
grep -q 'pick_shared' "$O/join5.log"
grep -q 'CPU spans of all grids: PASS' "$O/ab5.log"
for f in test5 real5 join5 cold5; do grep -v '^0$' "$O/$f.log"; done
for d in mod join/mod; do
  (cd "$O/$d"; awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c -)
  gate=$(python3 -IB ../work/loader_gate.py "$O/$d"); echo "$gate"; [[ $gate == 'kernels that the loader would refuse: 0' ]]
  for f in ffn_in pick site; do
    /opt/rocm-6.4.1/llvm/bin/llvm-readelf -sW "$O/$d/$f.hsaco" | awk '$4=="FUNC"{print $8,"text",$3}'
    if grep -Eq 'lds_direct|s_load_dword.*lds' "$O/$d/$f.isa"; then exit 1; fi
  done
done
for f in site gu23 down23 out cold base step; do cmp "$O/mod/$f.hsaco" "$O/join/mod/$f.hsaco"; done
for f in ffn_in pick; do if cmp -s "$O/mod/$f.hsaco" "$O/join/mod/$f.hsaco"; then exit 1; fi; done
echo 'PASS alternating probe preflight'
