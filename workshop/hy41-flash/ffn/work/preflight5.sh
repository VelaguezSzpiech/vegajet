#!/bin/bash
# From ffn/src. Do NOT run after queueing: synchronizes the corrected helper.
set -euo pipefail
O=/srv/dev-bulk/builds/hy41/ffn/next
[[ $(tail -1 "$O/cold5.log") == 0 && $(tail -1 "$O/real5.log") == 0 && $(tail -1 "$O/test5.log") == 0 ]]
grep -q '^CPU spans of all grids: PASS' "$O/ab5.log"
grep -q '^CPU alternating 5 arms: state and synchronization reset PASS' "$O/ab5.log"
[[ $O/mod/cold.hsaco -nt ops/kernels/vj_hy41_cold.hip ]]
[[ $O/hy41_ffn_probe_ab -nt "$O/cmake/generated/hsaco_gates.inc" ]]
[[ $O/join/mod/pick_shared.hsaco -nt ops/kernels/vj_hy41_pick.hip ]]
cp "$O/mod/"cold.{isa,hsaco} "$O/join/mod/"
(cd "$O/join/mod"; for f in *.hsaco; do echo "$(sha256sum "$f" | cut -d' ' -f1) $(stat -c%s "$f") $f"; done > SHA256SUMS)
for d in mod join/mod; do
  grep -q '<kfd_memcpy_u32>:' "$O/$d/base.isa"
  for n in base step ffn_in site pick out out_cells gu23 gu21 down23 down21 dsexp cold gu18 gu22 gu16 down18; do [[ -s $O/$d/$n.hsaco ]]; done
done
export PATH=/opt/rocm-6.4.1/llvm/bin:$PATH
python3 -IB tools/vj_strict_gate.py "$O/join/mod/"{ffn_in,pick,pick_shared,cold}.hsaco > "$O/verified5.log"
bash ../work/cpu4.sh >> "$O/verified5.log"
grep -q '^PASS alternating probe preflight' "$O/verified5.log"
cp "$O/verified5.log" ../work/cpu5.log
cp "$O/verified5.log" ../work/cpu4.log
python3 -B ../../card_gate.py ffn hy41_ffn_fetch,hy41_ffn_rank,hy41_ffn_pick_shared
