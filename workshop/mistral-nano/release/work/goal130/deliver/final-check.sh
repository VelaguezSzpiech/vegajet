set -eu
cd "$B"
python3 -B "$W/deliver/verify.py" --installed
python3 -B "$W/checks/sparse/binary.py"
node "$W/deliver/replay-final.mjs" --installed
cmp ../../../nano-swarm.ts "$T/nano-swarm.ts"
cmp ../../../nano-budget.js "$T/nano-budget.js"
( cd "$W/live";sha256sum --quiet -c ../deliver/live.sha256 )
( cd "$W";python3 -IB checks/live/check.py live/final.log live/final.jsonl live/retry.log >deliver/final-live-confirmation.txt;cmp deliver/live-check.log deliver/final-live-confirmation.txt )
( cd "$S";git diff --check 0c34362f;bash -n tools/m5n/nano-swarm;sh -n tools/m5n/build_engine.sh
  python3 -IB tests/test_m5n_teacher_gate.py
  python3 -IB tests/test_m5n_nano.py
  python3 -IB tests/test_m5n_swarm_score.py
  node --test tests/test_m5n_pi.mjs )
for name in n32sparse n32sparse-i8; do
 (cd "../$name"; sha256sum --quiet -c SHA256SUMS)
 cmp "../$name"/SHA256SUMS "../$name".rebuild.*/SHA256SUMS
done
cmp "$W/deliver/final.kl" "$W/deliver/post-share.kl"
python3 -IB - <<'PY'
from pathlib import Path
import os,json
t=Path(os.environ['T']); b=Path(os.environ['B']);d=Path(os.environ['W'])/'deliver'
assert (t/'LEARNED.tsv').read_text().endswith((d/'facts.tsv').read_text())
assert len([l for l in (t/'LEARNED.tsv').read_text().splitlines() if len(l.split('\t'))==6])==41
h=(t/'HANDOFF.md').read_text()
assert (d/'scoreboard.md').read_text() in h
for word in ['c5cefe5c','a281a743','n32sparse-i8','nano-swarm-turbo','91.55','93.30','89.05','85.02','81.68']:
 assert word in h and word in (b.parents[2]/'HANDOFF.md').read_text()
for bank,n in [('n32sparse',117),('n32sparse-i8',119)]:
 lines=(b.parent/bank/'SHA256SUMS').read_text().splitlines()
 assert len(lines)==n and len(set(lines))==n
print('PASS score, receipts, matched manifests, handoff and TSV')
PY
