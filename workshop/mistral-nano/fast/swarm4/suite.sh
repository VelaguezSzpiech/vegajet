set -eu
export VJ_ALLOW_GPU=0 OPENBLAS_NUM_THREADS=1
cd /srv/dev-bulk/builds/m5n/fast/swarm4
python3 -IB - <<'PY'
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path.cwd()))
from quality import equal,out
same={a:equal(out/(a+'W1.f32'),out/(k+'W1.f32')) for a,k in [('base','q8'),('turbo0','turbo')]}
Path('golden-identical.json').write_text(json.dumps(same))
Path('suite250.jsonl').write_text(''.join(x for x in open('suite.jsonl')if json.loads(x)['target_ctx']==249984))
PY
for x in all 250;do
 args=(--arm base --arm q8 --arm turbo --arm max)
 corpus=suite.jsonl
 if [[ $x == 250 ]];then args+=(--arm turbo0);corpus=suite250.jsonl;fi
 vj suite score nano --profile swarm --swarm-corpus "$PWD/$corpus" "${args[@]}" --runner "python3 -IB $PWD/replay.py" --out "$PWD/suite-$x.jsonl" >"summary-$x.log"
done
# Group only measured same-target replays. A missing raw pair is ineligible.
# Precision remains pinned for the whole request. No kernel changes from this report.
python3 -IB matched.py
vj suite pareto matched.jsonl --out pareto.json --header-out pareto.hpp >pareto.log
cat pareto.log
