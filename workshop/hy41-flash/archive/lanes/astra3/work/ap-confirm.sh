#!/bin/bash
# Rerun selected query/value variants across the five real draft layers.
set -euo pipefail
cd "$(dirname "$0")"
if [[ ${1:-} != inner ]]; then exec ../../light.sh bash ap-confirm.sh inner "$@";fi
shift
export HY_BUILDS=/srv/dev-bulk/builds/hy41 OPENBLAS_NUM_THREADS=1 HY_DRAFT_BF16=/srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors
for layer in 0 1 2 3 4; do
  for v in abase "$@";do DF_LAYER=$layer python3 -B ../src/tools/hy41_climb_ap.py "$v";done
done
python3 -B - "$@" <<'PY'
import json,sys,os
from pathlib import Path
D=Path(os.environ['HY_BUILDS'])/'astra3'; before=[0]*3; after=[0]*3
chosen={'q':'abase','value':'abase'}
for v in sys.argv[1:]:
 op='q' if v.startswith('a') else 'value';assert chosen[op]=='abase';chosen[op]=v
for l in range(5):
 def get(v):return json.loads((D/v/f'layer{l}.json').read_text())
 b=get('abase')
 for op,v in chosen.items():
  a=get(v);assert a['version']==b['version']
  for c in range(3):
   key=f'{c}-{op}';assert a[key][1]==b[key][1]
   before[c]+=b[key][0];after[c]+=a[key][0]
print('all five layers',before,after,'saving',max(before)-max(after))
PY
