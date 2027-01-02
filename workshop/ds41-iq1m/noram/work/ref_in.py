import sys,json
from pathlib import Path
sys.path.insert(0,'/srv/dev/projects/ds41-iq1m/main/src/tools')
from ram_t1_compare import export
b=json.load(open('/srv/dev-bulk/vj-ds41-swarm/math_engine_workers/w8_original_teacher/tokens.json'))['blocks'][int(sys.argv[1])]
p=Path('/srv/dev/projects/ds41-iq1m/noram/work/in')/('ref-'+b['category']+'.in')
export(p,Path('$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214'),b['ids'][:-1]); print(p.name,p.stat().st_size)
