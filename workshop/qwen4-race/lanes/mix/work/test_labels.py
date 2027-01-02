# Read only the part() classifier; never execute the top-level exporter.
import ast,csv,re,sys
from pathlib import Path

def load(p):
    src=Path(p).read_text()
    node=next(x for x in ast.parse(src).body if isinstance(x,ast.FunctionDef) and x.name=='part')
    env={'re':re,'sys':sys}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(p),'exec'),env)
    return env['part']

mri=Path('/srv/dev/projects/qwen4-race/swarm/mri')
old=load(mri/'export.py');new=load(sys.argv[1])
names={r['kernel'] for r in csv.DictReader(open(mri/'trace_launches.csv'))}
changes=set()
for prefix in ('','draft_'):
    for key in ('site_attn','site_moe','in','out','ngram','moe','head','linear','full','begin'):
        for k in names:
            a,b=old(prefix+key,k),new(prefix+key,k)
            if a!=b:
                changes.add(k)
                assert k.startswith(('vj_q4_mix_late','vj_q4_mix_four')), (k,a,b)
        for i in (0,8,10):
            if key in ('moe','head','linear','full'):
                assert new(prefix+key,'vj_q4_mix_late'+str(i))=='mix in, '+{'moe':'experts','head':'head'}.get(key,'attention')
        for i in (8,16,32):
            assert new(prefix+'moe','vj_q4_mix_four'+str(i))=='router'
print(len(names),'observed names; changed:',sorted(changes))
print('PASS')
