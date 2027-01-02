#!/usr/bin/env python3
"""slin-table.py JSON: first launch + core in us, base, gate rows early without split, split (simulator medians per launch)"""
import json,sys
d=json.load(open(sys.argv[1])); k={n:v['us'] for n,v in d['kernels'].items()}; print('simulator',d['model'],'rc',d['rc'])
for name,own,tiles in (('window',25,None),('sparse',27,None)):
    core={int(n.split('@')[1]):u for n,u in k.items() if n.startswith('vj_hy41_lin_beside@')}
    inn={int(n.split('@')[1])-own:u for n,u in k.items() if n.startswith('vj_hy41_lin_in4@')}
    blocks=67 if own==25 else 72
    spl={int(n.split('@')[1])-blocks-1:u for n,u in k.items() if n.startswith('vj_hy41_split_lin@')}
    print(name,'in4',{a:inn[a] for a in sorted(inn)},'split',{a:spl[a] for a in sorted(spl)})
print('core',dict(sorted(core.items())))
