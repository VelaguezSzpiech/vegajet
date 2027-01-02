import json,glob
T,I={},{}
for f in sorted(glob.glob('/srv/dev-bulk/builds/m5n/gatefix/work/ab[1-4].g?.log')):
    g=f[-6:-4]
    for l in open(f):
        if l.startswith('VJ_M5N_RESULT'):
            d=json.loads(l.split(' ',1)[1]); i=d['id']; I.setdefault(i,set()).add(tuple(d['ids']))
            if i.startswith('raw'): T.setdefault('raw',{}).setdefault(g,[]).append(1000*d['decode_ms']/(len(d['ids'])-1))
            elif i[0]=='m' and i[1].isdigit(): T.setdefault(i[:2],{}).setdefault(g,[]).append(1000*d['prefill_ms']/(480/int(i[1])))
for k,v in T.items():
    m={g:sum(x)/len(x) for g,x in v.items()}; print(k,{g:[round(y,1) for y in x] for g,x in v.items()},'us/step; g2/g1 = %.4f'%(m.get('g2',0)/m.get('g1',1)))
print('ids equal across all runs:',{i:len(s)==1 for i,s in I.items()})
