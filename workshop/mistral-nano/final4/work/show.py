import json
D={d['id']:d for d in (json.loads(l.split(' ',1)[1]) for l in open('smoke.log') if l.startswith('VJ_M5N_RESULT'))}
n=[i[:-3] for i in D if i.endswith('_c1')]; bad=[i for i in n if i+'_c32' in D and D[i+'_c1']['ids']!=D[i+'_c32']['ids']]
print('synthetic: ',len(n),'lengths, chunk 1 != chunk 32 at',bad)
