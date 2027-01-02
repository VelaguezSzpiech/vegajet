import json,sys
sys.path.insert(0,'../src/tools/m5n'); import m5n_tok
t=m5n_tok.Tekken('/srv/dev-bulk/builds/m5n/engine/work/tekken.json')
for l in open(sys.argv[1]):
    if l.startswith('VJ_M5N_RESULT'):
        d=json.loads(l.split(' ',1)[1]); s=t.decode(d['ids'])
        if d['id'].startswith('needle'): print(d['id'],d['prompt_tokens'],'FOUND' if 'copper-lantern-42' in s else 'MISSED',repr(s[:110]))
        elif d['id'].endswith('/raw'): print('==',d['id'],repr(s[:260]))
