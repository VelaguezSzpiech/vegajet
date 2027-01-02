import json,sys
sys.path.insert(0,'../src/tools/m5n'); import m5n_tok
t=m5n_tok.Tekken('/srv/dev-bulk/builds/m5n/engine/work/tekken.json')
full=json.loads(open('fresh32.jsonl').readlines()[-1])['ids']
for l in open('edge.log'):
    if l.startswith('VJ_M5N_RESULT'):
        d=json.loads(l.split(' ',1)[1]); n=d['prompt_tokens']; T=full[n:n+6]
        print(n,'first right' if d['ids'][0]==T[0] else 'first WRONG',repr(t.decode(d['ids'])),'| true',repr(t.decode(T)))
