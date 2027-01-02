import json,sys
sys.path.insert(0,'/srv/dev-bulk/builds/m5n/final/src/tools/m5n'); import m5n_tok
t=m5n_tok.Tekken('/srv/dev-bulk/builds/m5n/engine/work/tekken.json')
def L(f): return {d['id']:d for d in (json.loads(l.split(' ',1)[1]) for l in open(f) if l.startswith('VJ_M5N_RESULT'))}
g,o=L(sys.argv[1]),L('/srv/dev-bulk/builds/m5n/wins/work/needle.log')
for i,d in g.items():
    p=d['prompt_tokens']; n=len(d['ids'])-1; s=t.decode(d['ids']); r=g.get(i.split('/')[0]+'/raw')
    sp=1000*n/d['decode_ms'] if n>5 else 0
    x=f"{i:16s} prompt {p:5d} prefill {1000*p/d['prefill_ms']:6.0f} tok/s  decode {sp:6.1f}"
    if '/' in i and r: x+=f" x{sp/(1000*(len(r['ids'])-1)/r['decode_ms']):.2f} {'same as raw' if r['ids']==d['ids'] else 'DIFFERS FROM RAW'}"
    if i in o:
        k=next((j for j,(a,b) in enumerate(zip(d['ids'],o[i]['ids'])) if a!=b),None); x+=f" | vs v32 chunk 4: {'same' if k is None else 'differs at '+str(k)}"
    if i.startswith('needle'): x+=' FOUND' if 'copper-lantern-42' in s else ' MISSED '+repr(s[:60])
    print(x)
    if i.endswith('/raw'): print('    ',repr(s[:150]))
