import json,re,sys
raw={}
for l in open(sys.argv[1]):
    if not l.startswith('VJ_M5N_RESULT'): 
        if 'engine:' in l or 'timed out' in l: print(l.strip()[:200])
        continue
    d=json.loads(l.split(' ',1)[1]); n,k=d['id'].split('/') if '/' in d['id'] else (d['id'],'')
    r=(len(d['ids'])-1)/d['decode_ms']*1e3; steps=sum(d['k_hist'])
    if k=='raw': raw[n]=(r,d['ids'])
    same=''
    if n in raw and k!='raw':
        a,b=raw[n][1],d['ids']; m=min(len(a),len(b)); same=next((f'differs@{i}' for i in range(m) if a[i]!=b[i]),'same text')
    t,h=d.get('tried',[0]*3),d.get('hit',[0]*3)
    acc=' '.join(f'{y/x:.2f}' if x else '-' for x,y in zip(t,h))
    print(f"{n:16}{k:5}{r:7.1f} tok/s x{r/raw[n][0] if n in raw else 0:.2f}  {d['decode_ms']/max(1,steps):6.2f} ms/step {(len(d['ids'])-1)/max(1,steps):.2f} tok/step acc {acc} k{d['k_hist']} {same}")
