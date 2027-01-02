import json,re,glob,os,numpy as np
def res(f):
    return [json.loads(l[l.index('{'):]) for l in open(f) if 'VJ_M5N' in l]
for f in ['real.log','tp3full.log','multi.log','prof_base.log','prof_wins.log','prof_tp3.log']:
    for j in res(f):
        n=len(j['ids'])-1; print(f,j['id'],n,'%.3f ms/t'%(j['decode_ms']/max(n,1)),'prefill/tok %.3f'%(j['prefill_ms']/j['prompt_tokens']),hash(tuple(j['ids']))%99999,len(set(j['ids'])))
    m=[float(x) for x in re.findall(r'margin ([\d.]+)',open(f).read())]; print('  margins',len(m),np.percentile(m,[0,5,50]) if m else '')
a,b=res('prof_base.log')[0]['ids'],res('prof_wins.log')[0]['ids']
k=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),None); print('diverge',k)
for f in ['prof_base.log','prof_wins.log']:
    print(f,[l.strip() for l in open(f) if l.startswith('step')][max(0,(k or 0)-3):(k or 0)+3])
L='/srv/dev-bulk/builds/m5n/mtp-prefill/work/ref40/'
print(open(L+'run.json').read())
w=[]
for p in sorted(glob.glob('got_wins/*.npy')):
    n=os.path.basename(p); g=np.load(p).astype(np.float64)
    if not os.path.exists(L+n): print('noref',n); continue
    r=np.load(L+n).astype(np.float64); 
    if n.endswith('router_ids.npy'):
        print(n,g.shape,'set match',np.mean([len(set(x)&set(y))/10 for x,y in zip(g,r)]),'exact',(g==r).mean()); continue
    g=g.reshape(-1,g.shape[-1]);r=r.reshape(g.shape)
    c=(g*r).sum(1)/np.sqrt((g*g).sum(1)*(r*r).sum(1)); e=np.linalg.norm(g-r,axis=1)/np.linalg.norm(r,axis=1); w.append((c.min(),n))
    print(n,g.shape,'mincos %.5f meancos %.5f maxrel %.4f normratio %.4f..%.4f'%(c.min(),c.mean(),e.max(),*(lambda q:(q.min(),q.max()))(np.linalg.norm(g,axis=1)/np.linalg.norm(r,axis=1))))
print(sorted(w)[:6],len(w))
