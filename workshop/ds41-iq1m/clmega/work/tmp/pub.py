import sys,collections,importlib.util,io,contextlib
# list chain packet names after second post, per layer, for each trace
src=open('../../clmri/src/tools/vj_step_crit.py').read().split("\nres=[]")[0]
for p in (16,1200):
  for m in (1,6):
    sys.argv=['x',f'traces/mega6-trace.p{p}.tsv',str(m)]
    ns={}; exec(src,ns)
    cnt=collections.Counter()
    for (s,mm),S in ns['steps'].items():
        if mm!=m: continue
        M,marks,Q=ns['load'](S)
        for r in Q.values():
            for k in r: k.n=k.n.removesuffix('@vram')
        by,nl=ns['link'](M,marks,Q)
        for l in range(nl):
            c=by[0,l,'chain']; posts=[k.i for k in c if k.n in ns['POST']]
            tail=tuple(k.n for k in c if len(posts)>1 and k.i>posts[-1])
            cnt[(s//1000,len(posts),tail)]+=1
    print(p,m,len(ns['steps']))
    for k,v in cnt.most_common(14): print('  ',v,k)
print("=== full chains")
for p in (16,):
  for m in (1,6):
    sys.argv=['x',f'traces/mega6-trace.p{p}.tsv',str(m)]
    ns={}; exec(src,ns)
    S=ns['steps'][(3,m)]; M,marks,Q=ns['load'](S)
    print('marks',{k:len(v) for k,v in marks.items()})
    by,nl=ns['link'](M,marks,Q)
    for l in (0,5):
        print('L',l,'ce %.1f hr %.1f rs %.1f'%(marks['chain_enqueued'][l],marks['host_ready'][l],marks['routed_submitted'][l]))
        for part in('chain','routed'):
            for r in (0,1,2):
                print(m,r,part,[(k.i,k.n,round(k.s,1),round(k.e,1),'b%d'%(k.hdr>>8&1)) for k in by[r,l,part]])
