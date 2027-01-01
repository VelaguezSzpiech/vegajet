#!/usr/bin/env python3
"""extract.py TRACE ROWS ARM OUT.json   one step of the ds41 trace: exact split of the step (walk of clmri's vj_step_crit), role of every launch (clattn dagbase), mean start and length per launch."""
import sys,json,collections,statistics as st,io,contextlib
R='/srv/dev/projects/ds41-iq1m/'; f,rows,arm,out=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
C=R+'clmri/src/tools/vj_step_crit.py'; src=open(C).read()
a="def add(w,a,b,l,r):"; b="seg.append((a,b,r,l,w))"; assert src.count(a)==1 and src.count(b)==1
src=src.replace(b,"seg.append((a,b,r,l,w,cur_k[0]))").replace(a,"cur_k=[None]\n    def add(w,a,b,l,r):")
s2=src.replace("n+=1; tag=","cur_k[0]=k; n+=1; tag=",1); assert s2!=src
s3=s2.replace("add('parallel launch',p.s,t","cur_k[0]=p; add('parallel launch',p.s,t"); assert s3!=s2; s2=s3
import tempfile,os; t=tempfile.NamedTemporaryFile('w',suffix='.py',delete=False); t.write(s2); t.close()
d=open(R+'clattn/work/dagbase.py').read().split("if __name__")[0]; assert C in d; d=d.replace(C,t.name)
sys.argv=['d',f,str(rows),str(arm)]; exec(d); os.unlink(t.name)
FB={}   # end of the Engram work: the first flow_begin of a card in layer 0
SEARCH=('wave','idx','digit','hist','emit','count','scan','radix','cut_','long_','list_','merge','collapse_l')
def cat(k,role):
    n=k.n; r=role.get(k,'')
    if n.startswith('engram'): return 'engram'
    if k.layer==0 and k.part=='chain' and n.startswith('dense_') and k.i<FB[id(role)][k.r]: return 'engram'
    if k.r and k.part=='chain' and n.startswith(SEARCH): return 'index'
    if k.part=='routed' and k.layer==39 and (n.startswith('dense') or n.startswith(('collapse','post','engram'))): return 'head'
    if 'p2p_wait' in n: return 'wait'
    if n.startswith(('gtt_pub','p2p_pub')): return 'send'
    if n=='kfd_memcpy_u32': return 'copy'
    if k.part=='routed': return 'gate_up' if n.startswith('gu') else 'down' if n.startswith('down') else 'exp_other'
    if r=='shared': return 'shared'
    if r=='q_b': return 'q_b'
    if n.startswith(('dense_','mixpair')): return 'front' if r=='front' else 'o_ab'
    if n.startswith('csa'): return 'attn'
    if r in ('index','compressor'): return 'index'
    return 'router' if r=='router' else 'post'
S=len(res); path=collections.Counter(); pl=collections.Counter(); why=collections.Counter(); L={}; T=[]; ker=collections.Counter()
for x in res:
    (t,acc,perl,seg),M,marks,Q=x; T.append(t); N,dep,pure,role,*_=build(x); FB[id(role)]={r:min(k.i for k in N if k.r==r and k.n=='flow_begin_m6') for r in (0,1,2)}
    for a,b,r,l,w,k in seg:
        h=w.split()[0].rstrip(':')
        if h=='host' or r=='H': c='host'
        elif h=='flag': c='flag'
        elif h=='gap': c='gap'
        else: c=cat(k,role)
        path[c]+=(b-a)/S; pl[c,l if 0<=l<40 else -1]+=(b-a)/S; why[c,w]+=(b-a)/S
    for r,q in Q.items():
        i=collections.Counter()
        for k in q:
            if k.s is None: continue
            key=(r,k.layer,k.part,i[k.layer,k.part]); i[k.layer,k.part]+=1
            e=L.setdefault(key,dict(n=k.n,c=set(),s=[],d=[],p=[])); assert e['n']==k.n,(key,e['n'],k.n)
            e['c'].add(cat(k,role)); e['s'].append(k.s); e['d'].append(k.e-k.s); e['p'].append(pure[k])
assert all(len(v['s'])==S for v in L.values()), 'launch list differs between steps'
assert abs(sum(path.values())-sum(T)/S)<1
assert all(len(v['c'])==1 for v in L.values())
m=lambda v:round(st.mean(v),2)
json.dump(dict(trace=f,rows=rows,arm=arm,steps=S,step=round(sum(T)/S,1),path={k:round(v,1) for k,v in path.items()},pl=[[k,l,round(v,2)] for (k,l),v in pl.items()],why=[[c,w,round(v,1)] for (c,w),v in why.most_common()],
  launches=[[r,l,p,i,v['n'],min(v['c']),m(v['s']),m(v['d']),m(v['p'])] for (r,l,p,i),v in sorted(L.items())]),open(out,'w'))
print(out,'steps',S,'step',round(sum(T)/S),'launches',[sum(1 for k in L if k[0]==r) for r in (0,1,2)],{k:round(v) for k,v in path.most_common()})
