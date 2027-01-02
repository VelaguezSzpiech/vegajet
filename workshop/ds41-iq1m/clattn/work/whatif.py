#!/usr/bin/env python3
"""whatif.py TRACE ROWS: step from true dependencies and queue order (dag.py of clmega) with changed launch times."""
import sys,collections,statistics as st
F,R=sys.argv[1],int(sys.argv[2]); sys.argv=['d',F,str(R),'0']; exec(open('/srv/dev/projects/ds41-iq1m/clattn/work/dagbase.py').read())
C=collections.OrderedDict(); allq=lambda q,i:True
def cs(d): return lambda k,v:max(v-d,3.) if k.n.startswith('csa_m') else v
def copy_y(k): return k.r>0 and k.part=='chain' and k.n=='kfd_memcpy_u32' and role[k]=='wait'
S=[('csa -%d'%d,cs(d)) for d in (5,8,10,13,16)]
S+=[('y copy of cards 1,2 -3',lambda k,v:max(v-3.,.8) if copy_y(k) else v),
 ('state_prepare -3',lambda k,v:v-3 if k.n in('state_prepare','prepare_m6') else v),
 ('router -4',lambda k,v:v-4 if role.get(k)=='router' else v),
 ('post_y -4',lambda k,v:v-4 if k.n.startswith('post_y') else v),
 ('mixpair_qa -5',lambda k,v:v-5 if k.n=='mixpair_qa' else v),
 ('mixpair_gu -5',lambda k,v:v-5 if k.n=='mixpair_gu' else v),
 ('p2p_pub -3',lambda k,v:max(v-3,.5) if k.n=='p2p_pub_m6' else v),
 ('gtt_pub routed -3',lambda k,v:max(v-3,.5) if k.n=='gtt_pub_m6' and k.part=='routed' else v),
 ('task copy = 0.5',lambda k,v:.5 if k.part=='routed' and k.n=='kfd_memcpy_u32' and k.layer<39 and role[k]!='side' else v),
 ('last copy(side) = 0.5',lambda k,v:.5 if role.get(k)=='side' else v),
 ('csa -10 + y copy -3',lambda k,v:max(v-3.,.8) if copy_y(k) else cs(10)(k,v)),
 ('all dense -10%',lambda k,v:.9*v if k.n.startswith('dense_') else v)]
o=collections.defaultdict(list)
for x in res:
    N,dep,pure,role,Q,T,first,ht,by=build(x)
    o['base'].append(span(N,dep,pure,Q,first,allq)[0]+ht); o['measured'].append(T)
    for n,f in S: o[n].append(span(N,dep,{k:f(k,v) for k,v in pure.items()},Q,first,allq)[0]+ht)
b=st.mean(o['base'])
for n,v in o.items(): print(f'{st.mean(v):8.0f} {st.mean(v)-b:+7.0f}  {n}')
