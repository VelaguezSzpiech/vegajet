"""audit.py TRACE ROWS ARM: MEASURED step split along its critical path, by part; launches on the path; matrix time and rate."""
import sys,collections,statistics as st
A=sys.argv[1:4]; src=open('/srv/dev/projects/ds41-iq1m/clattn/work/dagbase.py').read().split("if __name__")[0]
sys.argv=['d',*A]; exec(src)
def cat(k,role):
    n=k.n; r=role.get(k,'')
    if 'p2p_wait' in n: return 'waiting for another card'
    if n.startswith(('gtt_pub','p2p_pub')): return 'sending'
    if n=='kfd_memcpy_u32': return 'copies'
    if k.part=='routed': return 'routed experts'
    if r=='shared': return 'shared expert'
    if r=='q_b': return 'q_b'
    if n.startswith('dense_') or n.startswith('mixpair'): return 'q_a kv / o_a o_b ('+('front' if r=='front' else 'out')+')'
    if n.startswith('csa'): return 'attention core'
    if r in('index','compressor'): return 'index, compressor'
    return 'router' if r=='router' else 'norms, posts, prepare'
P=collections.defaultdict(list); B=collections.defaultdict(list); names=collections.Counter()
for x in res:
    N,dep,pure,role,Q,T,first,ht,by=build(x); allq=lambda q,i:True
    # path nodes again, with the same rule as span()
    e,p=span(N,dep,pure,Q,first,allq,True); M=collections.Counter(); 
    lab={}
    for k in N: lab.setdefault((k.r,k.n+(' R' if k.part=='routed' else '')),collections.Counter())[cat(k,role)]+=pure[k]
    for key,v in p.items():
        if key[0]=='x': M['gap after a launch end (host, flags)']+=v; continue
        c=lab[key]; s=sum(c.values()) or 1
        for q,w in c.items(): M[q]+=v*w/s
        names[key]+=v/len(res)
    M['host before/after']+=ht; M['first launch start']+=first; P['TOTAL path'].append(sum(M.values())); P['TOTAL measured'].append(T)
    for q,v in M.items(): P[q].append(v)
    for k in N: B[k.r,cat(k,role)].append(pure[k]/len(res)); 
    for r in (0,1,2): B[r,'launches'].append(sum(1 for k in N if k.r==r)/len(res))
for q,v in sorted(P.items(),key=lambda z:-sum(z[1])): print(f'{sum(v)/len(res):8.0f} us  {q}')
print('-- per card, own work (us per step)')
for q in sorted({q for _,q in B}): print(f'{q:44s}'+''.join(f'{sum(B[r,q]):9.0f}' for r in (0,1,2)))
print('-- path, largest'); [print(f'{v:7.0f} card {k[0]} {k[1]}') for k,v in names.most_common(26)]
