#!/usr/bin/env python3
"""Fluid timeline of one decode step. Each launch = (bytes B, own latency L). Alone it takes L + B/BW (that is how L is read from the trace).
Side by side: latencies run in parallel, the card's bandwidth is shared evenly among launches that still read (after their L has passed).
Dependent launches in sequence. OV = extra us per launch that waits on a signal instead of the barrier bit."""
import csv,sys
BW=862.; T={}
for r in csv.DictReader(open('base8.tsv'),delimiter='\t'):
    T.setdefault(int(r['layer']),{})[r['block']]=(float(r['step_us']),float(r['floor_us']))
sparse=lambda l:l==0 or l%4==1
def g(l,b):
    v=[x for k,x in T[l].items() if k.startswith(b)]
    if v: return v[0]
    m=[g(k,b) for k in range(2,42) if sparse(k)==sparse(l) and any(x.startswith(b) for x in T[k])]
    return tuple(sum(x)/len(x) for x in zip(*m))
BG={'gate','shared','shdown'}; W=0.25; GAP=0.   # background launches get the weight W of the bandwidth; GAP: us taken off every launch
def fluid(tasks,ov=0.):
    """tasks: name -> (L, readus, [deps]). returns end times"""
    st={n:[max(.8,L-GAP),r] for n,(L,r,_) in tasks.items()}; end={}; t=0.; started=set(); 
    while len(end)<len(tasks):
        act=[n for n in tasks if n not in end and all(d in end for d in tasks[n][2])]
        for n in act:
            if n not in started: started.add(n); st[n][0]+= ov if tasks[n][2] else 0.
        lat=[n for n in act if st[n][0]>1e-9]; rd=[n for n in act if st[n][0]<=1e-9]
        for n in rd:
            if st[n][1]<=1e-9: end[n]=t
        rd=[n for n in rd if n not in end]
        if len(lat)+len(rd)==0: continue
        w={n:(W if n in BG else 1.) for n in rd}; tot=sum(w.values()) or 1.
        dt=min([st[n][0] for n in lat]+[st[n][1]*tot/w[n] for n in rd])
        for n in lat: st[n][0]-=dt
        for n in rd: st[n][1]-=dt*w[n]/tot
        t+=dt
    return max(end.values()),end
S64={16:9.6,22:8.2,18:8.7,21:7.4,23:2.1}
fmt=lambda l:16 if l<=5 else 22 if l<=15 else 18 if l<=18 else 21 if l<=29 else 23
def layer(l,o):
    """o: set of switches"""
    t={}; f=lambda b:g(l,b); k=lambda b:(max(0.,f(b)[0]-f(b)[1]),f(b)[1])
    site=lambda b:(max(1.,f(b)[0]-1.55-(0.45 if 'lines' in o else 0)-(o_site if 'site' in o else 0)),0.)
    t['site_a']=(*site('site_attn'),[])
    a=k('q_a+kv_a'); n=k('query_norm'); qb=k('q_b'); kb=k('k_b'); at=k('attend+gate'); v=k('values'); out=k('out')
    gate=(3.0,10.66 if sparse(l) else 18.3); core=((4.5,0.6) if sparse(l) else (6.0,3.7))
    if 'ov' in o:
        t['gate']=(*gate,['site_a']); t['in4']=(*a,['site_a'])
        if 'lin' in o: t['qk']=(qb[0]+1.5,qb[1]+kb[1],['in4']); p='qk'
        else: t['norm']=(*n,['in4']); t['q_b']=(*qb,['norm']); t['k_b']=(*kb,['q_b']); p='k_b'
        t['core']=(*core,[p]); t['values']=(*v,['core','gate']); t['out']=(*out,['values'])
    else:
        t['in4']=(*a,['site_a'])
        if 'lin' in o: t['qk']=(qb[0]+1.5,qb[1]+kb[1],['in4']); p='qk'
        else: t['norm']=(*n,['in4']); t['q_b']=(*qb,['norm']); t['k_b']=(*kb,['q_b']); p='k_b'
        t['core']=(*at,[p]); t['values']=(*v,['core']); t['out']=(*out,['values'])
    t['site_f']=(*site('site_ffn'),['out'])
    if l==0: t['dense']=(9.6,52.5,['site_f']); return t
    gu=k('expert_gate/up'); gu=(max(2.5,gu[0]-(S64[fmt(l)] if 's64' in o else 0)),gu[1]); dn=k('expert_down'); fo=k('ffn_out')
    if 'ov' in o:   # routed rows and choice first; shared gate/up, shared down beside the experts
        t['rows']=(3.8,3.2,['site_f']); t['shared']=(4.0,3.8,['site_f']); t['pick']=(7.3,0.,['rows'])
        t['gu']=(*gu,['pick']); t['down']=(*dn,['gu']); t['shdown']=(3.5,1.9,['shared']); t['up']=(3.5,5.8,['down','shdown'])
    else:
        t['ffnin']=(20.2-6.98,6.98,['site_f']); t['gu']=(*gu,['ffnin']); t['down']=(*dn,['gu']); t['up']=(*fo,['down'])
    return t
o_site=0.
REST=sum(v[0] for b,v in T[-1].items())+sum(T[l][b][0] for l in T for b in T[l] if l>=0 and b.split('_')[0] in('engram','close','begin','inputs','act') )
def step(o,ov=0.):
    s=REST
    for l in range(42): s+=fluid(layer(l,o),ov)[0]
    return s
if __name__=='__main__':
    b=step(set()); print(f'rest {REST:.0f}  base model {b:.0f} (MEASURED token to token 8166)')
    allp={'s64','lin','lines'}
    for n,o,ov,gap in [('today',set(),0,0),('proven parts of other lanes (s64, lin, lines)',allp,0,0),
        ('  + launches 0.2 us shorter',allp,0,.2),('  + launches 0.4 us shorter',allp,0,.4),('  + launches 0.8 us shorter (arguments in registers)',allp,0,.8),
        ('  + 0.4, side by side, wait 0.5 us',allp|{'ov'},.5,.4),('  + 0.4, side by side, wait 1.0 us',allp|{'ov'},1,.4),('  + 0.8, side by side, wait 0.5 us',allp|{'ov'},.5,.8),
        ('today + launches 0.4 us shorter',set(),0,.4),('today + 0.4 + side by side, wait 0.5',{'ov'},.5,.4)]:
        GAP=gap; x=step(o,ov); print(f'{n:52s} {x:6.0f}  {x-b:+6.0f}  {1e6/x:5.1f} tok/s')
    GAP=.4
    for l in (14,9):
        e=fluid(layer(l,allp|{'ov'}),.5)[1]; print(l,'sparse' if sparse(l) else 'window',' '.join(f'{n}={x:.1f}' for n,x in sorted(e.items(),key=lambda z:z[1])))
    GAP=0.
    n=sum(len(layer(l,set())) for l in range(42)); L=sum(max(0,a) for l in range(42) for a,_,_ in layer(l,set()).values()); print('launches in the model',n,'sum of latencies',round(L))
