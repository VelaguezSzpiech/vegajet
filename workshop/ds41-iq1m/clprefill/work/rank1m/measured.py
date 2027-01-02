"""measured.py TRACE [TEXT] : the charged time of read.py by card and kernel, from the stamped steps. Same reader, same charging rule, only written down launch by launch. Times MEASURED, floors DERIVED as in read.py.
own    = the charged launch runs on card 0;  other = card 0 idle or in its wait for a peer, a launch of card 1 or 2 is charged (card 0 waits for the slower card).
launch = 3.1 us of each launch (inside the floor of read.py); above = charged time x (1 - floor / duration)."""
import sys,collections,csv
D='/srv/dev/projects/ds41-iq1m/clprefill/work/steptrace/'
def reader():
    s=open(D+'read.py').read()
    for a,b in(("T[j[2]]+=u; G[j[2]]+=","x.setdefault('Z',[]).append((j,u,fl,d,a)); T[j[2]]+=u; G[j[2]]+="),("nl=collections.Counter((j[0],j[3],j[2]) for j in J);","nl=collections.Counter((j[0],j[3],j[2]) for j in J); x['J']=J;")): assert s.count(a)==1; s=s.replace(a,b)
    g={'__name__':'read'}; exec(compile(s,'read.py','exec'),g); return g
def load(trace,text):
    g=reader(); S=[x for x in g['load'](open(trace).read().splitlines(),g['fields']())[0].values() if x['text'].startswith(text+'@')]; ex={int(r['layer']):r for r in csv.DictReader(open(g['EX']))}
    for x in S: g['step'](x,ex)
    return S,g
if __name__=='__main__':
    S,g=load(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'pn1m')
    for lab,Y in(('2 to 4 rows',[x for x in S if 2<=x['m']<=4]),('all',S)):
        n=len(Y); T=collections.defaultdict(lambda:[0.]*6); K=collections.defaultdict(lambda:[0.]*4); cnt=collections.Counter()
        for x in Y:
            for j in x['J']:
                if j[0]==0: cnt[j[2]]+=1
            seen=set()
            for j,u,fl,d,a in x['Z']:
                t=T[j[2]]; gap=u*(1-fl/d) if d>0 else 0; o=j[0]!=0; t[0]+=u; t[1 if not o else 2]+=u; t[3 if not o else 4]+=gap
                new=id(j) not in seen; seen.add(id(j)); la=min(3.1,d)*u/d if d>0 else 0; t[5]+=la; k=K[j[2],('other ' if o else 'own ')+j[1],j[7]]; k[0]+=u; k[1]+=gap; k[2]+=new; k[3]+=d*new
        print(f'== {lab}, {n} steps, ms a step\n   block                       charged | on card 0 | waiting for a slower card | gap on card 0 | gap on the slower card | 3.1 us of the launches, in the floor | launches on card 0')
        for b,t in sorted(T.items(),key=lambda q:-q[1][3]-q[1][4]): print(f'   {b:28s}'+' '.join(f'{v/n/1e3:8.2f}' for v in t)+f'   {cnt[b]/n:7.1f}')
        for b in('routed gate/up','posts, state mix, prepare','attention matrices','routed Down','index','attention core'):
            print('  --',b)
            for k,v in sorted(((k,v) for k,v in K.items() if k[0]==b),key=lambda q:-q[1][1])[:16]: print(f'     {k[1]:46s} items {k[2]:7d}: charged {v[0]/n/1e3:6.3f} gap {v[1]/n/1e3:6.3f} ms a step, {v[2]/n:6.1f} launches of {v[3]/v[2]:6.1f} us')
