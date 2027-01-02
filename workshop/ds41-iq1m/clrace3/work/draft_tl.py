#!/usr/bin/env python3
"""draft_tl.py LOG TIMELINE   where one draft spends its time (host marks + every launch of the three cards), and whether the two ways of
choosing the words agree. All numbers from the run are MEASURED; launches carry a completion signal in the timeline, so gaps are a little too long."""
import re, sys, collections as C
from statistics import mean
def load(tl):
    M=C.defaultdict(dict); K=C.defaultdict(dict); P=C.defaultdict(list)
    for l in open(tl):
        f=l.rstrip('\n').split('\t')
        if f[0]=='M': M[int(f[1])][f[3]]=int(f[4])
        elif f[0]=='C': K[int(f[1])][int(f[2])]=tuple(map(int,f[3:7]))
        elif f[0]=='P' and f[4]!='BARRIER': P[int(f[1]),int(f[2])].append((f[4],int(f[9]),int(f[10]),int(f[11]),int(f[5])))
    return M,K,P
def main(log,tl):
    arm={}; words=C.defaultdict(dict); name=None; order=[]
    for l in open(log,errors='replace'):
        m=re.search(r'SPEC DRAFT pos=(\d+) timeline=(-?\d+) ids=(\S+) margins=(\S+) failed=(\d+)',l)
        if m: order.append((int(m[1]),int(m[2]),m[3],m[4],int(m[5])))
        m=re.search(r'MEASURED SPEC (dspark-depth-5-early\S*) (\S+) prompt',l)
        if m:
            for p,t,i,g,x in order:
                words[m[2]].setdefault(m[1],{})[p]=(i,g,x)
                if t>=0: arm[t]=(m[1],m[2])
            order=[]
        if re.search(r'MEASURED SPEC(-EQUAL|-TIE| tool| draft cost| \S+ \S+ prompt)',l): print(l.rstrip()[:260])
    bad=n=0; mg=0.
    for text,a in words.items():
        v=list(a.values())
        if len(v)!=2: continue
        for p in sorted(set(v[0])&set(v[1])):
            n+=1; bad+=v[0][p][0]!=v[1][p][0]
            if v[0][p][0]!=v[1][p][0]: print(f'WORDS DIFFER {text} pos {p}: {v[0][p]} | {v[1][p]}')
            mg=max(mg,max(abs(float(x)-float(y)) for x,y in zip(v[0][p][1].split(','),v[1][p][1].split(','))))
        print(f'{text}: failed shortlists per draft',{k:round(mean(x[2] for x in d.values()),2) for k,d in a.items()})
    print(f'MEASURED words of the draft: {n-bad} of {n} drafts the same in both arms, largest margin difference {mg:.3f}')
    MK,CK,PK=load(tl); by=C.defaultdict(list)
    for s in MK: by[arm.get(s,('?','?'))].append(s)
    for (a,t),ss in sorted(by.items(),key=lambda x:min(x[1])):
        ss=[s for s in ss if all((s,r) in PK for r in range(3))]
        if not ss: continue
        rows=[]; ker=C.defaultdict(lambda:C.defaultdict(float)); cnt=C.Counter()
        for s in ss:
            m=MK[s]; t0=m['begin']; ends=[];starts=[];busy=[]
            for r in range(3):
                g0,h0,g1,h1=CK[s][r]; f=lambda g:h0+(g-g0)*(h1-h0)/(g1-g0)
                q=sorted((f(b),f(e),k) for k,_,b,e,_ in PK[s,r]); u=0;last=0
                for b,e,k in q:
                    ker[k][r]+=(e-b)/1e3/len(ss); cnt[k]+=r==0
                    u+=max(0,e-max(b,last)); last=max(last,e)
                starts.append(q[0][0]); ends.append(last); busy.append(u/1e3)
            rows.append([(m.get('enqueued',t0)-t0)/1e3,(m.get('commit over',t0)-t0)/1e3,(min(starts)-t0)/1e3,(max(ends)-t0)/1e3,(m.get('cards over',m['end'])-t0)/1e3,*busy,*[(e-b)/1e3 for b,e in zip(starts,ends)]])
        z=[mean(x) for x in zip(*rows)]
        print(f'\n{a} {t}: {len(ss)} drafts, MEASURED mean us after the start: enqueued {z[0]:.0f}, commit over {z[1]:.0f}, first launch {z[2]:.0f}, last launch ends {z[3]:.0f}, host knows {z[4]:.0f}')
        print('  cards 0/1/2: launches run '+' / '.join(f'{x:.0f}' for x in z[5:8])+', from first to last '+' / '.join(f'{x:.0f}' for x in z[8:11])+' (difference = gaps)')
        for k,v in sorted(ker.items(),key=lambda x:-max(x[1].values()))[:28]:
            print(f'  {k:44s} x{cnt[k]/len(ss):5.1f}  '+' '.join(f'{v[r]:7.1f}' for r in range(3)))
if __name__=='__main__': main(*sys.argv[1:3])
