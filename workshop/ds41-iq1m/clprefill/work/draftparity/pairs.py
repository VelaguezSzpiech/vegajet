"""Card's draft against the CPU reference (original draft weights, same words) at the same places, from every kept log. A place = (text, position). Text check: words that the logs print at first differences must be the recorded ones; an arm is used only up to its own first difference from plain. Offered k words: both sides cut at k."""
import re,glob,sys; import numpy as np
from collections import defaultdict,Counter
z=np.load('/srv/dev/projects/ds41-iq1m/clprose/work/cache/all16.npz'); T={}
for k in z.files: n,f=k.split('/'); T.setdefault(n,{})[f]=z[k]
CPU={n:np.cumprod(t['lin_id'][:,:,0]==t['ids'][t['a'][:,None]+np.arange(1,6)],1).sum(1) for n,t in T.items()}
chk=Counter(); P=defaultdict(dict); src=Counter(); bad=[]
for f in sorted(glob.glob('/srv/dev/projects/ds41-iq1m/*/work/cards/*.log')):
    s=open(f,errors='replace').read(); L=f.split('/')[-4]+'/'+f.split('/')[-1][:-4]
    if 'SAMETEXT every arm' in s: continue
    end={}; plain_ok={}
    # EQUAL lines come after all arms of a prompt, in arm order; a FAIL is followed by its first difference
    for m in re.finditer(r'MEASURED SPEC-EQUAL (\S+) (\S+) equal=(\d+)/(\d+) (PASS|FAIL)(.*?)(?=MEASURED SPEC-EQUAL|MEASURED SPEC |\Z)',s,re.S):
        end.setdefault((m[1],m[2]),[]).append(int(m[3])); d=re.search(r'\(position (\d+)\): plain (\d+)',m[6])
        if d and m[2] in T:
            i=T[m[2]]['ids']; q=int(d[1]); 
            for w in (0,1):
                if q+w<len(i): chk[(w,int(i[q+w])==int(d[2]))]+=1
            plain_ok.setdefault(m[2],[]).append((q,q<len(i) and int(i[q])==int(d[2])))
    runs=defaultdict(list)
    for m in re.finditer(r'^SPEC STEP (dspark\S*) (\S+) s=(\d+) rows=(\d) keep=(\d)',s,re.M):
        k=(m[1],m[2])
        if m[3]=='1': runs[k].append([])
        if runs[k]: runs[k][-1].append((int(m[4]),int(m[5])))
    for (arm,p),R in runs.items():
        if p not in T or 'oldbody' in arm: continue
        t=T[p]; p0=int(t['a'][0])
        for n,run in enumerate(R):
            e=end.get((arm,p),[]); lim=e[min(n,len(e)-1)] if e else 0; pos=0 # words written behind the first
            for rows,keep in run:
                if rows>1 and pos+rows<lim and pos<len(CPU[p]): # all checked words lie before the first difference
                    k=rows-1; P[(p,pos)].setdefault((L,arm),(k,keep-1,min(k,int(CPU[p][pos])))); src[L]+=1
                pos+=keep
if __name__=='__main__':
    print('printed plain words against the recorded text (offset, equal): ',dict(chk))
    for g,f in (('prose',lambda n:n.startswith('prose')),('code',lambda n:n.startswith('code'))):
        for nm,sel in (('all five checked',lambda k:k==5),('fewer offered',lambda k:k<5)):
            rows=[]; 
            for (p,q),v in P.items():
                if not f(p): continue
                x=[(a,c) for k,a,c in v.values() if sel(k)]
                if x: rows.append((p,q,np.mean([a for a,_ in x]),np.mean([c for _,c in x]),len({a for a,_ in x})))
            if not rows: continue
            d=np.array([r[2]-r[3] for r in rows]); w1=np.array([(r[2]>0)*1.-(r[3]>0) for r in rows])
            print(f'{g:5} {nm:17} {len(d):4} different places: card {np.mean([r[2] for r in rows]):.2f} CPU {np.mean([r[3] for r in rows]):.2f} right words, difference {d.mean():+.3f} +- {d.std(ddof=1)/len(d)**.5:.3f}; word 1 {w1.mean():+.3f} +- {w1.std(ddof=1)/len(d)**.5:.3f}; worse {(d<0).sum()} better {(d>0).sum()}; places where card runs disagree with each other {sum(r[4]>1 for r in rows)}')
            for p in sorted({r[0] for r in rows}): e=[r[2]-r[3] for r in rows if r[0]==p]; print(f'        {p:8} {len(e):4} {np.mean(e):+.2f}',end='')
            print()
