"""Same places only: right words of the card's draft against the CPU reference (original draft weights), text checked by the kept words of the steps (card's draft words that were accepted must be the recorded text)."""
import re,glob; import numpy as np
z=np.load('/srv/dev/projects/ds41-iq1m/clprose/work/cache/all16.npz'); T={}
for k in z.files: n,f=k.split('/'); T.setdefault(n,{})[f]=z[k]
tot=[]
for f in sorted(glob.glob('/srv/dev/projects/ds41-iq1m/*/work/cards/*.log')):
    s=open(f,errors='replace').read()
    if 'SPEC DRAFT pos=' not in s: continue
    D=[];S=[]
    for l in s.split('\n'):
        m=re.match(r'SPEC DRAFT pos=(\d+) .*?ids=([\d,]+) ',l)
        if m: D.append((int(m[1]),list(map(int,m[2].split(',')))))
        m=re.match(r'SPEC STEP (\S+) (\S+) s=\d+ rows=(\d) keep=(\d)',l)
        if m: S.append((m[1],m[2],int(m[3]),int(m[4])))
        m=re.match(r'MEASURED SPEC (\S+) (\S+) prompt=(\d+) tokens',l)
        if m:
            if D and m[2] in T:
                t=T[m[2]]; ids=t['ids']; p0=int(m[3]); st=[x for x in S if x[0]==m[1] and x[1]==m[2]]; pos=p0; drafts=dict(D); same=True; r=[]
                for _,_,rows,keep in st:
                    d=drafts.get(pos)
                    if d is None or pos+6>len(ids): break
                    acc=0
                    while acc<5 and d[acc]==ids[pos+1+acc]: acc+=1
                    if rows==6 and acc!=keep-1: same=False; break  # the card's text is no longer the recorded one
                    k=pos-int(t['a'][0])
                    if 0<=k<len(t['a']): c=int(np.cumprod(t['lin_id'][k,:,0]==ids[pos+1:pos+6]).sum()); r.append((pos,acc,c,d[0]==t['lin_id'][k,0,0],float(t['r0_val'][k,0]-t['r0_val'][k,1])))
                    pos+=keep
                if r: r=np.array(r); print(f.split('/')[-1][:-4],m[1][8:],m[2],f'{len(r)} places on the same text (of {len(st)}), words right card {r[:,1].mean():.2f} CPU {r[:,2].mean():.2f}; word 1 right card {(r[:,1]>0).mean():.2f} CPU {(r[:,2]>0).mean():.2f}; better/worse/equal {(r[:,1]>r[:,2]).sum()}/{(r[:,1]<r[:,2]).sum()}/{(r[:,1]==r[:,2]).sum()}'); 
                if r is not None and len(r) and 'prune' not in m[1]: tot.append(r)
            D=[];S=[]
if tot: r=np.concatenate(tot); d=r[:,1]-r[:,2]; print(f'ALL {len(r)} places: card {r[:,1].mean():.2f} CPU {r[:,2].mean():.2f} right words, difference {d.mean():+.2f} +- {d.std()/len(d)**.5:.2f}')
