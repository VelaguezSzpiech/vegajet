# Forecast of the kernels alone on the same steps, from the step lines of the combined run (MEASURED) minus what is not in this run: RAM wait (slots) and p8 (dmodel1/2/256 MEASURED, us per row count)
import re,sys
from statistics import mean
C='/srv/dev/projects/ds41-iq1m/clprefill/work/cards/comb'
STEP=re.compile(r'^SPEC STEP (\S+?)(?:-sametext)? \S+ s=(\d+) rows=(\d) keep=\d+ wall=([\d.]+)ms .*? ram=(\d+) ram_wait=(\d+)us',re.M)
P8={'12':[292,634,987,754,1047,1179],'256':[-78,1585,713,889,837,1166],'1m':[80,805,794,893,733,1031]}
for k in P8:
    S={}
    for f in 'ab':
        for a,s,r,w,ram,wt in STEP.findall(open(f'{C}{k}_{f}.log',errors='replace').read()): S.setdefault(a,{}).setdefault(int(r),[]).append((float(w)*1e3,int(wt)))
    A,B=S['dspark-lazy-prune-s36'],S['dspark-lazy-prune-new-s188']; n=sum(map(len,A.values())); tot=sum(x[0] for v in A.values() for x in v)
    g=0; out=[]
    for r in range(1,7):
        if r not in A or r not in B: continue
        d=mean(x[0]-x[1] for x in A[r])-mean(x[0]-x[1] for x in B[r])-P8[k][r-1]; g+=d*len(A[r]); out.append(f'{r}: {d:.0f}')
    print(k,f'mean step today {tot/n/1e3:.2f} ms; kernels alone {g/n:.0f} us per step = {100*(tot/(tot-g)-1):+.1f} % at equal steps; us by rows',', '.join(out))
