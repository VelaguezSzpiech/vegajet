import sys,re,glob
from pathlib import Path
P='/srv/dev/projects/ds41-iq1m/main/work/cards/'; t,pos=sys.argv[1:3]
arms={'A':{},'B':{}}; ex={'A':[0,0],'B':[0,0]}
for f in sorted(glob.glob(f'{P}cl_{t}_{pos}_*.log')+glob.glob(str(Path(__file__).parent/f'cards/cl_{t}_{pos}_*.log'))):
    a=f[-5]; s=open(f,errors='replace').read()
    if 'prefill comparison PASS' not in s or 'peak memory' not in s or 'FAIL' in s or 'QUARANTINE' in s:
        sys.exit(f'incomplete or failed arm: {f}')
    widths={int(m) for m in re.findall(r'EXACT m=(\d+) .*PASS',s)}
    if widths!=({6} if int(pos)>448 else {1,2,3,4,6}): sys.exit(f'incomplete exact check: {f}')
    spreads=re.findall(rf'SPREAD m=(\d) pos={int(pos)} reps=41 min=\S+ p25=([\d.]+) median=([\d.]+) p75=([\d.]+)',s)
    if sorted(m for m,*_ in spreads)!=list('12346'): sys.exit(f'incomplete 41-rep sweep: {f}')
    for m,lo,med,hi in spreads:
        arms[a].setdefault(int(m),[]).append((float(lo),float(med),float(hi)))
    ex[a][0]+=len(re.findall(r'EXACT .*PASS',s)); ex[a][1]+=len(re.findall(r'EXACT .*FAIL',s))
if not arms['A'] or len(arms['A'][1])!=len(arms['B'].get(1,[])): sys.exit('missing or unpaired arms')
avg=lambda v,i:sum(x[i] for x in v)/len(v)
for m in sorted(arms['A']):
    a,b=arms['A'][m],arms['B'].get(m)
    if not b: print(pos,m,'no B'); continue
    v='FASTER' if avg(b,2)<avg(a,0) else 'SLOWER' if avg(b,0)>avg(a,2) else 'same'
    print(f'pos={pos} m={m} A {avg(a,1):.2f} [{avg(a,0):.2f}-{avg(a,2):.2f}] B {avg(b,1):.2f} [{avg(b,0):.2f}-{avg(b,2):.2f}] {avg(b,1)-avg(a,1):+.2f} {v}  runs A={[x[1] for x in a]} B={[x[1] for x in b]}')
print(f'exact pos={pos} A pass/fail {ex["A"]} B {ex["B"]}')
