"""own1_read.py LOG   the reading rule in the head of own1.sh, as a program; written before the run"""
import re,sys,statistics as st
T=open(sys.argv[1],errors='replace').read(); R={}; P={}
for m in re.finditer(r'MEASURED ced arm=(\d+) set=(\w+) replay=384 dot8=(\w+) n=1200 tiles=1 round=(\d+) wall=([\d.]+)(.*)',T):
    if int(m[4])==0: continue
    R.setdefault(int(m[4]),{})[int(m[1])]=float(m[5])
    for k,v in re.findall(r'(start|engram|handover)=([\d.]+)',m[6]): P.setdefault((int(m[1]),k),[]).append(float(v))
full=[r for r in sorted(R) if len(R[r])==6]
same={int(a) for a in re.findall(r'arm=(\d+) set=\w+ replay=384: last logits and 64 following steps identical',T)}
bad=[l for l in T.splitlines() if 'differ' in l and 'difference' not in l]
print('bits:', 'PASS, arms 1, 2 = 0 and 4, 5 = 3' if same=={1,2,4,5} and not bad else f'NOT SHOWN, identical arms {sorted(same)} {bad[:2]}')
print('complete rounds:',len(full))
if len(full)<3: print('NO RESULT: fewer than 3 complete rounds'); sys.exit(1)
for a in range(6):
    v=st.median(R[r][a] for r in full); print(f'arm {a}: MEASURED {v:.1f} ms = {1.2e6/v:.0f} tok/s | '+' '.join(f'{k} {st.median(P[a,k]):.1f}' for k in ('start','engram','handover') if (a,k) in P))
for a,b,name,fc,lim in ((1,0,'float 8000',15.3,8),(2,1,'float 10000+20000',26,10),(2,0,'float all',42,21),(4,3,'1fe 8000',40.6,20),(5,4,'1fe 10000+20000',26,10),(5,3,'1fe all',67,33)):
    d=[R[r][b]-R[r][a] for r in full]; m=st.median(d)
    print(f'{name:18s} gain {m:6.1f} ms (rounds {" ".join(f"{x:.1f}" for x in d)}), forecast {fc}: '+('REFUTED' if m<lim else 'SETTLED' if m>=10 and min(d)>0 else 'OPEN, stays off'))
