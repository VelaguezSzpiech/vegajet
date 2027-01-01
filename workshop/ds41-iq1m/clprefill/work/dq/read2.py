"""read2.py LOG   the reading rule of dqcard2.sh as a program, written before the run. Exit 0 = kept, 1 = refuted, 2 = no result"""
import re,sys,os
os.chdir(os.path.dirname(os.path.abspath(__file__))); t=open(sys.argv[1] if os.path.isabs(sys.argv[1]) else '../'+sys.argv[1],errors='replace').read()
import pass2 as P
R={(o,int(m)):(float(a),float(b)) for o,m,a,b in re.findall(r'MEASURED (\S+) rows=(\d) pairs=\d+ today=([\d.]+) .*? p8=([\d.]+) ',t)}
v=re.findall(r'^VERIFY (\S+) rows=(\d) (first|after) .*diff=(\d+) nan=(\d+) bitEq=(\d) (\w+)',t,re.M); need={(o,str(m),w) for o in P.M for m in range(1,7) for w in ('first','after')}
bad=[x for x in v if x[3]!='0' or x[4]!='0' or x[5]!='1' or x[6]!='PASS']; fault=re.search(r'fault|GPU hang',re.sub(r'(?i)no (memory )?fault|fault_gate|fault gate','',t),re.I)
if bad or fault: print('REFUTED: bits or fault',bad[:3],fault and fault[0]); sys.exit(1)
if {x[:3] for x in v}!=need or len(R)!=18: print('NO RESULT: incomplete run',len(v),len(R)); sys.exit(2)
for m in range(1,7): print(f'{m} rows, card 0, us per layer: today {sum(R[o,m][0] for o in P.M):.1f} new {sum(R[o,m][1] for o in P.M):.1f}'+(' (information only: live o_a + o_b run joined)' if m==1 else ''))
T={o:[R[o,m][0] for m in range(2,7)] for o in P.M}; N={o:[R[o,m][1] for m in range(2,7)] for o in P.M}
p,mix=P.per_pass(lambda m:P.layer(m,T=T,NEW=N)); print('DERIVED from the times of this run, us per pass: '+' '.join(f'{m} rows {x:.0f}' for m,x in p.items())+f' | mix 9/20/12/8/4: {mix:.0f}')
slow=[m for m in (5,6) if sum(R[o,m][1] for o in P.M)>=sum(R[o,m][0] for o in P.M)]
ok=mix>=1000 and not slow; print('KEPT' if ok else 'REFUTED: '+'; '.join(([f'{mix:.0f} us per pass, below 1000'] if mix<1000 else [])+([f'{slow} rows not faster than today'] if slow else []))); sys.exit(not ok)
