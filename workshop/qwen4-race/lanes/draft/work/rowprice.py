"""DERIVED critical path secants from 118K, not causal marginal timings."""
from pathlib import Path
import csv
from roundsim import step_ms, draft_ms, unique, row, expert, chat, check
p=Path(__file__).resolve().parents[3]/'swarm/mri'
parts={}
for r in csv.DictReader(open(p/'trace_parts.csv')):
    if r['context']!='118K' or r['drafts']!='0' or r['chats'] not in ('16','30'): continue
    parts.setdefault(r['part'],{})[int(r['chats'])]=float(r['critical_path_us'])
sec={name:(v[30]-v[16])/14 for name,v in parts.items()}
groups={'matrix':['mix in, attention','mix in, experts','mix in, head','head','router','linear in','linear out','full in','full out'],
        'experts':['experts up','experts down'], 'state':['linear state'],
        'exchange':['exchange, attention','exchange, experts'],
        'attention':['scores','values','index scan','full store','select'],
        'rest':['ngram','begin','pick']}
assert set(sum(groups.values(),[]))==set(parts)
print('DERIVED us per additional row (adding chats):')
for key,names in groups.items():
    print('%10s %6.2f'%(key,sum(sec[n] for n in names)),', '.join('%s %.2f'%(n,sec[n]) for n in names))
print('total %.2f'%(sum(sec.values())))
c=30
r0=step_ms(c,c,unique(c));du=expert*(unique(30)-unique(16))/14
print('fit plain secant (ms) %.4f = %.4f rows + %.4f chats + %.4f occupancy'%(row+chat+du,row,chat,du))
print('measured secant minus fit occupancy and chat terms %.4f ms (not identified by part)'%(sum(sec.values())/1000-chat-du))
# Regress every component on exactly the same design; OLS is linear in y.
from roundsim import fit, np
import contextlib, io
design={}
with contextlib.redirect_stdout(io.StringIO()):fit(design)
keys=list(design);m=np.array(list(design.values()));X=m[:,:-1];ys={}
for r in csv.DictReader(open(p/'trace_layers.csv')):
    if r['context']!='118K' or r['layer']=='40':continue
    y=ys.setdefault(r['part'],np.zeros(len(keys)))
    y[keys.index((r['chats'],r['drafts']))]+=float(r['critical_path_us'])
ys['other/host']=m[:,-1]*1000-sum(ys.values())
print('DERIVED decomposition of row coefficient using all 9 shapes; residual includes host & trace discrepancy')
for g,names in {**groups,'state':groups['state']+['linear conv','linear norm'],'other':['other/host','undo']}.items():
    coeff={k:np.linalg.lstsq(X,ys[k],rcond=None)[0][1] for k in names}
    print('%10s %6.2f'%(g,sum(coeff.values())),', '.join('%s %.2f'%(k,v) for k,v in coeff.items()))
print('DERIVED 30 -> 60 check, launch+replay, break-even all-in incremental and non-U ms per row')
for p in (.65,.80):
    d=draft_ms(c*(1+p))
    for key,u in [('window',unique(60)),('single',256*(1-(31/32)**60))]:
        de=expert*(u-unique(c))/c
        budget=(p*r0-check-d)/c
        self_consistent=(p*(r0-row*c)-check-d-c*de)/(c*(1-p))
        print('%s p=%.2f plain %.3f V %.3f draft %.3f U increment/row %.4f current %.4f budget %.4f non-U budget %.4f need %.4f self-consistent r %.4f'%(key,p,r0,check,d,de,row+de,budget,budget-de,row+de-budget,self_consistent))
    for baseline in (29.2,31.0):
        print('  B %.1f all-in row limit %.4f incl verify overhead %.4f'%(baseline,(p*baseline-check-d)/c,(p*baseline-d)/c))
