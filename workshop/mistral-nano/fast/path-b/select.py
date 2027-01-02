from pathlib import Path
import csv,hashlib,json
w=Path(__file__).parent
def sha(p):
 return hashlib.sha256((w/p).read_bytes()).hexdigest()
selection={}
def add(p,s,i,c,h):
 assert p.name not in selection
 selection[p.name]=dict(object=str(p),sha=sha(p),checks=dict(strict=s,iron=i,cpu=c,card=h))
rows=list(csv.DictReader((w/'results/wide.tsv').open(),delimiter='\t'))
assert len(rows)==33 and all(bool(int(row['select']))==((int(row['M'])<={2:12,3:10,0:7}[int(row['prefix'])])) for row in rows)
for m in range(2,13):
 path=Path(f'tile/s8/co{m}/long20_wide{m}.co')
 gate='tile/s8/'+('compile12.log' if m==12 else f'shape{m}.log')
 num=0 if m in (4,8,12) else 1 if m in (2,3,5,6) else 2
 with (w/f'results/wnatB{num}.log').open() as fp:
  timings=[l for l in fp if l.startswith(f'M={m} ') and 'guards exact 41 pairs median us' in l]
 assert len(timings)==3
 for op in (0,2,3):
  assert sha(path) in (w/f'tile/ledger/native-{m}-8-{op}.sha256').read_text()
 add(path,[gate,'PASS(<=40',1],[gate,'1 of 1 functions',1],
  [f'tile/ledger/native-{m}-8-2.log',f'M={m} N=64 S=8 route=0 CPU/control/new+guards exact',1],
  [f'results/wnatB{num}.log',f'M={m} N=6144 S=8 route=0 CPU/control/new+guards exact 41 pairs',1])
for m in (2,3,4,9):
 path=Path(f'fold/co{m}/long20_fold{m}.co')
 gate=f'fold/shape{m}.log'
 num=0 if m==4 else 1 if m<=3 else 2
 assert sha(path) in (w/f'fold/ledger/{m}-512.sha256').read_text()
 add(path,[gate,'PASS(<=40',1],[gate,'1 of 1 functions',1],
  [f'fold/ledger/{m}-512.log',f'M={m} N=256 K=512 R=',1],
  [f'results/pbfold{num}.log',f'M={m} N=3072 K=512 R=',1])
p=Path('cep/co/long20_collapse_ep.co')
assert sha(p)==sha(Path('cep/co/ep.co'))
assert all(sha(p) in (w/f'cep/check-{m}-{n}.sha256').read_text()for m in range(2,13)for n in [1344,1376,4096])
add(p,['cep/compile.log','PASS(<=40',1],['cep/compile.log','1 of 1 functions',1],
 ['cep/sim.log','CPU+base+cand exact guards PASS',9],
 ['results/cepNative0.log','capture-oracle+bytewise guards PASS',9])
(w/'selection.json').write_text(json.dumps(selection,indent=2))
