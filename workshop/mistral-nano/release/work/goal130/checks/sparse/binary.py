"""Cross-check measured modules and independent hosts with completed release banks."""
import hashlib
from pathlib import Path
out=Path(__file__).resolve().parent
W=out.parents[1]
def sha(p):
 return hashlib.sha256(p.read_bytes()).hexdigest()
def modules(name):
 return {p.name:sha(p) for p in name.glob('*.co')}
def bank(name):
 p=W.parent/name
 expected = {f.name:sha(f) for f in [*(p.glob('*.co')),p/'vj_m5n_engine']}
 manifest=(p/'SHA256SUMS').read_text().splitlines()
 assert len(expected)==len(manifest)
 assert expected=={i.split()[1]:i.split()[0] for i in manifest}
 return {k:v for k,v in expected.items() if k.endswith('.co')}
raw=modules(W/'selector')
full=modules(W/'fullset')
added={'long20_vj_m5n_'+s+'.co':sha(out/(s+'.co')) for s in ('packed_score_coarse','packed_score_fine','full_chunk')}
assert len(raw)==118 and len(full)==121 and full==raw|added
assert full['long20_vj_m5n_stacked_select.co']==sha(out/'stacked_select.co')
assert sha(out/'focus')==sha(W/'focus')
print('verified all 121 wave objects, focus',sha(out/'focus'))
for base,target in [('n32select','n32sparse'),('n32turbo','n32sparse-i8')]:
 if not (W.parent/target/'SHA256SUMS').is_file():
  print('pending',target)
  continue
 expected=bank(base)|added
 actual=bank(target)
 assert actual==expected and set(actual.values())<=set(full.values())
 assert sha(W.parent/target/'vj_m5n_engine')==sha(out/target)
 raw=(out/target).read_bytes()
 for symbol in [b'vj_m5n_packed_score_coarse',b'vj_m5n_packed_score_fine',b'vj_m5n_stacked_select',b'vj_m5n_full_chunk',b'--wide-verify']:
  assert symbol in raw,symbol
 for symbol in [b'vj_m5n_latent_i8',b'vj_m5n_row_mix_i8',b'vj_m5n_i8down4',b'vj_m5n_i8down8']:
  assert (symbol in raw)==target.endswith('i8'),symbol
 print(target,len(actual),'objects and host exact',sha(out/target))

