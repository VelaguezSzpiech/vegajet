from pathlib import Path
import hashlib
def hashes(b):return {p.name:hashlib.sha256(p.read_bytes()).digest() for p in Path(b).glob('*.co')}
a,b=map(hashes,('candidate-q8','bench-wave1'))
assert len(a)==132 and len(b)==152 and all(b.get(k)==a[k] for k in a)
retired=sorted(set(b)-set(a))
assert retired.pop(retired.index("long20_vj_m5n_stamp.co"))=="long20_vj_m5n_stamp.co"
assert all(x.startswith(('long20_slim','long20_roll','long20_once'))for x in retired)
print('MEASURED 132 of 132 release code objects bit-identical to bench-wave1. Excluded the MRI timestamp and inactive',retired)
