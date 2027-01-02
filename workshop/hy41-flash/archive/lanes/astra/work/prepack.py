"""CPU-only cached inputs, amortize real weight transposition across variants."""
from score import *
prefix=key()
for l,g,u,d,k in pairs:
 ids=ids_for(l)
 for c in range(3):
  path=cache/f'{prefix}.{l}.{c}.down.npy'
  if path.exists():continue
  rows=np.stack([pack_down_expert(raw(l,'down',d,e)[:,c*2:c*2+2],d) for e in ids])
  tmp=path.with_suffix('.tmp.npy');np.save(tmp,rows);tmp.replace(path);print(path,rows.shape,flush=True)
