from score import *
prefix=key()
for l,gf,uf,d,k in pairs:
 ids=ids_for(l)
 for c in range(3):
  path=cache/f'{prefix}.{l}.{c}.gu.npy'
  if path.exists():continue
  rows=np.stack([pack_gu_expert(raw(l,'gate',gf,e)[c*512:(c+1)*512],raw(l,'up',uf,e)[c*512:(c+1)*512],gf,uf) for e in ids])
  tmp=path.with_suffix('.tmp.npy');np.save(tmp,rows);tmp.replace(path);print(path,rows.shape,flush=True)
