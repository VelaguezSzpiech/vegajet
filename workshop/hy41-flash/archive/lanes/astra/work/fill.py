"""Complete only missing baseline launches. Retain the original scorer cache key."""
from score import *
prefix=key()
print(prefix,card.VERSION,flush=True)
for l,g,u,d,k in pairs:
 ids=ids_for(l)
 for c in range(3):
  path=cache/f'{prefix}.{l}.{c}.npz'
  if not path.exists():
   a,q=gate(c,l,g,u,ids);b,o=down(c,l,d,ids,q,'ref');tmp=path.with_suffix('.tmp.npz');np.savez(tmp,a=a,q=q,b=b,o=o,ids=ids);tmp.replace(path)
   print(l,c,a,b,flush=True)
summary=np.zeros((3,2))
for l,g,u,d,k in pairs:
 for c in range(3):
  with np.load(cache/f'{prefix}.{l}.{c}.npz') as r:summary[c]+=k*np.array([r['a'],r['b']])
print(summary,summary.sum(1),'raw relative error',max(summary.sum(1))/1399.5-1,flush=True)
