# Group MRI by actual type to separate hot kernel changes from step effects.
import collections, sys, pathlib
base=pathlib.Path('../../main/work')
meta=(base/'../../meta/iq1m_allocation.txt').read_text().splitlines()
types={op:[line.split()[-1] for line in meta if f'ffn_{part}_exps.' in line] for op,part in [('hot_gu','gate'),('hot_down','down')]}
assert all(len(a)==40 for a in types.values())
for src in sys.argv[1:]:
 data=collections.defaultdict(list)
 for line in (base/src/'mri.tsv').read_text().splitlines()[1:]:
  p,r,l,k,t,v=line.split()
  if r=='0' and k in types: data[k,types[k][int(l)]].append(float(v))
 print('MEASURED',src,'rank 0 hot sum us / 8 stamped positions')
 for (op,ty),a in sorted(data.items()):
  assert len(a)==types[op].count(ty)*8
  print(op,ty,round(sum(a)/8,3),round(sum(a)/len(a),3))
