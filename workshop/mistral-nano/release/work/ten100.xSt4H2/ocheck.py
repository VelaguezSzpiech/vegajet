from routes import *
import struct,itertools
for h in (1344,1376):
 for width in (256,512):
  for rows,k in [(h,24),(768,h//32)]:
   assert k in (24,42,43)
   r=width//4
   assert list(range(rows))==[a+b for a in range(0,rows,r)for b in range(r)if a+b<rows]
   assert sorted(p+4*i for p in range(4)for i in range((k+3-p)//4))==list(range(k))
   assert [(j*16,s)for j in range(2*k)for s in ('x',)]==[(j*16,'x') for j in sorted(j for l in range(64) for j in range(l,2*k,64))]
   assert max((rows-1)*k+s+4*i for s in range(4)for i in range((k+3-s)//4))==rows*k-1
for t,L,x,z,zs in parse('route.bin'):
 for layer,row in enumerate(L):
  if ff[layer]!='E':continue
  by={}
  for i,tok in enumerate(row):
   for ee in tok:by.setdefault(int(ee),[]).append(i)
  for width in (4,8):
   first=0
   for tokens in by.values():
    for k in range(0,len(tokens),width):
     group=tokens[k:k+width]
     u=[0]*4
     for i,v in enumerate(group):u[i//2]|=v<<(8*(i&1))
     assert all(((u[i//2]>>(8*(i&1)))&255)==v and (first*4+k+i)<t*10*4 and (first+(k+i)//4)*4+((k+i)%4)==first*4+k+i for i,v in enumerate(group))
    first+=(len(tokens)+3)//4
   assert first<=t*10
print('all real routing groups and K bounds PASS')
