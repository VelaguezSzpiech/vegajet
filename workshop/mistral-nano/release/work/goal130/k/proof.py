from pathlib import Path
import math,struct,random,json
def s4(x):return (x&7)-(x&8)
for x in range(-128,128):
 for q in range(-7,8):
  assert q*x==q*(s4(x>>4)*16+s4(x^8)+8)
ncase=0
for m in range(8,31):
 for n in (128,256,512,768,1024,1344,1376,1536,3072,4096,87360,87392):
  for r in (4,5,6):
   for sp in (4,8):
    if n>80000 and sp>4:continue
    g=(m+r-1)//r
    for nr in (0,(n-1)//64):
     start=nr*g*sp
     assert {(v//(g*sp),(v//sp)%g,v%sp) for v in range(start,start+g*sp)}=={(nr,i,j) for i in range(g) for j in range(sp)}
     assert n*sp*m<=16*30*n
     assert ((n-1)//32*3072+95*32+(n-1)%32)*16+15<n*1536
    ncase+=1
for f in Path('.').glob('*.gate'):
 assert 'FAIL' not in f.read_text() and f.read_text().count('PASS')==2
assert len(list(Path('.').glob('*.gate')))==20
for m in (20,30):
 for k in (1632,4096):
  assert 4*3072*m<=4*3072*30
  assert (11*30+m)*8192<=30*30*8192
print('PASS',ncase,'geometry, 3840 int4 by int8 values, 20 gate files, two banks per arm')
print('ESTIMATE M20/30 i8 payload ceiling at 7GB/s:',[round(44*2*m*(6148-3080)/7e6,3) for m in (20,30)])
print('ESTIMATE dense 10% reuse recovery from 6.87/9.057 ms',.687,.906,'W4 47% fewer weight bytes if eligible (activation conversion cost unknown)')
