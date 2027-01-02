from pathlib import Path
import math,collections,struct,os,hashlib
D=Path('all8/modules')
assert len(list(D.glob('*.co')))==117
for f in Path('../n32bank').glob('*.co'):
 assert f.read_bytes()==(D/f.name).read_bytes()
for m in range(9,31):
 layouts={(0,y-9) for y in range(9,31)} | {(1,y-9+22) for y in range(9,31)}
 assert len(set(idx for _,idx in layouts))==44
 for cells,n,stride,flag in ((m-9,3072,8192,6144),(22+m-9,768,2048,1536)):
  assert 0<=cells<44 and flag+4<=stride and n+4<=flag
  assert m*stride<=30*8192
  for i in range(65532,65541):
   for j in range(3):
    off=((cells*2+(i&1))*3+j)*30*8192
    assert off+(m-1)*stride+flag+4 <= 44*2*3*30*8192
for m in [15,20,30]:
 out=[]
 for j in range(2):
  b=m*(65536+67584*j)
  for off,n in [(0,16384),(32768,2048),(34816,32768)]:
   segment=(b+off*m,b+(off+n)*m)
   assert segment[1]<=m*250880 and segment[0]>=m*65536
   assert not any(min(l[1],segment[1])>max(l[0],segment[0]) for l in out)
   out.append(segment)
 assert sum(m//10+(i<m%10) for i in range(10))==m
for width in [1,2,3]:
 keys=list(range(10))
 for t in range(1,64,width):
  n=min(width,64-t)
  for i in range(10):
   for j in range(n):keys.append((t+j)*10+i)
 assert sorted(keys)==list(range(640))
 if width==1:assert keys==list(range(640))
print('PASS all modules, 44 wire layouts, epochs, 3 scratch shapes, 640 teacher positions x 3 widths')
