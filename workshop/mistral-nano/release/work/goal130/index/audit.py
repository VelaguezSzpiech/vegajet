from pathlib import Path
import re
root=Path(__file__).resolve().parent.parent
a=(root/'more.cpp').read_text()
assert (root/'index/capture.inc').read_text().strip() in a
assert 's.score = f(s, C * (ctx_rows + 16896))' in a
assert 'const size_t C = cap' in a
assert '2*(vm::kLaneMaxRows - 8)' in a
assert 'kLaneCellClasses+(vm::kLaneMaxRows-8)+M-9' in a
assert 'a.seq = used[layout]' in a
assert 's.lat8:s.k.up_lat_fast[1], l, true, M, 1, 1, 256' in a
assert a.index('mode_arm(0,5);',a.index('++rep;'))<a.index('std::ofstream snapshot')
used=set(); file_size=0
for m in (15,20,30):
 assert sum(m//10+(i<m%10) for i in range(10))==m
 available=30*(200704+16896)
 prior=0
 for lo,hi in [(0,34816*m)]+[(m*(65536+67584*j+a),m*(65536+67584*j+b)) for j in (0,1) for a,b in [(0,16384),(32768,34816),(34816,67584)]]:
  assert prior<=lo<hi<=available
  prior=hi
 file_size+=4*12+2*4*m*(32768+16384)
assert file_size==25559184
classes=13+2*(30-4)
per=30*1024*8
total=(classes+44)*2*3*per
for m in range(9,31):
 mix=classes+m-9;lat=classes+22+m-9
 assert 65<=mix<87<=lat<109
 for layout in [mix,lat]:
  for bank in (0,1):
   for receiver in range(3):
    for sender in range(3):
     first=((layout*2+bank)*3+sender)*per
     assert (receiver,first) not in used
     used.add((receiver,first))
     for i in range(m):
      width=2048 if layout==lat else 8192
      row=first+i*width
      flag=row+(1536 if layout==lat else 6144)
      assert flag+4<=row+width<=first+per<=total
isa=(root/'all8/i8lat.isa').read_text().splitlines()
def at(pat,start=0):return next(i for i,s in enumerate(isa) if i>=start and re.search(pat,s))
p=at('offset:768 glc slc')
for pat in ('s_waitcnt vmcnt\\(0\\)','s_barrier','buffer_wbinvl1_vol','global_store_dword.*offset:1536','global_store_dword.*offset:1536','s_barrier','buffer_wbinvl1_vol','global_load_'):
 p=at(pat,p+1)
print('PASS capture bytes',file_size,'layout allocation bytes',total,'increase MiB',22*2*3*per/2**20,'distinct receiver banks',len(used))
print('PASS i8lat payload wait, barrier, fence, epoch stores, receive barrier, invalidate, payload load')
