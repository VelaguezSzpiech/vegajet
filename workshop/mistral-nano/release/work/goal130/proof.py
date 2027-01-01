import os,struct
from pathlib import Path
w=Path(os.environ['W'])
s=(w/'probe.cpp').read_text()
assert 'goal_conf' in (w/'wide.hpp').read_text()
assert 's.q.alloc(C * 40 + 40*320*4)' in s
assert 'serve_lanes(e,group,lanes,eos_list,32,k,false,false,stderr)' in s
def valid(m,k,w):
 return 0<m<=30 and 0<=k<40 and k*320+10*m<=40*320 and w in (128,256,512)
assert not any((valid(31,0,128),valid(1,40,128),valid(20,1,4096)))
with open('../production/fixture/private.bin','rb') as f:
 for i in range(10):
  n=struct.unpack('I',f.read(4))[0]
  assert 249984<n<=250880-256
  assert len(f.read(4*n))==4*n
for win in (128,256,512):
 for m in range(1,31):
  for k in range(40):assert valid(m,k,win)
 for p in (249984,250007,250263,251903,251904):
  assert len({(p-j)&2047 for j in range(win)})==win
print('PASS 3600 valid, 3 rejected, 10 prompts, wraps')
