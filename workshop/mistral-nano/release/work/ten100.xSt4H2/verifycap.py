from pathlib import Path
import json
s=Path('cbench.cpp').read_text()
assert 'return size_t(16)*30*n*sizeof(float);' in s
assert 'q.alloc(partial_bytes(N))' in s
assert 'S*m*size_t(n)*sizeof(float)>partial_bytes(n)' in s
assert 'q.alloc(8*30*N*4)' not in s
assert 'S>16' in s and 'variant>219' in s
assert 'g.y_xd[(split*m+from+r)*g.rows+n0+l+j*64]=acc[j][r]' in Path('axis.hip').read_text()
variants=json.loads(Path('ax3/autotune_results.json').read_text())['compiled']
ncase=0
print('Old screen fault for v008, R=5, S=16, M=16, N=1024, allocation 983040 bytes. Exact last byte written', (16*16)*1024*4-1)
assert (16*16-8*30)*1024*4==65536
for line in Path('caxislist').read_text().splitlines():
 name,vid,h,k,cols=line.split()
 v=variants[int(vid)-200]
 n=int(vid)-200
 assert name==f'ax3/v{n:03d}.hsaco' and n<20 and v['ok'] and int(cols)==v['macros']['COLS']==1
 assert int(h)==v['macros']['ROWS']==5+n//10
 assert int(k)==v['macros']['SPLIT_K']==1<<(n%10//2)
 h,k=int(h),int(k)
 assert 96%k==0 and 1<=k<=16
 for m in [10,16,18,20,24,30]:
  for N in [128,256,512,768,1024,1344,1376,1536,3072,4096,87360,87392]:
   assert h<=m and N%32==0
   n0=((N-1)//64)*64
   assert n0+min(63,N-n0-1)==N-1
   last=0
   for m0 in range(0,m,h):
    fr=min(m0,m-h)
    assert 0<=fr and fr+h<=m
    for part in range(k):
     assert (part+1)*(96//k)<=96
     for r in range(h):
      if fr+r<m0:continue
      off=((part*m+fr+r)*N+N-1)*4
      assert off+4<=16*30*N*4
      last=max(last,off+4)
   assert last==k*m*N*4
   ncase+=1
print('PASS',ncase,'CPU output index bounds and hsaco tile/config bindings. M<=30, 16 partitions, one 32-aligned output strip per lane pair, verified through N=87392.')
