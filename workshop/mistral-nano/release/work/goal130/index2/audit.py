from pathlib import Path
import math,collections,hashlib,itertools,re,statistics
root=Path(__file__).resolve().parent
def read(n):return (root/n).read_text()
m=read('mixbench.cpp')
for x in ('auto baseline=q.load("../modules/long20_vj_m5n_r30_7.co","vj_m5n_block_score",mods);',
          'q.load("../index/shared16.co","vj_m5n_stacked_select",mods);',
          'Variant* c=f?second:first;',
          'f?m:s.rows.runs,n/c->span,1,c->split*c->span',
          'launch(0,co);','q.dispatch(choose,arg,true,m,1,1,1024);','if(fine)launch(1,fi);',
          'u side=b^(j&1)','diff.push_back(us[0].back()-us[1].back());',
          'u ref=poison;','s.fine[i-guard]:s.coarse[i-guard];','s.ids[i-guard-m*co];','if(got[i]!=ref)'):
 assert x in m,x
for f in ('SHA256SUMS','captured.sha256'):
 for line in read(f).splitlines():
  dig,path=line.split()
  assert hashlib.sha256((root/path).read_bytes()).hexdigest()==dig,path
assert read('replay.log').count('diff=0 mask_diff=0 max_error=0')==6
assert 'Replay across separate captures differences 0' in read('replay.log')
log=read('card.log')
assert 'CPU PASS signed nibble' in log and '0 errors' in log and 'pause_ms=0.0' in log
assert 'mismatch' not in log and 'FAIL' not in log
versions=list(itertools.product((1,2,4),repeat=2))
r={}
for l in log.splitlines():
 if not l.startswith('PASS v'):continue
 a=l.split()
 vv=tuple(map(int,a[1][1:].split('_')))
 width=int(a[2][1:])
 assert vv in versions and width in (15,20,30)
 k=vv,width
 assert k not in r
 p={i:float(v)for i,v in (x.split('=')for x in a[3:])}
 assert p['pairs']==41 and p['p10']<=p['delta_us']<=p['p90'] and min(p['base_us'],p['test_us'])>0
 assert math.isclose(p['step_ms'],p['delta_us']*.004,abs_tol=.000051)
 r[k]=p
assert len(r)==27
assert len([(i,j)for j in range(41) for i in [0,1]if (i^(j&1))==1])==41
for split in [1,2,4]:
 assert (root/f's{split}k{128 if split==1 else 64}.co').read_bytes()==(root/f'release{split}.co').read_bytes()
for m in (15,20,30):
 ranges=[]
 for l in range(10):
  size=m//10+(l<m%10)
  first=sum(m//10+(u<m%10)for u in range(l))
  ranges.extend(range(first,first+size))
 assert ranges==list(range(m))
 for n in (32768,16384):
  for mode in versions:
   s=mode[n==16384]
   keys=128 if s==1 else 64
   cnt=collections.Counter(w*keys+i//s for w in range(n//keys) for i in range(s*keys) if not i%s)
   assert len(cnt)==n and min(cnt)==0 and max(cnt)==n-1 and max(cnt.values())==1
 print('M',m,'9x exact covers',m*32768,'coarse',m*2048,'ordered IDs',m*16384,'fine words each')
 print('median by coarse split',*[round(statistics.median(r[(a,b),m]['delta_us']*.004 for b in (1,2,4)),4)for a in (1,2,4)])
 print('median by fine split',*[round(statistics.median(r[(a,b),m]['delta_us']*.004 for a in (1,2,4)),4)for b in (1,2,4)])
print('PASS independent harness audit',len(r)*41,'alternating pairs')
