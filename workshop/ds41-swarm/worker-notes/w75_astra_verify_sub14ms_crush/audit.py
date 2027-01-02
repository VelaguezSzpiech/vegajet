#!/usr/bin/env python3
"""Check real mock schedules and derive conditional selected-weight budgets (not measured traffic)."""
from collections import Counter,defaultdict
from pathlib import Path
import struct,re,hashlib
L=Path('logs')
def rows(name):return (L/name).read_text().splitlines()
def parse(arm,m):
 packets=defaultdict(list); weights=defaultdict(Counter);results={};plan=[]
 for l in rows(f'{arm}{m}.out'):
  a=l.split()
  if not a:continue
  if a[0]=='weight':
   t=int(a[1]); w=a[2]; k=re.match(r'blk\.(\d+)\.(.*)',w)
   if k:w=('seed.' if int(k[1])>=40 else '')+k[2]
   weights[t][w]+=int(a[5]);
   if w.endswith('_exps.weight') and not w.startswith('seed'):assert int(a[7])==1720320 and int(a[9])==1
  if a[0]=='plan':plan.append(a[1:])
  if a[0]=='packet':
   pos,t,i=map(int,a[1:4]); v=packets[pos,t]; assert i==len(v)
   name=a[4];grid=tuple(map(int,a[5:9]));arg=bytes.fromhex(a[-1]);assert len(arg)==int(a[9]) and grid[0]%grid[3]==0
   v.append((name,grid,tuple(map(int,a[10:15])),arg))
  if a[0]=='result':
   r=dict((k,int(v))for k,v in (s.split('=') for s in a[1:]));results[r['pos'],r['rank']]=r
 for (pos,t),r in results.items():
  assert r['bar']==r['coll']==r['uc']==81+2*m and r['sys']==(r['coll'] if arm=='base' else 0)
  assert r['waits']==r['chunks']==(3 if arm=='armed' else 1)
  if pos%2:assert r['hit']==1
  else:
   assert len(packets[pos,t])==r['n']
   assert sum(x[2][0]==40 for x in packets[pos,t])==80
   assert sum(x[2][0]==34 for x in packets[pos,t])==2*m
 return packets,weights,plan

def probe(m,plan):
 stats=Counter(); found={}
 for l in rows(f'base{m}.err'):
  if not l.startswith('[verify probe]'):continue
  a=l.split();i=int(a[2][3:]);s,b=[int(x.split('=')[1])for x in a[5:]]
  stats[a[4],s,b]+=1;found[i]=s,b
 assert sum(s*n for (_,s,b),n in stats.items())==351 and sum(b*n for (_,s,b),n in stats.items())==471
 assert len(found)==580 and sum(int(p[-1]) for p in plan)==49+m
 with open(L/f'probe{m}.tsv','w') as f:
  print('li layer tag symbol draft_only setup_single setup_batch disposition',file=f)
  for i,layer,tag,sym,draft in plan:
   kind='probe' if int(i) in found else 'draft' if int(draft) else 'paired_down'
   assert kind!='paired_down' or tag=='k7_down'
   print(i,layer,tag,sym,draft,*found.get(int(i),(0,0)),kind,file=f)
 with open(L/f'breakdown{m}.txt','w') as f:
  for (tag,s,b),n in sorted(stats.items()):print(tag,n,s*n,b*n,file=f)

def check(a,b,m,pos):
 def args(arr,name):return [z for s,_,_,z in arr if s==name]
 # Same ordering and descriptor bytes for every collective, including the 40 fused calls.
 assert [(x[1:],x[0]) for x in a if x[2][0]]==[(x[1:],x[0].replace('combine_v5','ar_post_v5'))for x in b if x[2][0]]
 assert len(args(b,'vj_ds41_verify_combine_v5'))==40 and not args(b,'vj_verify_down_v5_combine')
 assert len(args(a,'vj_verify_down_v5_combine'))==40
 for n,k,offset,width,moff in [('quant',4,0,24,148),('norm',4,0,40,244),('q8_wave',1,16,24,168),('w4a8',3,16,24,168)]:
  key='vj_dspark_tile_'+n
  src=args(a,key+('_m3' if n=='w4a8' else ''));dst=args(b,key)
  assert len(src)==k*m and len(dst)==k
  for j,d in enumerate(dst):
   for r in range(m):
    p=src[j*m+r];expect=bytearray(p);expect[offset:offset+width]=d[offset:offset+width]
    assert p[offset:offset+width]==d[offset+width*r:offset+width*(r+1)]
    assert p[:offset]==d[:offset] and p[moff:moff+4]==struct.pack('<I',1) and d[moff:moff+4]==struct.pack('<I',m)
    assert p[offset+6*width:moff]==d[offset+6*width:moff] and p[moff+4:]==d[moff+4:]
 taps=args(b,'vj_ds41_verify_main_tap'); assert len(taps)==3
 for j,d in enumerate(taps):
  x,w,y,m0,dim,ys,_=struct.unpack('<3Q4I',d);assert m0==m
  for r in range(m):assert args(a,'vj_ds41_hc_pre')[j*m+r]==struct.pack('<3Q2I',x+r*16*dim,w,y+4*r*ys,1,dim)
 rings=args(b,'vj_ds41_verify_rope_ring_long_m');assert len(rings)==3
 for j,d in enumerate(rings):
  q=lambda o:struct.unpack_from('<Q',d,o)[0];u=lambda o:struct.unpack_from('<I',d,o)[0]
  assert (u(192),u(196),u(200),u(204),u(208))==(pos,128,1,0,2048)
  for r in range(m):
   x=q(0)+r*2048
   assert args(a,'vj_ds41_rope_tail')[j*m+r]==struct.pack('<Q4IQI',x,1,512,pos+r,0,q(40),1)
   assert args(a,'vj_ds41_ring_fuse')[j*m+r]==struct.pack('<QQ5I',x,q(176),1,512,pos+r,128,1)
   if pos+r>=128:
    cp=args(a,'kfd_memcpy_u32')[j*m+r];assert struct.unpack_from('<QQI',cp)==(q(240)+528*r,q(176)+528*((pos+r)%128),132)
 skipped={'vj_verify_down_v5_combine','vj_ds41_verify_main_tap','vj_ds41_hc_pre','vj_ds41_rope_tail','vj_ds41_ring_fuse','kfd_memcpy_u32','vj_ds41_verify_rope_ring_long_m','vj_ds41_verify_combine_v5','vj_ds41_verify_ar_post_v5'}
 def common(x):return [p for p in x if p[0] not in skipped and not p[0].startswith('vj_dspark_tile_')]
 assert common(a)==common(b)

def budget(w,m,t,lo,hi):
 def total(*keys):return sum(w[k+'.weight'] for k in keys)
 trunk=total('attn_q_a','attn_q_b','attn_kv','attn_o_a','attn_o_b','attn_comp_gate','attn_comp_kv','indexer.attn_k','engram_kv')
 hc=total('hc_attn_fn','hc_ffn_fn');router=total('ffn_gate_inp')//2;head=total('output');shared=total('ffn_down_shexp','ffn_gate_shexp','ffn_up_shexp');seed=total('seed.mtp_main_proj','seed.attn_kv')
 fixed=trunk+hc+router+head+shared
 assert hc==157286400 and router==55705600 and shared==265420800 and seed==87982080
 print(f'M{m} rank{t} trunk={trunk} hc={hc} router={router} head={head} shared={shared} fixed={fixed} seed={seed}')
 for u in (lo,hi):
  route=40*3*1720320*u; old=fixed+route+m*seed;new=fixed+route+seed
  wire=m*(80*2*5120*2+2*2*8544*4+2*8)
  print(f' U={u} routed={route} before={old} after={new} peak_ms={new/841e6:.3f} sustained_ms={new/715e6:.3f} wire={wire} wire_ms={wire/6.5e6:.3f} serial_est={new/715e6+wire/6.5e6+(81+2*m)*.005:.3f}')
for m,lo,hi in [(4,18,20),(6,24,28)]:
 base,w,plan=parse('base',m);armed,_,_=parse('armed',m);after,_,_=parse('after',m);probe(m,plan)
 with open(L/f'hist{m}.tsv','w') as f:
  print('pos symbol default armed candidate',file=f)
  for pos in [32,130,520]:
   h=[Counter(p[0] for p in data[pos,0])for data in [base,armed,after]]
   for s in sorted(set().union(*h)):print(pos,s,*(x[s] for x in h),file=f)
   print(pos,'TOTAL',*(sum(x.values())for x in h),file=f)
   for t in range(3):check(armed[pos,t],after[pos,t],m,pos)
 print(f'M{m}: all 3 ranks x 3 regimes: scalar/packed addresses, undo, collectives, unmodified descriptors match')
 for t in range(3):budget(w[t],m,t,lo,hi)
for line in Path('hsaco/SHA256SUMS').read_text().splitlines():
 h,n,name=line.split();b=(Path('hsaco')/name).read_bytes();assert int(n)==len(b) and hashlib.sha256(b).hexdigest()==h
print('PASS')
