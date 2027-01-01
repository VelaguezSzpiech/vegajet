# Full six-resident-slot path in MRI and ISA. Run from experts/work.
from pathlib import Path
from statistics import median,quantiles
from collections import Counter,defaultdict
import sys, re, subprocess
root=Path('../../main/work'); isa=Path('diag'); isa.mkdir(exist_ok=True)
sites=[s.split()[-1] for s in Path('../../meta/iq1m_allocation.txt').read_text().splitlines() if 'gate_exps' in s];assert len(sites)==40
# Loop byte addresses and trip counts, plus the unconditional branch skipping b=odd tail for paired GU.
loops={34:(0x2780,0x29e4,20),39:(0x2780,0x29e0,20),40:(0x2774,0x2c28,10),42:(0x27a0,0x2c6c,10),43:(0x5778,0x5940,20),44:(0x27f8,0x2c90,20)}
overlays={'wave':'iq1-wave-gu','direct':'iq1-direct-wave','mini':'iq1-mini-grid'}
loops.update(wave=(0x2810,0x2a78,20),direct=(0x27e4,0x2a34,20),mini=(0x28e8,0x2af0,20))
overlays['biased']='iq1-biased-pairs'
loops['biased']=(0x2814,0x2a30,20)
overlays['scalar']='iq1-scalar-stream-46'
loops['scalar']=(0x2864,0x2a44,20)
overlays['cache']='iq1-cache-pairs'
loops['cache']=(0x2808,0x29f0,20)
loops[25]=loops[28]=(0x28ec,0x2b94,20)
loops[41]=loops[42]
loops[46]=loops[43]
logs={25:'t25/wave25',28:'t28/mri28',41:'t41/a41',34:'t34/mri34',39:'t35/s39',40:'t40/s40',42:'t41/a42',46:'t43/a46'}
def run(i):
 f=(Path(overlays[i]) if i in overlays else root/f'hs{i}')/'vj_ds41_iq1m_gu_m1_f32_iq1s.hsaco'
 dis=subprocess.check_output(['/opt/rocm-6.4.1/llvm/bin/llvm-objdump','-d',f],text=True)
 (isa/f'{i}.isa').write_text(dis)
 lo,end,it=loops[i]; instr={}; stop=0
 for line in dis.splitlines():
  m=re.search(r'// ([0-9A-Fa-f]+):',line)
  if not m: continue
  pc=int(m[1],16); op=line.split('//')[0].strip(); instr[pc]=op
  if op=='s_endpgm': stop=pc;break
 assert lo in instr and instr[end].startswith('s_cbranch') and stop
 assert end+4+(int(instr[end].split()[1])-65536)*4==lo
 def visit(pc,op):
  if lo<=pc<=end:return it
  if it==10 and end+16<pc<end+20+int(instr[end+16].split()[1])*4:return 0
  if i==44 and 0x268c<pc<0x26e4:return .5 # first two of four waves fill grid
  return 1
 h=Counter(); loop=Counter()
 for pc,op in instr.items():
  name=op.split()[0];n=visit(pc,op);h[name]+=n
  if 'vmcnt(0)' in op:h['drain']+=n
  if lo<=pc<=end:loop[name]+=n
 def total(c,p):return sum(c[k] for k in c if k.startswith(p))
 waves=1152 if i==44 else 2304
 v=total(h,'v_'); vl=total(loop,'v_'); vpeak=v*waves/60/1725
 print('DERIVED',i,'waves',waves,'VALU',v,'loop',vl,'vmem',total(h,('global_load','tbuffer_load','buffer_load')),'vmcnt0',h['drain'],'ds_read',total(h,'ds_read'),'perm',total(h,'ds_bpermute'),'Vus',round(vpeak,2))
 if i not in logs:return
 data=defaultdict(dict)
 for line in (root/logs[i]/'mri.tsv').read_text().splitlines()[1:]:
  p,r,l,k,t,y=line.split()
  if sites[int(l)]=='IQ1_S':data[p,r,l][k]=float(y)
 for r in '012':
  a=[d for (p,rank,l),d in data.items() if rank==r and 'hot_gu' in d and 'cold_gu' not in d]
  if not a:continue
  val=[d['hot_gu'] for d in a]; m=median(val); q=quantiles(val,n=10); stamp=median([d.get('empty',0) for d in a]);eff=v*waves/60/(m-stamp)
  print('MEASURED',i,r,len(a),'p10/50/90',round(q[0],2),m,round(q[-1],2),'empty',stamp,'DERIVED VALU MHz if no stall',round(eff))
 return vpeak
for i in loops:run(i)
