"""One-row MIX real argument addresses. Real site weights, synthetic activations; link inputs prewritten."""
import os,sys,pathlib,struct,subprocess,re,collections
R=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'src/tools'))
import hy41_site_mix_sim as h
from hy41_site_mix_sim import np,card,isa,site,by,sent,f4,LINE,BOX,K
D=pathlib.Path('/srv/dev-bulk/builds/hy41/astra'); B=D.parent/'draft2';base=B/'eng17/mod/site4_send64_mix.hsaco'; mods=[base]+[D/(n+'.hsaco') for n in sys.argv[1:]]
print('simulator',card.VERSION,flush=True)
ka={}; ranges=collections.defaultdict(list)
for line in open(B/'trips/dump.txt'):
 a=line.split(); c=int(a[1]);
 if a[0]=='MEM':ranges[c].append(tuple(map(int,a[2:4])))
 elif a[3]=='vj_hy41_site4_send64_mix':ka.setdefault((c,int(a[2])),[]).append(bytes.fromhex(a[8]))
for m in mods:
 code=isa.Code(str(m)); text=subprocess.check_output(['/opt/rocm-6.4.1/llvm/bin/llvm-objdump','-d',str(m)],text=True); ins={int(addr,16):op.strip() for op,addr in re.findall(r'^\s*(.*?)\s*// ([0-9A-F]+):',text,re.M)}
 g=np.random.default_rng(42)
 for l,ffn in [(14,True)]:
  pn,nn,fn,scale,basev=site(l,ffn); P=f4(g.normal(size=(3,1,3,1024))); S=f4(g.normal(size=(1,4,K))*3);post=f4(g.random((1,4))*1.5+.2)
  for me in range(3):
   args=ka[me,l][int(ffn)]; x=struct.unpack('<7Q2I9Q4IQ2I',args);tag=x[8];assert x[7]==me and x[18]==1
   peers=[i for i in range(3) if i!=me]; mem=[]; blocks={}
   def put(addr,b):
    p=addr&~4095; n=(addr-p+len(b)+4095)&~4095
    for a,z in ranges[me]:
     if a<=addr and addr+len(b)<=a+z:break
    else: raise ValueError((me,hex(addr),len(b)))
    mem.append((addr,b))
   for addr,b in zip([*x[9:18],x[6],x[22]],[by(P[me]),by(S),by(pn),by(post),by(f4(fn.transpose(0,2,1))),by(scale),by(basev),by(nn),np.zeros(4*K,'u1'),np.zeros(4,'u1'),np.zeros(1408,'u1')]):put(addr,b)
   for p in peers:
    tx=np.zeros(BOX+LINE,'u1');rx=tx.copy();rx[BOX:]=sent(P,1,p,me,tag,True)[0].ravel();put(x[3+p],rx);mem.append((x[p],tx))
   # Simulator maps complete pages. Combine overlapping pages without modifying offsets.
   def pack():
    ends=[]
    for a,b in sorted(mem):
     start=a&~4095;end=(a+len(b)+4095)&~4095
     if ends and start<=ends[-1][1]:ends[-1][1]=max(ends[-1][1],end)
     else:ends.append([start,end])
    buf=[(s,np.zeros(e-s,'u1')) for s,e in ends]
    for a,b in mem:
     s,z=next((s,z) for s,z in buf if s<=a<s+len(z));z[a-s:a-s+len(b)]=b
    return buf
   for dram in (520,):
    for fetch in map(int,os.getenv('FETCH','0,100').split(',')):
     fnm=D/f'{m.stem}.{me}.{dram}.{fetch}';os.environ.update(SIM_TL=str(fnm),SIM_TLW='0'); buf=pack()
     f=card.launch(code,next(iter(code.kd)),args,(3072,1,1),(256,1,1),buf,threads=1,par=dict(dram=dram,fetch=fetch),dry=False)
     data=collections.defaultdict(list)
     for line in open(str(fnm)+'.12'):
      a=line.split();data[int(a[0])].append((float(a[2])/1725,ins[int(a[1],16)],float(a[3])/1725))
     send=[]; poll=[]; attend=[]; sync=[]; tail=[]
     for group,r in data.items():
      st=[s for s,t,e in r if t.startswith('global_store_dwordx4')];ld=[s for s,t,e in r if t.startswith('global_load_dwordx4') and 'glc' in t];
      if not ld:send.append(st[0]);continue
      if len(ld)<=2:continue
      poll.append(ld[0]);attend.append(st[0]-ld[0]);sync.append(ld[-1]-st[0]);tail.append(r[-1][2]-ld[-1])
     print(m.stem,me,dram,fetch,'us %.3f sender %.3f..%.3f recv %.3f local %.3f sync %.3f tail %.3f'%(f['us'],min(send),max(send),max(poll),max(attend),max(sync),max(tail)),flush=True)
     if me == 1: print('corrected large launch only: +1.7 us cancels in paired differences',flush=True)
