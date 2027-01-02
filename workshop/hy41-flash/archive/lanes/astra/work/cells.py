import pathlib,sys,os
root=pathlib.Path(__file__).resolve().parents[2]; bulk=pathlib.Path('/srv/dev-bulk/builds/hy41'); out=bulk/'astra'; mod=bulk/'draft2/eng17/mod'
name=sys.argv[1]; nr,nd=map(int,name[:2]); os.environ['SIM_TLW']='0'
sys.argv=[sys.argv[0],str(bulk/'draft2/trips/dump.txt'),str(mod),str(out/(name+'.hsaco')) if name!='21' else str(mod/'vj_hy41_split_last_t.hsaco'),'time']
# Reuse the real GGUF, activation/peer constructor and launch-list parser from the original split_last test.
exec((root/'ffn/work/trips2/ls.py').read_text().split('GRID = ')[0])
B=isa.Code(str(pathlib.Path(mod)/'vj_hy41_split_last_t.hsaco'))
print('simulator',open('/srv/dev/projects/irongate/sim/VERSIONS').read().strip().splitlines()[-1],name,flush=True)
for c,l in [(0,14),(1,14),(2,14)]:
 g,fk,pk,S,tx,tag,K,box,mem=case(c,l,5); abi,=struct.unpack_from('<I',fk,196); ka,n=newka(S,tx,box,K,tag,abi,(4,8,103)); e0=S[0][3]//8*nr; e1=e0+S[1][3]//8*nd; cnt=e1+104
 kb=bytearray(ka);struct.pack_into('<3I',kb,160,e0,e1,cnt-1)
 a=[(v,b.copy()) for v,b in mem];go(B,next(iter(B.kd)),ka,n,192,a,dry=False)
 for dram in (560,450):
  os.environ['LS_PAR']=json.dumps({'dram':dram,'fetch':100}); b=[(v,z.copy()) for v,z in mem]; os.environ['SIM_TL']=tl=str(out/'tl'); e=collections.defaultdict(float)
  for f in glob.glob(tl+'.*'):os.unlink(f)
  f=go(N,next(iter(N.kd)),bytes(kb),cnt,192,b,dry=False);del os.environ['SIM_TL']
  for q in glob.glob(tl+'.*'):
   for z in open(q): w=z.split(); e[int(w[0])]=max(e[int(w[0])],float(w[3])/1725)
  d=sum(int((p!=q).sum()) for (_,p),(_,q) in zip(a,b)); assert len(e)==cnt and not d,(len(e),cnt,d)
  print('%s dram %s card %s wg %s cap %s router %.3f down %.3f shared %.3f choice %.3f total %.3f diff %s'%(name,dram,c,cnt,60*f['at_once'],max(e[i] for i in range(e0)),max(e[i] for i in range(e0,e1)),max(e[i] for i in range(e1,cnt-1)),e[cnt-1],f['us'],d),flush=True)
print('PASS')
