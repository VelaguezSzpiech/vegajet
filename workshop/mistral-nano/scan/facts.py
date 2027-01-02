"""Exact facts of the verified GGUF for the Iron Rule: header vs. the spec's tensor table, plus fp32 tensors that are bf16."""
import csv,struct,sys,json,hashlib,numpy as np
path=sys.argv[1]; f=open(path,'rb')
r=lambda t:struct.unpack('<'+t,f.read(struct.calcsize('<'+t)))[0]
s=lambda:f.read(r('Q')).decode('utf-8','replace')
F={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def val(t):
    if t in F: return r(F[t])
    if t==8: return s()
    et=r('I');n=r('Q');return [val(et) for _ in range(n)]
assert f.read(4)==b'GGUF'; r('I'); nt=r('Q'); nk=r('Q')
for _ in range(nk): s(); val(r('I'))
ts=[]
for _ in range(nt):
    n=s();nd=r('I');d=[r('Q') for _ in range(nd)];t=r('I');o=r('Q');ts.append((n,t,d,o))
end=f.tell(); base=(end+31)//32*32; f.seek(0); hdr=hashlib.sha256(f.read(end)).hexdigest()
B={0:(1,4),8:(32,34),39:(32,17)}
size=lambda t,d:int(np.prod(d))//B[t][0]*B[t][1]
real={n:(t,'x'.join(map(str,d)),size(t,d)) for n,t,d,o in ts}
tab={x['name']:(int(x['ggml_type_id']),x['dims'],int(x['bytes'])) for x in csv.DictReader(open('/srv/dev-bulk/builds/m5n/neon/work/inputs/gguf_tensors.tsv'),delimiter='\t')}
diff=[n for n in real.keys()|tab.keys() if real.get(n)!=tab.get(n)]
bf=[];nbf=[]
for n,t,d,o in ts:
    if t==0:
        a=np.fromfile(path,'<u4',int(np.prod(d)),offset=base+o); (bf if not (a&0xffff).any() else nbf).append(n)
rb=[n for n in bf if n.endswith('ffn_gate_inp.weight')]
import os
json.dump(dict(header_sha256=hdr,data_offset=base,file_bytes=os.path.getsize(path),tensors=nt,tensor_bytes=sum(v[2] for v in real.values()),
  table_mismatches=sorted(diff),f32_exact_bf16=len(bf),f32_not_bf16=len(nbf),f32_not_bf16_bytes=sum(real[n][2] for n in nbf),
  router_exact_bf16=rb,router_not_bf16=[n for n in nbf if n.endswith('ffn_gate_inp.weight')]),open('facts.json','w'),indent=1)
