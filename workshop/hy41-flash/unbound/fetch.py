#!/usr/bin/env python3
"""Fetch only the 297 tensors that Hy4.1-flash-Unbound-v1.0 changed (all Q8_0) from the NKQ-Q3_K_M GGUF.
Writes overlay.bin plus overlay.tsv: offset in our IQ3_S part 1, bytes, offset in overlay.bin, sha256, tensor. Resumes."""
import struct,re,os,hashlib,urllib.request,concurrent.futures as cf,time
OUT='/srv/ai/work/hy4.1-flash-unbound-q8-overlay/'
OURS='/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf'
URL='https://huggingface.co/nokeepai/Hy4.1-flash-Unbound-v1.0-GGUF/resolve/main/NKQ-Q3_K_M/'
N='Hy4.1-flash-Unbound-v1.0-NKQ-Q3_K_M-0000%d-of-00002'
S={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def rd(p):
    f=open(p,'rb'); u32=lambda:struct.unpack('<I',f.read(4))[0]; u64=lambda:struct.unpack('<Q',f.read(8))[0]
    assert f.read(4)==b'GGUF'; u32(); nt=u64(); nk=u64(); al=32
    def val(t):
        if t==8: return f.read(u64())
        if t==9:
            e=u32(); n=u64()
            if e==8:
                for _ in range(n): f.seek(u64(),1)
            else: f.seek(S[e]*n,1)
            return None
        return f.read(S[t])
    for _ in range(nk):
        k=f.read(u64()).decode(); v=val(u32())
        if k=='general.alignment': al=struct.unpack('<I',v)[0]
    t={}
    for _ in range(nt):
        n=f.read(u64()).decode(); d=tuple(u64() for _ in range(u32())); ty=u32(); t[n]=(d,ty,u64())
    b=(f.tell()+al-1)//al*al
    return {n:(d,ty,b+o) for n,(d,ty,o) in t.items()}
ours=rd(OURS); th={}
for i in (1,2):
    for n,x in rd(OUT+N%i+'.hdr').items(): th[n]=(i,)+x
want=[n for n in ours if re.fullmatch(r'blk\.\d+\.attn_(q_a|q_b|k_b|v_b|kv_a_mqa|output)\.weight',n)]
lat=[n for n in ours if (m:=re.fullmatch(r'blk\.(\d+)\.(ffn_down_shexp|ffn_latent_\w+|ffn_routed_\w+|ffn_exp_(?:up|down)_proj|ffn_moe_latent_\w+)\.weight',n)) and 12<=int(m[1])<=40]
kinds={}
for n in lat: kinds.setdefault(re.sub(r'\d+','#',n,count=1),0); kinds[re.sub(r'\d+','#',n,count=1)]+=1
print('attention',len(want),'dense kinds',kinds)
if len(kinds)!=3 or set(kinds.values())!={29}:
    print(sorted({re.sub(r'\d+','#',n,count=1) for n in ours if '.ffn' in n})); raise SystemExit('names of the three dense projections not settled')
want=sorted(want+lat,key=lambda n:ours[n][2]); rows=[]; at=0
for n in want:
    d,ty,o=ours[n]; i,d2,ty2,o2=th[n]; assert (d,ty)==(d2,ty2) and ty==8,n
    b=d[0]*d[1]//32*34; rows.append((n,o,b,at,i,o2)); at+=(b+4095)//4096*4096
print(len(rows),'tensors',round(at/2**30,3),'GiB'); fd=os.open(OUT+'overlay.bin',os.O_RDWR|os.O_CREAT,0o644); os.ftruncate(fd,at)
def one(r):
    n,o,b,a,i,o2=r; mark=OUT+'parts/'+n
    if os.path.exists(mark): return n,open(mark).read()
    for k in range(6):
        try:
            q=urllib.request.Request(URL+N%i+'.gguf',headers={'Range':f'bytes={o2}-{o2+b-1}','User-Agent':'curl/8'})
            with urllib.request.urlopen(q,timeout=60) as h:
                assert h.status==206; x=h.read()
            assert len(x)==b; os.pwrite(fd,x,a); s=hashlib.sha256(x).hexdigest(); open(mark,'w').write(s); return n,s
        except Exception as e: err=e; time.sleep(5*(k+1))
    raise err
os.makedirs(OUT+'parts',exist_ok=True); t=time.time()
with cf.ThreadPoolExecutor(8) as ex: sha=dict(ex.map(one,rows))
os.fsync(fd)
with open(OUT+'overlay.tsv','w') as f:
    for n,o,b,a,i,o2 in rows: f.write(f'{o}\t{b}\t{a}\t{sha[n]}\t{n}\n')
print('DONE',round(time.time()-t),'s')
