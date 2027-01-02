import json, struct, sys, numpy as np
D="$MNT/e/models-test/deepseek-v4.1-flash-1214"
wm=json.load(open(f"{D}/model.safetensors.index.json"))["weight_map"]
hcache={}
def hdr(s):
    if s not in hcache:
        with open(f"{D}/{s}","rb") as f:
            n=struct.unpack("<Q",f.read(8))[0]; hcache[s]=(8+n,json.loads(f.read(n)))
    return hcache[s]
def raw(name):
    s=wm[name]; base,h=hdr(s); m=h[name]; a,b=m["data_offsets"]
    with open(f"{D}/{s}","rb") as f: f.seek(base+a); buf=f.read(b-a)
    return m["dtype"],m["shape"],buf
# E4M3FN LUT
lut=np.zeros(256,np.float32)
for i in range(256):
    s=-1.0 if i&0x80 else 1.0; e=(i>>3)&0xF; m=i&7
    if e==15 and m==7: lut[i]=np.nan
    elif e==0: lut[i]=s*(m/8.0)*2.0**-6
    else: lut[i]=s*(1+m/8.0)*2.0**(e-7)
def fp8w(prefix):
    dt,sh,b=raw(prefix+".weight"); assert dt=="F8_E4M3",dt
    w=lut[np.frombuffer(b,np.uint8)].reshape(sh)
    dt2,ss,sb=raw(prefix+".scale"); assert dt2=="F8_E8M0"
    sc=np.exp2(np.frombuffer(sb,np.uint8).astype(np.float32)-127).reshape(ss)
    br,bc=sh[0]//ss[0],sh[1]//ss[1]
    return w*np.repeat(np.repeat(sc,br,0),bc,1)
def q4(w):
    g=w.reshape(-1,32); s=np.abs(g).max(1,keepdims=True)/7.0; s=s.astype(np.float16).astype(np.float32)
    s[s==0]=1; q=np.clip(np.rint(g/s),-8,7); return (q*s).reshape(w.shape)
rng=np.random.default_rng(0)
def stats(w,name):
    r=q4(w); e=r-w; rel=np.linalg.norm(e)/np.linalg.norm(w); w6=w.astype(np.float64); r6=r.astype(np.float64); cos=(w6*r6).sum()/np.sqrt((w6*w6).sum()*(r6*r6).sum())
    x=rng.standard_normal((w.shape[1],8)).astype(np.float32)
    y=w@x; yr=r@x; ry=np.linalg.norm(yr-y)/np.linalg.norm(y)
    k=((w-w.mean())**4).mean()/w.var()**2
    print(f"{name:44s} shape={list(w.shape)} kurt={k:6.2f} W4 cos={cos:.5f} relL2={rel:.4f}  y=Wx(gauss x) relL2={ry:.4f}",flush=True)
for L in [int(a) for a in sys.argv[1:]]:
    for role in ["attn.wq_b","attn.wo_b","attn.wo_a","ffn.shared_experts.w1","ffn.shared_experts.w2","ffn.shared_experts.w3"]:
        stats(fp8w(f"layers.{L}.{role}"),f"L{L}.{role}")
