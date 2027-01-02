# Paired offline IronGate ISA replay. No device runtime or fake KFD.
import os,sys,struct,pathlib,gc
import numpy as np
import card,isa
B=pathlib.Path('/srv/dev-bulk/builds/hy41/s1227b/spe')
W='/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf'
f=open(W,'rb')
rng=np.random.default_rng(726)
print('SIM ESTIMATE',card.version(),flush=True)
objs={}
def run(mod,kn,args,g,segs):
    if mod not in objs: objs[mod]=isa.Code(str((B/'v3' if mod=='split16' else B)/f'vj_hy41_prefill_{mod}.hsaco'))
    r=card.launch(objs[mod],'vj_hy41_pre_'+kn,args,(g*256,1,1),(256,1,1),segs,dry=False,threads=3)
    assert not any(card.soft.last),card.soft.last
    return r['us']
addrs=[0x200000000+i*0x20000000 for i in range(12)]
def seg(*arr):return [(a,v.reshape(-1).view('u1')) for a,v in zip(addrs,arr)]
def weights(off,s,n):
    buf=np.empty((n,s),np.uint8)
    for i in range(n):
        f.seek(off+3*s*i); assert f.readinto(buf[i])==s
    return buf

def sim(n,t,fmt,s,g,u):
    code={16:'iq2xxs',22:'iq2s',18:'iq3xxs',21:'iq3s',23:'iq4xs'}[fmt]
    m='wide' if fmt!=23 else 'expert'; form='v9' if fmt!=23 else 'v7'
    tasks=np.arange(n,dtype='u4'); rng.shuffle(tasks)
    lut=np.fromfile(B/f'lut{fmt}',dtype='u1'); cnt=np.array([n],dtype='u4')
    x=rng.standard_normal((n,t,1536),dtype='f4'); x[0,0]=0
    st=np.abs(x).max(axis=-1)/np.float32(32639)
    q=np.rint(x/np.where(st[:,:,None]>0,st[:,:,None],np.float32(1))).astype('i4')
    hi=(q+128)>>8; lo=q-hi*256
    raw=x.transpose(0,2,1).copy(); packed=np.full_like(raw,0xdeadbeef,dtype='u4')
    packed[:,:768,:]=np.stack([hi,lo],axis=2).astype('i1').view('u4').transpose(0,3,2,1).reshape(n,768,t)
    packed[:,768,:]=st.view('u4')
    ptr=addrs[:8]; ptr[1]=ptr[0]+s
    args=struct.pack('<8Q4I',*ptr,2*s,2*s,n,240)
    times=[]; result=[]
    for mod,kind,data in [(m,form,raw),('split16','split16',packed)]:
        y=np.full(n*t*512,np.nan,dtype='f4'); z=y.copy()
        times.append(run(mod,f'up_{code}_{kind}_t{t}',args,240,[(addrs[0],g.reshape(-1))]+seg(g,g,tasks,data,y,lut,z,cnt)[2:]))
        assert np.isfinite(y).all() and np.isfinite(z).all()
        result.append(np.concatenate([y,z]).astype('f8'))
    err=np.linalg.norm(result[1]-result[0])/np.linalg.norm(result[0]); assert err<.0002,err
    print(code,n,t,*[round(x,3) for x in times],round(1-times[1]/times[0],4),'relL2',round(err,8),flush=True)

def quant():
    x=rng.standard_normal((128,1536),dtype='f4'); x[0]=0; x[2,3]=128
    y=np.full_like(x,np.nan)
    us=run('split16','split16_u',struct.pack('<QQII',*addrs[:2],128,0),128,seg(x,y))
    step=np.abs(x).max(axis=1)/np.float32(32639)
    q=np.rint(x/np.where(step[:,None]>0,step[:,None],np.float32(1))).astype('i4')
    digits=y[:,:768].copy().view('i1').reshape(128,384,2,4).astype('i4')
    got=(digits[:,:,0]*256+digits[:,:,1]).reshape(x.shape)
    assert np.abs(got-q).max()<=1 and not got[0].any() and np.allclose(y[:,768],step,atol=0)
    print('quant',us,'max_integer_diff',np.abs(got-q).max(),flush=True)
    cnt=np.array([144,112,128,168],dtype='u4')
    slots=[int(k)*t for k,t in zip(cnt,[8,4,2,1])]
    toks=[rng.integers(0,128,n,dtype='u4') for n in slots]
    dst=[np.full(n*1536,0xdeadbeef,'u4') for n in slots]
    for t in toks:t[-1]=0xffffffff
    v=seg(x,y,cnt,*toks,*dst)
    p=addrs
    args=struct.pack('<29Q6IfI',*[0]*5,p[2],*[0]*6,*p[3:7],0,*p[7:11],0,*[0]*5,p[0],0,*cnt,0,128,0.,64)
    base=run('moe','gather_all',args,384,v)
    for buf in dst: buf.fill(0xdeadbeef)
    candidate=run('split16','gather_split16',struct.pack('<11QII',*p[:11],128,64),384,v)
    for t,buf,tok in zip([8,4,2,1],dst,toks):
        data=buf.reshape(-1,1536,t).transpose(0,2,1).reshape(-1,1536)
        n=769 if t>1 else 1536
        assert np.array_equal(data[:-1,:n],(y if t>1 else x).view('u4')[tok[:-1],:n])
        assert (data[-1,:n]==0).all() and (data[:,n:]==0xdeadbeef).all()
    print('gather',base,candidate,'incl quant',candidate+us,flush=True)
quant()
rows=[list(map(int,l.split())) for l in (B/'offsets').read_text().splitlines()]
for i in [3,4,0,1,2]:
    layer,fmt,s,go=rows[i*2]; uo=rows[i*2+1][-1]
    if len(sys.argv)>1 and str(layer) not in sys.argv[1:]: continue
    g=np.empty((144,2,s),dtype='u1');g[:,0]=weights(go,s,144);g[:,1]=weights(uo,s,144);u=None
    for t,n in [(8,144),(4,112),(2,128)]:sim(n,t,fmt,s,g,u)
    del g,u;gc.collect()
