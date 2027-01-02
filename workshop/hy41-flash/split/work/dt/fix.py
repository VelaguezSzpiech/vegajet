import os,struct,subprocess,sys
sys.path[:0]=['/srv/dev/projects/irongate/sim','/srv/dev-bulk/builds/hy41/split9/wk/tools']
import numpy as np, card, isa, hy41_down_sim as sim, hy41_score_v2 as v2
B='/srv/dev-bulk/builds/hy41/'; LAYER={23:24,21:12,18:5}; BB={23:136,21:110,18:98}
def rtz(a):
    h=a.astype('f2'); return h.view('u2')-(abs(h.astype('f4'))>abs(a)).astype('u2')
def load(fmt):
    with open(B+f'ffn/rows/down{LAYER[fmt]}.bin','rb') as f:
        magic,l,bb,n=struct.unpack('<4sIII',f.read(16)); names=[struct.unpack('<16sQ',f.read(24)) for _ in range(n)]
        d={s.rstrip(b'\0'):f.read(z) for s,z in names}
    ex=np.frombuffer(d[b'experts'],'u4'); ids=np.frombuffer(d[b'ids'],'u4').reshape(4,16); raw=d[b'raw']
    w=np.frombuffer(subprocess.check_output([B+'astra3/pack',str(fmt)],input=raw),'u1')
    rng=np.random.default_rng(LAYER[fmt]); a=rng.normal(size=(64,32,16)).astype('f4')*np.exp(rng.normal(-2,1.5,(64,1,1))).astype('f4')
    up=np.max(abs(a),axis=2)<.5; b=np.packbits(up,axis=1,bitorder='little'); a=a*np.where(up,np.float32(65536.),np.float32(1))[:,:,None]
    hi=rtz(a); x=np.concatenate([hi,rtz((a-hi.view('f2').astype('f4'))*1024)],axis=2)
    return dict(ex=ex,ids=ids,raw=np.frombuffer(raw,'u1'),w=w,x=x,boost=b,up=up)
def args(k,fmt):
    for s in open(B+f'split9/krow/e{k}.txt'):
        p=s.split()
        if p[2]==str(LAYER[fmt]) and 'down_rows' in p[3]: return p
def old(fmt,k,d,mod=B+'draft2/eng28/mod/'):
    p=args(k,fmt); *addr,stride,step,rows,abi=struct.unpack('<7Q4I',bytes.fromhex(p[8]))
    ws=np.zeros(512*stride,'u1'); ws.reshape(512,stride)[d['ex']]=d['w'].reshape(-1,stride)
    lst,c=sim.dr_list(d['ids'],k); done=np.zeros(24,'u4'); y=np.full((k,step),0xffee1234,'u4'); part=np.zeros(24*64*4*256,'u1')
    mem=list(zip(addr,[ws,lst.view('u1'),d['x'].view('u1').ravel().copy(),d['boost'].ravel().copy(),part,done.view('u1'),y.view('u1').ravel()]))
    import glob
    m=next(isa.Code(f) for f in glob.glob(mod+'*.hsaco') if 'down_rows' in f and p[3] in isa.Code(f).kd)
    r=v2.launch(m,p[3],bytes.fromhex(p[8]),(60*1024,1,1),(1024,1,1),mem,dry=False,threads=1); assert not done.any()
    return r,y[:,:1536].copy(),addr,stride,step,lst,c
def show(t,r): print(t,'stock',round(r['v2']['times']['stock'],2),'v2',round(r['us'],2),{q:(round(v/1e6,2) if v>1e5 else round(v,2)) for q,v in r.items() if q in card.OUT and q!='us'},
    'service us',[round(z/1725,2) for z in (r['dram_b']/520,r['l2_b']/1200,r['l1_b']/3840,r['alu']*4*1.06/240,r['lds']/60,r['ta']/60)],flush=True)
if __name__=='__main__':
    print(card.version())
    for f in map(int,sys.argv[1].split(',')):
        d=load(f)
        for k in (2,3,4):
            r=old(f,k,d); show(f'{f} k{k} {r[6]} ',r[0])
