# sl1.py   ONE row, layer 24 IQ4_XS: down64 against downsl, down launch alone, stock and v2 (the change the cards paid 59 us a step for)
import pickle; from one import *
O=B+'split9/dt/'; d=pickle.load(open(O+'fix23.pkl','rb')); A=[(1<<40)+i*(1<<30) for i in range(9)]; M=B+'draft2/eng28/mod/'
idx=np.searchsorted(d['ex'],d['ids'][0]).astype('u4'); rng=np.random.default_rng(1); a=rng.normal(size=(16,512)).astype('f4')*.1; wt=np.full(16,1/16,'f4'); z=a*wt[:,None]
z=z.reshape(16,32,16); up=np.max(abs(z),axis=2)<.5; z=z*np.where(up,np.float32(65536),np.float32(1))[:,:,None]; hi=rtz(z); x=np.concatenate([hi,rtz((z-hi.view('f2').astype('f4'))*1024)],axis=2)
q=qa(x,up); t=d['tiles']; n=t.shape[1]
def run(name,ka,extra,ref=None):
    y=np.zeros(1536,'f4'); m=[(A[0],t.ravel()),(A[1],idx.view('u1')),(A[5],np.zeros(262144,'u1')),(A[6],np.zeros(1536,'u1')),(A[7],y.view('u1'))]+extra
    return v2.launch(isa.Code(M+name+'.hsaco'),name,ka,(768*128,1,1),(128,1,1),m,dry=False,threads=1,reference=ref),y
r0,y0=run('vj_hy41_down_x64_23',struct.pack('<7Q2I',A[0],A[1],A[2],A[3],A[5],A[6],A[7],n,0x58363444),[(A[2],wt.view('u1').copy()),(A[3],a.view('u1').ravel().copy())])
r1,y1=run('vj_hy41_down_sl_23',struct.pack('<7Q2I',A[0],A[1],A[2],A[4],A[5],A[6],A[7],n,0x534c3634),[(A[4],q.view('u1').ravel())],r0)
print('bits differ',int((y0.view('u4')!=y1.view('u4')).sum()),'nonzero',int((y0!=0).sum())); show('down64',r0); show('downsl',r1)
