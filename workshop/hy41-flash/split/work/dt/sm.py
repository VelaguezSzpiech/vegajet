# sm.py   does a slower scalar read explain the card? one factor on its latency for today's kernel at 2, 3, 4 rows, the one-row tile kernel, and the new one
import sys; from one import *; import pickle
O=B+'split9/dt/'; d=pickle.load(open(O+'fix23.pkl','rb')); f=O+'tr.bin'; F=(1,1.5,2,2.5,3); P=[dict(dram=520.,lat_sm=45*x,lat_sm_miss=190*x) for x in F]; _l=v2._launch
say=lambda n:print(n,[round(y['us'],1) for y in card.Stored(f).play(P,threads=1)],flush=True); print('factor',F)
v2._launch=lambda *a,**q:_l(*[f if i==14 else z for i,z in enumerate(a)],**q)
A=[(1<<40)+i*(1<<30) for i in range(8)]; idx=np.searchsorted(d['ex'],d['ids'][0]).astype('u4'); q=qa(d['x'][:16],d['up'][:16])
v2.launch(isa.Code(B+'draft2/eng28/mod/vj_hy41_down_sl_23.hsaco'),'vj_hy41_down_sl_23',struct.pack('<7Q2I',*A[:7],d['tiles'].shape[1],0x534c3634),(768*128,1,1),(128,1,1),[(A[0],d['tiles'].ravel()),(A[1],idx.view('u1')),(A[3],q.view('u1').ravel()),(A[4],np.zeros(196608,'u1')),(A[5],np.zeros(1536,'u1')),(A[6],np.zeros(6144,'u1'))],dry=False,threads=1)
say('one row, downsl (card 12.6)')
for k,m in ((4,49.4),):
    old(23,k,d); say(f'today k{k} (card {m})')
    r0,y0,addr,stride,step,lst,cnt=pickle.load(open(O+f'old23-{k}.pkl','rb')); ws=np.zeros(512*stride,'u1'); ws.reshape(512,stride)[d['ex']]=d['tiles']
    mem=list(zip(addr,[ws,lst.view('u1'),d['x'].view('u1').ravel().copy(),d['boost'].ravel().copy(),np.zeros(24*64*4*256,'u1'),np.zeros(1536,'u1'),np.zeros(k*step*4,'u1')]))
    for n,W in (('c16',16),('c12s',12)): v2.launch(isa.Code(O+n+'.hsaco'),'vj_hy41_down_rt_23',struct.pack('<7Q4I',*addr,stride,step,k,0x44525431),(60*64*W,1,1),(64*W,1,1),mem,dry=False,threads=1); say(f'  new {n} k{k}')
