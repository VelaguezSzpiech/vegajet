import sys; exec(open('cause2.py').read().split('_l=card')[0]); from one import *
for k in (2,4):
    r0,y0,addr,stride,step,lst,cnt=pickle.load(open(O+f'old23-{k}.pkl','rb')); ws=np.zeros(512*stride,'u1'); ws.reshape(512,stride)[d['ex']]=d['tiles']; f=O+'tr.bin'
    mem=list(zip(addr,[ws,lst.view('u1'),d['x'].view('u1').ravel().copy(),d['boost'].ravel().copy(),np.zeros(24*64*4*256,'u1'),np.zeros(1536,'u1'),np.zeros(k*step*4,'u1')]))
    card.launch(isa.Code(O+'c16.hsaco'),'vj_hy41_down_rt_23',struct.pack('<7Q4I',*addr,stride,step,k,0x44525431),(60*1024,1,1),(1024,1,1),mem,dry=False,threads=1,save=f,par={'dram':520.})
    S['scalar reads x3 slower (4 -> 12 cycles is not a parameter: latency 135/570)']=dict(lat_sm=135,lat_sm_miss=570)
    print('new k',k,{n[:40]:round(y['us'],1) for n,y in zip(S,card.Stored(f).play([{'dram':520.,**s} for s in S.values()],threads=1))},flush=True)
