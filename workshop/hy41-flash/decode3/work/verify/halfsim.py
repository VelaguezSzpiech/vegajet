import sys,struct; sys.path[:0]=['/srv/dev/projects/irongate/sim']; import numpy as np,card,isa
O='/srv/dev-bulk/builds/hy41/decode3/verify/'; W=np.load('/srv/dev-bulk/builds/hy41/astra3/fbase/1.npy').view('u1'); print(card.version(),W.size)
for k in (2,3,4):
    c=isa.Code(O+f'half_k{k}.hsaco'); b=isa.Code(f'/srv/dev-bulk/builds/hy41/decode3/hand-en3k/mod/rows_k{k}.hsaco')
    x=np.random.default_rng(k).standard_normal(k*2048,dtype='f4')*.05; y=np.zeros(k*3072,'f4'); z=np.zeros(k*3072,'f4'); p=np.zeros(k*4*3072,'f4')
    A=[1<<40,(1<<40)+(1<<26),(1<<40)+(1<<27),(1<<40)+(3<<26),(1<<40)+(1<<28)]
    m=[(A[0],W),(A[1],x.view('u1')),(A[2],y.view('u1')),(A[3],p.view('u1')),(A[4],z.view('u1'))]
    ka=struct.pack('<4Q2I',A[0],A[1],A[2],A[3],48,3072); r=[]
    for n in ('sh','up'): r.append(card.launch(c,f'vj_half_{n}_k{k}',ka,(48*256,1,1),(256,1,1),m,dry=False,threads=1,par={'dram':520.})['us'])
    q=struct.pack('<7Q14I',A[0],0,0,A[4],0,0,A[1],48,48,48,3072,0,0,0,0,0,0,0,0,1,2048)
    t=card.launch(b,f'vj_hy41_rows_lane8_k{k}',q,(48*512,1,1),(512,1,1),m,dry=False,threads=1,par={'dram':520.})['us']
    print(f'rows {k}: shared half {r[0]:.2f}, routed half {r[1]:.2f}, today {t:.2f} us; values that differ {int((y.view("u4")!=z.view("u4")).sum())} of {y.size}, nonzero {int((z!=0).sum())}',flush=True)
