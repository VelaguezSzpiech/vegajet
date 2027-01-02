# dense.py   the same law for the dense products (64 rows x chunk columns x 32 tokens a wave), fitted on rows64a only, predicts heads64a and the engine
import numpy as np
from scipy.optimize import least_squares
MAC=256*4/1725.
# launch = list of (rows, cols, chunk, matrices); waves of a launch share the 240 vector units
def tm(x,L,new,N=64):
    c,l,a0,s=(x[0],x[1],x[2],x[3]) if not new else (x[0],x[4],x[5],x[3]); W=[(r//64*-(-cc//ch)*(N//32)*m,ch) for r,cc,ch,m in L]; tot=sum(w for w,_ in W); cap=4
    lat=max((l*ch/256) for _,ch in W); work=sum(w*ch/256*(a0+MAC*32) for w,ch in W)/240; k=tot/240
    part=sum(r*-(-cc//ch)*N*m*4/1e6 for r,cc,ch,m in L); full=lat*max(1.,k/cap); return c+(full**3+work**3)**(1/3)+s*part
RD=[(1536,3072),(512,3072),(512,3072)]
A=[([[(3072,5632,512,1)]],0,395.0),([[(3072,5632,512,1)]],1,281),([[(3072,5632,256,1)]],1,281),([[(3072,512,64,1)]],0,135.6),([[(3072,512,64,1)]],1,78),([[(3072,512,128,1)]],1,73.6),([[(3072,512,256,1)]],1,66.6),([[(3072,512,512,1)]],1,89.5),
 ([[(1024,3072,512,1),(5632,3072,512,1)],[(576,3072,128,1)]],0,556.6),([[(1024,3072,512,1),(5632,3072,512,1),(576,3072,256,1)]],1,342.5),([[(1024,3072,256,1),(5632,3072,256,1),(576,3072,128,1)]],1,360.7),
 ([[(512,3072,128,1)],[(r,c,512,1) for r,c in RD]],0,369.6),([[(r,c,512,1) for r,c in RD]+[(512,3072,256,1)]],1,246),([[(r,c,512,1) for r,c in RD]+[(512,3072,128,1)]],1,232.5),([[(r,c,256,1) for r,c in RD]+[(512,3072,128,1)]],1,241)]
P=lambda x,a: x[6]+sum(tm(x,L,a[1]) for L in a[0])     # x[6]: a submit, once a probe, never in the engine
x=least_squares(lambda x:[P(x,a)/a[2]-1 for a in A],[10,40,5,5,20,5,20],bounds=([0]*7,[80,200,60,30,200,60,80])).x
print('c %.0f | today latency %.1f, decode %.1f | sums %.1f us/MB | new latency %.1f decode %.1f | submit %.0f'%tuple(x)); print('fit model/measured',' '.join('%.2f'%(P(x,a)/a[2]) for a in A))
H=[('q_b window',(5632,1024,256,1),(5632,1024,256,1),173.0,137.6,30),('q_b sparse',(2816,1024,128,1),(2816,1024,256,1),157.4,100.9,11),('v_b window',(256,512,128,22),(256,512,256,22),153.6,108.9,30),('v_b sparse',(256,512,64,11),(256,512,128,11),173.7,84.3,11),('routed_up',(3072,1536,256,1),(3072,1536,256,1),158.9,125.1,40)]
S=0
for n,a,b,t,u,lay in H: p,q=x[6]+tm(x,[a],0),x[6]+tm(x,[b],1); S+=(p-q)*lay/64; print(f'  {n:11} today {p:4.0f} ({t:.0f} MEASURED) new {q:4.0f} ({u:.0f})')
print(f'heads64 saving predicted {S:.0f}, MEASURED one-card sum 84')
def en(): 
    ch=lambda L0,L1,k:(sum(tm(x,l,0) for l in L0)-sum(tm(x,l,1) for l in L1))*k/64
    e=ch(A[8][0],A[9][0],30)+ch([[(3072,5632,512,1)]],[[(3072,5632,512,1)]],30)
    e+=ch([[(1024,3072,512,1),(2816,3072,512,1)],[(576,3072,128,1)]],[[(1024,3072,512,1),(2816,3072,512,1),(576,3072,256,1)]],12)+ch([[(3072,2816,512,1)]],[[(3072,2816,512,1)]],12)
    return e+ch(A[11][0],A[13][0],41)+ch([[(3072,512,64,1)]],[[(3072,512,128,1)]],41)
print(f'dense arm predicted {en():.0f}, MEASURED in the engine 269 to 278')
