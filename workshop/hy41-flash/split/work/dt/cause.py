# cause.py KS   today's down_rows (IQ4_XS), one resource at a time made free: replay of one trace. Shows what the time hangs on in the simulator.
import sys; from fix import *; import pickle
O=B+'split9/dt/'; d=pickle.load(open(O+'fix23.pkl','rb'))
S={'stock':{},'scalar reads at once':dict(lat_sm=1,lat_sm_miss=1),'local memory at once':dict(lat_lds=1),'address units free':dict(ta=0),'L1 x100':dict(l1=6400.),'card memory+L2 x100':dict(dram=52000.,l2=120000.),'arithmetic free':dict(valu_cost=.01),'all latencies /10':dict(lat_l1=15,lat_l2=25,lat_dram=55,lat_lds=7,lat_sm=5,lat_sm_miss=19)}
_l=card.launch
for k in map(int,sys.argv[1].split(',')):
    f=O+'tr.bin'
    v2._launch=lambda *a,**q:_l(*[f if i==14 else z for i,z in enumerate(a)],**q); r=old(23,k,d); 
    x=card.Stored(f).play([{'dram':520.,**s} for s in S.values()],threads=1)
    print('k',k,r[6],{n:round(y['us'],1) for n,y in zip(S,x)},flush=True)
