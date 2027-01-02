# cause.py KS   today's down_rows (IQ4_XS), one resource at a time made free: replay of one trace. Shows what the time hangs on in the simulator.
import sys; from fix import *; import pickle
O=B+'split9/dt/'; d=pickle.load(open(O+'fix23.pkl','rb'))
S={'stock':{},'issue gaps 0':dict(valu_gap=0,lds_gap=0,vm_gap=0,first=0),'memory x100 and latencies /10':dict(dram=52000.,l2=120000.,l1=6400.,lat_l1=15,lat_l2=25,lat_dram=55,lat_lds=7,lat_sm=5,lat_sm_miss=19),'the same and gaps 0':dict(dram=52000.,l2=120000.,l1=6400.,lat_l1=15,lat_l2=25,lat_dram=55,lat_lds=7,lat_sm=5,lat_sm_miss=19,valu_gap=0,lds_gap=0,vm_gap=0,first=0)}
S['scalar latency x3']=dict(lat_sm=135,lat_sm_miss=570)
_l=card.launch
for k in map(int,sys.argv[1].split(',')):
    f=O+'tr.bin'
    v2._launch=lambda *a,**q:_l(*[f if i==14 else z for i,z in enumerate(a)],**q); r=old(23,k,d); 
    x=card.Stored(f).play([{'dram':520.,**s} for s in S.values()],threads=1)
    print('k',k,r[6],{n:round(y['us'],1) for n,y in zip(S,x)},flush=True)
