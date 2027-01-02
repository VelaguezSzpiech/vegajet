# Independent proof for every pc tried by the Q8 baseline. q8s uses exactly the grid checked by --cpu.
import re, pathlib
src=pathlib.Path('../src/tools/hy41_q8s_probe.cpp').read_text()
for name,body in re.findall(r'    \{"(\w+)", (\{\{.*?\}\}), ',src):
    ms=[(int(m),int(n),int('SwiGlu' in extra)) for m,n,extra in re.findall(r'\{(\d+), (\d+)([^}]*)\}',body)]
    if len(set(n for m,n,k in ms))!=1 or 'kQ8sStore' in body:continue
    n=ms[0][1]; sub=3 if n==1024 else 1; nb=n//256*sub
    if n%256 or not any(nb<=a<nb+4 for a in (8,12,24)):continue
    units=[(m+sub-1)//sub for m,n,k in ms]; total=sum(units)
    assert 0<total*nb*272<=256*1024**2
    for pc in (2,3,4,7):
        for (m,n,k),u in zip(ms,units):
            steps=u>>k; ng=min(steps,max(1,(60*pc*u+total//2)//total)); q,r=divmod(steps,ng)
            if ((((q+(r>0))<<k)+1)*nb>1024):
                assert name=='full' and pc in (2,3)
                print(name,pc,'rejected by q8_plan before launch'); continue
            end=0
            for i in range(ng):
                start=(i*q+min(i,r))<<k; count=(q+(i<r))<<k
                assert start==end and count>0 and (count+1)*nb<=1024 and (count*sub>>k)<=16*nb
                end=start+count
                assert end*nb*272<=u*nb*272 and nb*256==n*sub
            assert end==u
    print(name,'all four baseline grids in bounds')
