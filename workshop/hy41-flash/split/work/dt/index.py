# index.py   index-rt.txt = index30 of draft2 + the kernels of vj_hy41_down_rt_* with their argument bytes from the descriptors
import struct
D='/srv/dev-bulk/builds/hy41/split9/engrt/mod/'; out=[l for l in open('/srv/dev/projects/hy41-flash/draft2/work/check/index30.txt')]
for m in (23,21,18):
    f='vj_hy41_down_rt_%d.hsaco'%m; b=open(D+f,'rb').read(); so=struct.unpack_from('<Q',b,40)[0]; n=struct.unpack_from('<H',b,60)[0]
    sh=[struct.unpack_from('<IIQQQQIIQQ',b,so+64*i) for i in range(n)]
    for h in sh:
        if h[1]!=11: continue
        st=sh[h[6]]
        for i in range(h[5]//24):
            nm,_,_,_,v,_=struct.unpack_from('<IBBHQQ',b,h[4]+24*i); e=b.index(b'\0',st[4]+nm); name=b[st[4]+nm:e].decode()
            if not name.endswith('.kd'): continue
            sec=next(x for x in sh if x[3]<=v<x[3]+x[5] and x[1]==1); size=struct.unpack_from('<I',b,sec[4]+v-sec[3]+8)[0]; out.append('%s %s %d %d\n'%(f,name[:-3],size,size))
open('index-rt.txt','w').writelines(out); print(out[-3:])
