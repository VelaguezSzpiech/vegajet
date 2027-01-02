# fixed part of every launch kind of the prefill (2 x time at 64 rows - time at 128 rows, MEASURED single launches card 0) against the size of its code
import re,subprocess,sys,collections
P='/srv/dev/projects/hy41-flash/prefill/work/cards/'; M='/srv/dev-bulk/builds/hy41/prefill/engine_v10/mod/'
size={}
for m in ('gemm','attn','expert','moe','step'):
    o=subprocess.run(['/opt/rocm-6.4.1/llvm/bin/llvm-readelf','-sW',M+f'vj_hy41_prefill_{m}.hsaco'],capture_output=True,text=True).stdout
    for l in o.splitlines():
        a=l.split()
        if len(a)==8 and a[3]=='FUNC': size[a[7]]=int(a[2],0)
def sec(f,head):
    t=open(P+f).read(); i=t.index(head); j=t.index('MEASURED',i); L=[]
    for l in t[j:].split('\n')[1:]:
        m=re.match(r'  (\w+)\s+(\d+) x (\d+)\s+([\d.]+) us',l)
        if not m: break
        L.append((m[1],int(m[2])*int(m[3]),float(m[4])))
    return L
def last(f,head):   # v6 log: the list printed after A/B line
    t=open(P+f).read(); i=t.index(head); L=[]
    for l in t[i:].split('\n')[1:]:
        m=re.match(r'  (\w+)\s+(\d+) x (\d+)\s+([\d.]+) us',l)
        if m: L.append((m[1],int(m[2])*int(m[3]),float(m[4])))
        elif L: break
    return L
pairs=[(last('v6-64-c0.log','A/B attention layer 2 (pos=5120)'),sec('v7-128-c0.log','attention layer 2 (window)')),(last('v6-64-c0.log','A/B attention layer 1 (pos=0)'),sec('v7-128-c0.log','positions 0..127')),(last('v7-64-c0.log','A/B FFN layer 30'),sec('v7-128-c0.log','FFN layer 30'))]
R=[]
for a,b in pairs:
    assert [x[0] for x in a]==[x[0] for x in b],([x[0] for x in a],[x[0] for x in b])
    for i,(x,y) in enumerate(zip(a,b)): R.append((x[0][11:],size.get(x[0],0),x[1],y[1],x[2],y[2],2*x[2]-y[2]))
print('kernel                code bytes  groups 64/128   us at 64 / 128    fixed   us per KiB')
for r in sorted(R,key=lambda r:r[1]): print(f'{r[0]:20}{r[1]:9} {r[2]:6} {r[3]:6} {r[4]:9.1f} {r[5]:7.1f} {r[6]:8.1f} {r[6]/(r[1]/1024):7.1f}')
import numpy as np
A=np.array([[r[1]/1024,1] for r in R]); f=np.array([r[6] for r in R]); c,*_=np.linalg.lstsq(A,f,rcond=None); print('fit fixed = %.1f us per KiB of code + %.1f; correlation %.2f'%(c[0],c[1],np.corrcoef(A[:,0],f)[0,1]))
