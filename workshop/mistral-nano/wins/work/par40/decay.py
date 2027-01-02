import sys,numpy as np; sys.path.insert(0,'/srv/dev-bulk/builds/m5n/scan')
import struct
path=sys.argv[1]; f=open(path,'rb')
r=lambda t:struct.unpack('<'+t,f.read(struct.calcsize('<'+t)))[0]
s=lambda:f.read(r('Q')).decode('utf-8','replace')
F={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def val(t):
    if t in F: return r(F[t])
    if t==8: return s()
    et=r('I');n=r('Q');return [val(et) for _ in range(n)]
f.read(4);r('I');nt=r('Q');nk=r('Q')
for _ in range(nk): s();val(r('I'))
ts=[]
for _ in range(nt):
    n=s();nd=r('I');d=[r('Q') for _ in range(nd)];t=r('I');o=r('Q');ts.append((n,t,d,o))
base=(f.tell()+31)//32*32
for n,t,d,o in ts:
    if t==0 and 'ssm' in n and n.split('.')[1] in('0','1','9','39'):
        a=np.fromfile(path,'<f4',int(np.prod(d)),offset=base+o); print(n,d,'min %.4g max %.4g finite %s'%(a.min(),a.max(),np.isfinite(a).all()))
