import sys,struct,io,urllib.request,csv
sys.path.insert(0,'/srv/dev-bulk/builds/m5n/scan')
from neurons import *
url=open('/srv/ai/work/mistral5-nano-gguf/urls.txt').readline().strip(); TOTAL=55182847168
def get(a,n):
    return urllib.request.urlopen(urllib.request.Request(url,headers={'Range':f'bytes={a}-{a+n-1}'}),timeout=120).read()
f=io.BytesIO(get(0,62914560))
r=lambda fmt:struct.unpack('<'+fmt,f.read(struct.calcsize(fmt)))[0]
s=lambda:f.read(r('Q'))
F={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def val(t):
    if t in F: return r(F[t])
    if t==8: return s()
    et=r('I');n=r('Q');[val(et) for _ in range(n)]
f.read(4); r('I'); nt=r('Q'); nk=r('Q')
for _ in range(nk): s(); val(r('I'))
off={}
for _ in range(nt):
    n=s().decode();nd=r('I');[r('Q') for _ in range(nd)];r('I');off[n]=r('Q')
base=(f.tell()+31)//32*32
size=768*4096//32*17
layers=sorted(int(n.split('.')[1]) for n in off if n.endswith('ffn_up_exps.weight'))
print('layer expert dead_w1_rows dead_w2_cols dead_either zero_frac_w2')
for L in layers:
    for e in (0,257):
        u=get(base+off[f'blk.{L}.ffn_up_exps.weight']+e*size,size); d=get(base+off[f'blk.{L}.ffn_down_exps.weight']+e*size,size)
        a,b,c,z=dead(u,d); print(L,e,a,b,c,round(z,3),flush=True)
