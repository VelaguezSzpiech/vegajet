import sys,struct,glob; from pathlib import Path; sys.path.insert(0,'/srv/dev/projects/irongate'); import gguf,inspect
want='blk.7.ffn_gate_inp.weight'
for p in sorted(glob.glob('/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*.gguf')):
    f=open(p,'rb'); r=lambda c:struct.unpack('<'+c,f.read(struct.calcsize('<'+c)))[0]; text=lambda:f.read(r('Q')).decode('utf8','replace')
    def value(t):
        if t==8: return text()
        if t==9:
            e,n=r('I'),r('Q')
            if e in gguf.SCALAR: f.seek(struct.calcsize('<'+gguf.SCALAR[e])*n,1); return
            for _ in range(n): value(e)
            return
        return r(gguf.SCALAR[t])
    f.read(4); r('I'); n,k=r('Q'),r('Q'); al=32
    for _ in range(k):
        a=text(); v=value(r('I'))
        if a=='general.alignment': al=v
    hit=None
    for _ in range(n):
        a=text(); s=[r('Q') for _ in range(r('I'))]; t,o=r('I'),r('Q')
        if a==want: hit=(s,t,o)
    if hit:
        b=(f.tell()+al-1)//al*al; f.seek(b+hit[2]); d=f.read(384*10240); open('router7.bin','wb').write(d); print(p,hit,len(d)); break
