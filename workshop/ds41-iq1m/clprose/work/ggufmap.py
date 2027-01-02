"""Names, types, shapes and file offsets of a GGUF set, without reading any weights."""
import struct,glob,mmap
def table(pattern):
    T={}
    for f in sorted(glob.glob(pattern)):
        h=open(f,'rb'); m=mmap.mmap(h.fileno(),0,access=mmap.ACCESS_READ); o=8; nt,nk=struct.unpack_from('<QQ',m,o); o=24; align=32
        def s(o): n=struct.unpack_from('<Q',m,o)[0]; return m[o+8:o+8+n].decode('utf8','replace'),o+8+n
        size={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
        def skip(t,o):
            if t==8: return s(o)[1]
            if t==9:
                e,n=struct.unpack_from('<IQ',m,o); o+=12
                if e in size: return o+n*size[e]
                for _ in range(n): o=skip(e,o)
                return o
            return o+size[t]
        for _ in range(nk):
            k,o=s(o); t=struct.unpack_from('<I',m,o)[0]; o+=4
            if k=='general.alignment': align=struct.unpack_from('<I',m,o)[0]
            o=skip(t,o)
        L=[]
        for _ in range(nt):
            n,o=s(o); d=struct.unpack_from('<I',m,o)[0]; o+=4; sh=struct.unpack_from(f'<{d}Q',m,o); o+=8*d; t,off=struct.unpack_from('<IQ',m,o); o+=12; L.append((n,t,sh,off))
        base=(o+align-1)//align*align
        for n,t,sh,off in L: T[n]=(f,t,sh,base+off)
    return T
if __name__=='__main__':
    import re,collections
    T=table('/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*.gguf'); print(len(T))
    for n,v in T.items():
        if re.match(r'blk\.(38)\.(ffn|exp)',n) and 'hc' not in n: print(n,v[1:3])
    c=collections.defaultdict(list)
    for n,v in T.items():
        q=re.match(r'blk\.(\d+)\.ffn_gate_exps',n)
        if q: c[v[1]].append(int(q[1]))
    print({k:sorted(set(x)) for k,x in c.items()})
