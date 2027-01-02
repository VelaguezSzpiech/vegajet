import struct,sys,glob,re,collections
base=sys.argv[1]
def rd(f,fmt): return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))
def s(f): n,=rd(f,'Q'); return f.read(n).decode()
def val(f,t):
    sz={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
    if t==8: return s(f)
    if t==9:
        et,n=rd(f,'IQ')
        return [val(f,et) for _ in range(n)]
    return rd(f,sz[t])[0]
tensors=[]; meta={}
for p in sorted(glob.glob(base)):
    with open(p,'rb') as f:
        f.read(4); ver,nt,nkv=rd(f,'IQQ')
        for _ in range(nkv):
            k=s(f); t,=rd(f,'I'); v=val(f,t)
            if not isinstance(v,list): meta[k]=v
        info=[]
        for _ in range(nt):
            n=s(f); nd,=rd(f,'I'); dims=rd(f,'%dQ'%nd); ty,off=rd(f,'IQ'); info.append((n,ty,dims,off))
        al=meta.get('general.alignment',32); start=(f.tell()+al-1)//al*al
        f.seek(0,2); end=f.tell()
        info.sort(key=lambda x:x[3])
        for i,(n,ty,dims,off) in enumerate(info):
            nxt=info[i+1][3] if i+1<len(info) else end-start
            tensors.append((n,ty,dims,nxt-off))
g=collections.defaultdict(lambda:[0,set(),set()])
for n,ty,d,b in tensors:
    k=re.sub(r'blk\.\d+\.','blk.*.',n); e=g[k]; e[0]+=b; e[1].add(ty); e[2].add(d)
for k,(b,t,d) in sorted(g.items(),key=lambda x:-x[1][0]):
    print(f'{k:40s} {b/1e6:10.1f} MB types={sorted(t)} dims={sorted(d)[:3]}')
for k in meta:
    if any(x in k for x in ('expert','head_count','block_count','embedding_length','feed_forward','kv_lora','q_lora')): print(k,meta[k])
