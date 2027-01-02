import sys,json,re,collections
sys.path.insert(0,'/srv/dev-bulk/builds/m5n/engine/src/tools/m5n')
import m5n_gguf as G
g=G.GGUF(sys.argv[1])
for k,v in g.meta.items():
    if not k.startswith('tokenizer'): print(k,'=',v if not isinstance(v,list) or len(v)<90 else len(v))
c=collections.OrderedDict()
for n,(shape,t,off) in g.tensors.items():
    k=(re.sub(r'blk\.\d+\.','blk.N.',n),g.type_info(t)[0],t,shape)
    c.setdefault(k,[0,[],off]); c[k][0]+=1
    m=re.match(r'blk\.(\d+)\.',n)
    if m: c[k][1].append(int(m[1]))
for (n,ty,t,s),(a,l,off) in c.items(): print(a,n,ty,t,list(s),l[:4] if a<10 else (l[:3],l[-2:]))
print('first data',min(o for _,_,o in g.tensors.values()),'end',max(o+g.nbytes(n) for n,(_,_,o) in g.tensors.items()))
