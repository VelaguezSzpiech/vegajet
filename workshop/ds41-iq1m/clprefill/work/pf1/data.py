# first 768 gate rows of expert 0 for each wanted type, plus Down
import struct,sys,re,pathlib
root=pathlib.Path(sys.argv[1]).parent; assert (root/'VERIFIED').exists()
sz=[1,1,2,2,4,4,4,1,None,None,8,8,8]; bb={41:36,19:50,17:74,29:56,16:66}; done=set()
def un(s): return struct.unpack('<'+s,f.read(struct.calcsize('<'+s)))
def text(): return f.read(un('Q')[0])
def skip(t):
    if t==8: text()
    elif t==9:
        a,n=un('IQ')
        if a==8:
            for _ in range(n): text()
        else: f.seek(sz[a]*n,1)
    else: f.seek(sz[t],1)
for p in sorted(root.glob('*-of-00005.gguf')):
    with p.open('rb') as f:
        magic,v,nt,nk=un('4sIQQ'); align=32
        for _ in range(nk):
            name=text(); t,=un('I')
            if name==b'general.alignment': align,=un('I')
            else: skip(t)
        L=[]
        for _ in range(nt):
            name=text(); n,=un('I'); d=un('Q'*n); ty,off=un('IQ')
            m=re.fullmatch(rb'blk\.(\d+)\.ffn_(gate|down)_exps\.weight',name)
            if m and ty in bb: L.append((m[2].decode(),ty,d,off,name))
        s=(f.tell()+align-1)//align*align
        for op,ty,d,off,name in L:
            if (op,ty) in done: continue
            done.add((op,ty)); nb=d[0]//256*bb[ty]; keep=nb if op=='gate' else 3*bb[ty]; out=bytearray()
            for r in range(768): f.seek(s+off+r*nb); out+=f.read(keep)
            open(f'pf1/real_{op}_{ty}.bin','wb').write(out); print(op,ty,name.decode(),d,len(out))
