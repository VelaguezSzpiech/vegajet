"""ic.py   placement exactly as core/kfd_code_pack.hpp (tails as the engine keeps them) + instruction cache (32 KiB, 4 ways, 64 B, LRU) over the real launch list; second step counts"""
import sys,glob,collections
sys.path.insert(0,'/srv/dev-bulk/builds/hy41/plain/w-rows/tools'); import hy41_icache as I
E='/srv/dev-bulk/builds/hy41/draft2/'
def sizes(mods=('eng16','eng15')):
    s={}
    for d in mods:
        for f in glob.glob(E+d+'/mod/*.hsaco'):
            for k,(v,n) in I.functions(f).items(): s.setdefault(k,n)
    return s
SZ=sizes()
def pack(path):
    it=[]
    for l in open(path):
        w=l.split(); n=[x for x in w[3].split(',') if x!='-']
        if not any('site' in x or 'split_pick' in x or x=='self' for x in n): n=[]
        it.append((w[1],int(w[2]),n))
    return it
def layout(items,size=SZ,pad={}):
    pos=(len(items)*64+4095)&~4095; at={}; 
    for k,wv,nx in items:
        pos+=pad.get(k,0); at[k]=pos; pos+=size[k]
        t=[x for x in nx if x=='self' or x!=k]
        if t:
            blocks=sum((size[k if x=='self' else x]+4095)//4096 for x in t)
            pos+=4*((0 if wv<128 else 3)+7+7*blocks+2)
        pos=(pos+255)&~255
    return at,pos
def launches(dump,card='0',end=True):
    r=[]
    for s in open(dump):
        p=s.split()
        if p[0]=='LAUNCH' and p[1]==card: r.append((int(p[2]),p[3],p[4]))
    return r
def walk(L,at,size=SZ,ways=4,sets=128):
    c=[collections.OrderedDict() for _ in range(sets)]; out=[]
    for rnd in(0,1):
        for l,k,w in L:
            m=0
            for x in range(at[k]//64,(at[k]+size[k]-1)//64+1):
                s=c[x%sets]
                if x in s: s.move_to_end(x)
                else:
                    m+=1; s[x]=1
                    if len(s)>ways: s.popitem(last=False)
            if rnd: out.append(m)
    return out
