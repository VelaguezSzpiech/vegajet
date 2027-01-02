# pre_lists_cmp.py MERGED RELEASE   the prefill launches of the merged program (sw- case) against those of the release engine for the same text (LAUNCH_RAW of the stand-ins), card by card, in order.
# Equal: kernel, sizes, barrier, every argument that is no address. Addresses: one place there is always the same place here, and back (one to one over the whole run). Only allowed difference: the word of gate_stride and up_stride (+64) in the kernels vj_hy41_pre_up_*, and there each new stride must be the sum of two strides of the release (gate and up of an expert side by side), the same for both; a launch without an up address (+8) has one matrix only and keeps the unused second stride.
# The comparison has to see a changed word, a changed address, a wrong stride and two swapped launches.
import struct,sys
LO=(66<<39)+0x1000000000; HI=LO+0x1800000000      # both runs with SLIDE_K=66
def read(p):
    b=open(p,'rb').read(); at=0; out=[]
    while at<len(b):
        h=struct.unpack_from('<9I',b,at); at+=36; n=b[at:at+h[0]].decode(); at+=h[0]; out.append((n,h[2:],b[at:at+h[1]])); at+=h[1]
    return out
def pre(l):
    keep=[x for x in l if (x[0].startswith('vj_hy41_pre_') or x[0] in extra) and x[0]!='vj_hy41_pre_copy' and 'stamp' not in x[0]]
    return keep
bad=0; extra=set(); word=lambda k,o: int.from_bytes(k[o:o+8],'little'); two=lambda v:(v&0xffffffff,v>>32)
def cmp(a,b):
    there,here={},{}; strides=addr=0
    if len(a)!=len(b) or not a: return f'{len(a)} against {len(b)} launches',0,0,0
    old={s for y in b if y[0].startswith('vj_hy41_pre_up_') for s in two(word(y[2],64)) if s}; sums={p+q for p in old for q in old}
    for i,(x,y) in enumerate(zip(a,b)):
        if x[0]!=y[0] or x[1]!=y[1] or len(x[2])!=len(y[2]): return f'launch {i}: {x[0]} {x[1]} against {y[0]} {y[1]}',0,0,0
        for o in range(0,len(x[2]),8):
            u,v=word(x[2],o),word(y[2],o)
            if LO<=u<HI and LO<=v<HI:
                addr+=1
                if there.setdefault(u,v)!=v or here.setdefault(v,u)!=u: return f'launch {i} {x[0]} +{o}: place {u:x} against {v:x}, before {there[u]:x} and {here[v]:x}' if v in here else f'launch {i} {x[0]} +{o}: place',0,0,0
            elif x[0].startswith('vj_hy41_pre_up_') and o==64:
                strides+=1
                (g,p),(h,q),up=two(u),two(v),word(x[2],8)
                if g not in sums or (p!=g if up else p!=q): return f'launch {i} {x[0]}: strides {two(u)} against {two(v)}',0,0,0
            elif u!=v: return f'launch {i} {x[0]} +{o}: {u:x} against {v:x}',0,0,0
    return None,addr,len(there),strides
def change(a,j,o,v): k=bytearray(a[j][2]); k[o:o+8]=v.to_bytes(8,'little'); x=list(a); x[j]=(a[j][0],a[j][1],bytes(k)); return x
for c in range(3):
    a,b=pre(read(f'{sys.argv[1]}.{c}')),pre(read(f'{sys.argv[2]}.{c}')); why,addr,places,strides=cmp(a,b); seen=None
    if not why:
        h=len(a)//2; j=next(j for j in range(h,len(a)) if a[j][0].startswith('vj_hy41_pre_up_')); s1=cmp(change(a,j,64,word(a[j][2],64)^2),b)[0]
        j,o=next((j,o) for j in range(h,len(a)) for o in range(0,len(a[j][2])-7,8) if LO<=word(a[j][2],o)<HI); s2=cmp(change(a,j,o,word(a[j][2],o)^128),b)[0]
        j,o=next((j,o) for j in range(h,len(a)) for o in range(0,len(a[j][2])-7,8) if not a[j][0].startswith('vj_hy41_pre_up_') and not LO<=word(a[j][2],o)<HI); s3=cmp(change(a,j,o,word(a[j][2],o)^1),b)[0]
        x=list(a); j=next(j for j in range(h,len(a)-1) if a[j][:2]!=a[j+1][:2]); x[j],x[j+1]=x[j+1],x[j]; s4=cmp(x,b)[0]; seen=bool(s1 and s2 and s3 and s4)
    bad+=bool(why) or not seen; print(f'card {c}: {len(a)} prefill launches, {addr} addresses, {places} places, {strides} stride words of joined experts:',why or 'EQUAL','| planted stride, address, word and swap seen' if seen else '| PLANTS NOT SEEN',flush=True)
print('PREFILL LISTS','DIFFER' if bad else 'EQUAL to the release engine'); sys.exit(bool(bad))
