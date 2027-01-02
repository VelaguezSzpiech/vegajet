"""two launch lists: does every launch read each byte from the same earlier launch (same place in its output)? Addresses may differ, sizes and data flow may not."""
import sys
def load(f): return [(l.rstrip('\n').split('\t')+['','','','','','',''])[:max(7,l.count(chr(9))+1)] for l in open(f)]
def spans(c,i):
    if len(c)<=i or c[i] in('-',''): return []
    o=[]
    for x in c[i].split(','):
        k,r=x.split(':')[:2]; a,b=r.split('-'); o.append((k,int(a,16),int(b,16)))
    return o
def flow(L):
    mem={}; out=[]
    for n,c in enumerate(L):
        rd=[]
        for s,(k,a,b) in enumerate(spans(c,5)):
            for x,y,w,o in mem.get(k,[]):
                lo,hi=max(a,x),min(b,y)
                if lo<hi: rd.append((s,lo-a,hi-lo,w,o+lo-x))
        out.append(((c[0],c[1]),[b-a for _,a,b in spans(c,5)],[b-a for _,a,b in spans(c,6)],sorted(rd)))
        for s,(k,a,b) in enumerate(spans(c,6)):
            m=[]
            for x,y,w,o in mem.get(k,[]):
                if y<=a or x>=b: m.append((x,y,w,o)); continue
                if x<a: m.append((x,a,w,o))
                if y>b: m.append((b,y,w,o+b-x))
            m.append((a,b,(n,s),0)); mem[k]=m
    return out
def merge(r):   # join neighbouring pieces
    o=[]
    for s,a,l,w,p in r:
        if o and o[-1][0]==s and o[-1][3]==w and o[-1][1]+o[-1][2]==a and o[-1][4]+o[-1][2]==p: o[-1][2]+=l
        else: o.append([s,a,l,w,p])
    return o
A,B=(flow(load(f)) for f in sys.argv[1:3])
if '--swap' in sys.argv: B[len(B)//2][3].append((0,0,1,(0,0),0))
# Two differences with a known cause are allowed, each only in exactly this form, and counted:
#  slots:  the host's copy of the flag words is 12 bytes longer (44 to 56), flag slots 11 and 12 (switch flagbeside)
#  status: a hand-over reads the status words (4 of 512 bytes at row*20992+20480) as flow_begin_m6 left them; in the draft lane the scores of the
#          index scan had overwritten them (fixed by 1e99f23d, which is not in the draft lane)
def slots(x,y): return x[0]==('host','access') and x[1]==y[1] and x[3]==y[3] and len(x[2])==len(y[2]) and [(p,q) for p,q in zip(x[2],y[2]) if p!=q]==[(44,56)]
def status(x,y,A,B):
    a=[t for t in merge(x[3]) if t not in merge(y[3])]; b=[t for t in merge(y[3]) if t not in merge(x[3])]
    return x[0][1]=='gtt_pub_m6' and bool(b) and all((t[1]-20480)%20992==0 and t[2]==4 and B[t[3][0]][0][1]=='flow_begin_m6' for t in b) and all((t[1]-20480)%20992==0 and t[2]<=512 and A[t[3][0]][0][1].startswith('wave_score') for t in a)
name=size=fl=ns=nt=0; ex=[]
for i,(x,y) in enumerate(zip(A,B)):
    d=''
    if x[0]!=y[0]: name+=1; d='name'
    elif slots(x,y): ns+=1
    elif x[1:3]!=y[1:3]: size+=1; d='size'
    elif merge(x[3])!=merge(y[3]):
        if status(x,y,A,B): nt+=1
        else: fl+=1; d='flow'
    if d and len(ex)<2: ex.append((i,d,x[0],[t for t in merge(x[3]) if t not in merge(y[3])][:2],[t for t in merge(y[3]) if t not in merge(x[3])][:2]))
ok=len(A)==len(B)>0 and not name+size+fl
print('PASS' if ok else 'FAIL',f'data flow: {len(A)}/{len(B)} lines, not explained: name {name} size {size} flow {fl}; explained: slots {ns} status {nt}',ex or '')
