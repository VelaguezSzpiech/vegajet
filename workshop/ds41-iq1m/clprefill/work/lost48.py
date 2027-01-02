"""clctx's lost_check on the handover at layer 20: python3 lost48.py DUMP. The dumps hold no accesses of the host, so the mailboxes are named as shared memory by
one reading packet of the host in front. Twice in a row must be clean; twice without the reader in between must be found."""
import sys; sys.path.insert(0,'/srv/dev/projects/ds41-iq1m/clctx/work/tile/tests')
from lost_check import lost
S=81936; pieces=[]; cur=[]
for l in open(sys.argv[1]):
    if l[0]=='#': pieces.append(cur); cur=[]
    else: cur.append(l.rstrip('\n').split('\t'))
def sp(s): return [] if s=='-' else [tuple(int(v,16) for v in x.split(':')[1].split('-')) for x in s.split(',')]
def is_write(p):
    k=[x for x in p if x[1]=='copy' or x[1]=='tile_copy']; o=[x for x in p if x not in k and x[1] not in('done','wait')]
    big=[x for x in k if (lambda r:r and (r[0][1]-r[0][0])%S==0)(sp(x[5]))]; small=[x for x in k if (lambda r:r and r[0][1]-r[0][0]==16)(sp(x[5]))]
    return not o and big and small and len(big)+len(small)==len(k)
at=[i for i,p in enumerate(pieces) if is_write(p)]; assert len(at)==1,('handover pieces',at)
w,r=pieces[at[0]],pieces[at[0]+1]; mb=sorted({v>>20 for x in w if x[1] not in('done','wait') for a,b in sp(x[6]) if b-a>16 for v in range(a,b,1<<20)}|{(b-1)>>20 for x in w for a,b in sp(x[6]) if b-a>16})
head=['host\ttouch\t1\t-\t-\t'+','.join(f'm:{p<<20:x}-{(p<<20)+4:x}' for p in mb)+'\t-']
def text(seq):
    out=list(head)
    for n,p in enumerate(seq):
        for x in p: # signals of every repetition get their own names
            y=list(x); y[3]=','.join(f'{v}r{n}' for v in x[3].split(',')) if x[3]!='-' else '-'; y[4]=f'{x[4]}r{n}' if x[4]!='-' else '-'; out.append('\t'.join(y))
    return '\n'.join(out)
print('packets',len(w),len(r),'mailbox MB pages',len(mb)); good=lost(text([w,r,w,r])); bad=lost(text([w,w,r]))
print('clean twice:',good if good is None else len(good),'| without the reader:',bad if bad is None else len(bad)); ok=good==[] and bool(bad); print('PASS' if ok else 'FAIL'); sys.exit(not ok)
