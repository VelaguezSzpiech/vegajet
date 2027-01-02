"""Race check of the handover alone; without the wait of the new owners it must fail."""
import sys; sys.path.insert(0,'/srv/dev/projects/ds41-iq1m/gate')
from order_check import races
S=81936; pieces=[]; cur=[]
for l in open(sys.argv[1]):
    if l[0]=='#': pieces.append(cur); cur=[]
    else: cur.append(l.rstrip('\n').split('\t'))
n16=lambda x:x[5]!='-' and (lambda a:int(a[1],16)-int(a[0],16)==16)(x[5].split(',')[0].split(':')[1].split('-'))
at=[i for i,p in enumerate(pieces) if any(x[1]=='copy' and n16(x) for x in p) and all(x[1] in('copy','done','wait') for x in p)]
print('pieces of copies with a read back:',at); i=[k for k in at if len(pieces[k])<60][0] if at else sys.exit('FAIL none')
def text(ps,drop=False):
    have={v for p in ps for x in p for v in x[4].split(',')}; out=[]
    for k,p in enumerate(ps):
        for x in p:
            y=list(x); y[3]=','.join(v for v in x[3].split(',') if v in have and not(drop and k and v[0]=='h')) or '-'; out.append('\t'.join(y))
    return '\n'.join(out)+'\n'
g=races(text(pieces[i:i+2])); b=races(text(pieces[i:i+2],True)); print(len(pieces[i]),len(pieces[i+1]),'packets; as built:',g[:2] or 'clean','| without the wait:',len(b),b[:1]); print('PASS' if not g and b else 'FAIL')
for x in pieces[i][:9]: print('  ',*x[:1],x[1],x[2],x[5][:40],x[6][:40])
