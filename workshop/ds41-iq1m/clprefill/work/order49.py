"""Splits the dumps where all queues are empty, checks every piece for races, keeps pieces of every shape in order49/order.tsv."""
import sys
sys.path.insert(0,'/srv/dev/projects/ds41-iq1m/gate')
from order_check import races
keep=[];shapes=set();bad=0
for name in("second","all","chains","ced8","ced9","dot","dotchains","dothalf","ceddot","owndot","own","cedown","hand","cedhand"):
    segs=[];cur=[]
    for l in open(f'order49/p1200-{name}.tsv'):
        if l[0]=='#':
            if cur: segs.append(cur)
            cur=[]
        else: cur.append(l)
    if cur: segs.append(cur)
    # a piece must show two queues: join neighbours until it does
    pieces=[];acc=[]
    for s in segs:
        acc+=s
        if any(l[0]=='s' for l in s): pieces.append(acc);acc=[]
    n=0
    for i,p in enumerate(pieces):
        r=races(''.join(p)); n+=len(p)
        # signals of the host set in an earlier piece: everything before is done, so the wait is dropped
        if r and any('which nobody sets' in x for x in r):
            have={x for l in p for x in l.split('\t')[4].split(',')}
            q=[]
            for l in p:
                c=l.split('\t');c[3]=','.join(x for x in c[3].split(',') if x in have) or '-';q.append('\t'.join(c))
            p=q;r=races(''.join(p))
        if r: bad+=1;print(name,'piece',i,*r[:6],sep='\n   ')
        k=tuple((l.split('\t')[0],l.split('\t')[1]) for l in p)
        if name!='all' and len(keep)<12 and k not in shapes and not r: shapes.add(k);keep.append(p)
    print(name,len(pieces),'pieces',n,'packets, left over',len(acc))
# all queues are empty between two pieces: a wait for a left-out piece becomes a wait for the last host packet before it
out=[];have=set();last='-'
for p in keep:
    mine={x for l in p for x in l.split('\t')[4].split(',')};first=last
    for l in p:
        c=l.split('\t');c[3]=','.join(sorted({x if x in mine else first for x in c[3].split(',') if x!='-'}|({first} if c[3]=='-' else set()))) or '-'
        if c[3].startswith('-,'): c[3]=c[3][2:]
        out.append('\t'.join(c))
        if c[0]=='host': last=c[4]
open('order49/order.tsv','w').write(''.join(out))
r=races(open('order49/order.tsv').read());print('order.tsv',sum(map(len,keep)),'packets',r[:3] or 'PASS')
sys.exit(bool(bad or r))
