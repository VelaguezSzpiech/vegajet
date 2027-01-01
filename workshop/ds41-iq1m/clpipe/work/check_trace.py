"""check_trace.py FILE [second]: do the parts of a prompt trace add up? Per layer and card: only main queue + both + only second queue + idle = window;
launches of one queue never overlap; all lie inside the window; with 'second' each full layer has launches of the second queue. Exit 1 = bad.
check_trace.py test: known good input, and known bad ones that must be refused."""
import sys
from collections import defaultdict
def read(lines):
    M=defaultdict(list);C={};Q=defaultdict(list)
    for l in lines:
        a=l.rstrip('\n').split('\t')
        if a[0]=='M':M[int(a[1])].append((a[3],int(a[4])))
        elif a[0]=='C':C[int(a[1]),int(a[2])]=tuple(map(int,a[3:7]))
        elif a[0] in 'PA' and a[4]!='BARRIER':Q[int(a[1]),int(a[2]),a[0]].append((a[4].split('tile_')[-1],int(a[10]),int(a[11])))
    L={}
    for s,m in sorted(M.items()):
        z=m[0][1];q={'m':[(n,(t-z)/1e3) for n,t in m]}
        for r in range(3):
            if (s,r) not in C:continue
            g0,h0,g1,h1=C[s,r];k=(h1-h0)/(g1-g0)
            for t in 'PA':q[t,r]=[(n,(h0+(a-g0)*k-z)/1e3,(h0+(b-g0)*k-z)/1e3) for n,a,b in Q[s,r,t]]
        L[s]=q
    return L
def split(q,r,lo,hi):
    """(only main, both, only second, idle) between lo and hi, us"""
    e=[]
    for i,t in enumerate('PA'):
        for n,a,b in q[t,r]:
            a,b=max(a,lo),min(b,hi)
            if b>a:e+=[(a,i,1),(b,i,-1)]
    e.sort();on=[0,0];o=[0.]*4;at=lo
    for t,i,d in e+[(hi,0,0)]:
        o[1 if on[0] and on[1] else 0 if on[0] else 2 if on[1] else 3]+=t-at;at=t;on[i]+=d
    return o
def check(lines,second):
    L=read(lines);bad=[];tot=[[0.]*4 for _ in range(3)];W=0.
    if not L:return ['empty'],tot,W
    for s,q in L.items():
        w=q['m'][-1][1];W+=w
        for r in range(3):
            if ('P',r) not in q:
                if r==0:bad.append(f'layer {s}: no clock of card 0')
                continue
            for t in 'PA':
                v=sorted(q[t,r],key=lambda x:x[1])
                for x in v:
                    if x[2]<=x[1]:bad.append(f'layer {s} card {r} {t} {x[0]}: no time stamps')
                    if x[1]<-20 or x[2]>w+20:bad.append(f'layer {s} card {r} {t} {x[0]} outside the window: {x[1]:.0f}..{x[2]:.0f} of {w:.0f}')
                for x,y in zip(v,v[1:]):
                    if y[1]<x[2]-.5:bad.append(f'layer {s} card {r} {t}: {x[0]} and {y[0]} overlap in one queue')
            o=split(q,r,0,w)
            if abs(sum(o)-w)>.5:bad.append(f'layer {s} card {r}: parts {sum(o):.1f} us, window {w:.1f}')
            for i in range(4):tot[r][i]+=o[i]
            if second and q['P',r] and not q['A',r]:bad.append(f'layer {s} card {r}: no launch of the second queue')
    return bad,tot,W
if __name__=='__main__':
    if sys.argv[1]=='test':
        g=list(open('side/tl.tsv'));ok=True
        def t(name,l,want):
            global ok
            b,_,_=check(l,True);good=bool(b)==want;ok&=good;print('PASS' if good else 'WRONG',name,'->',b[:1] or 'accepted')
        t('good input (simulated card, both queues)',g,False)
        t('bad: lines A left out',[l for l in g if l[0]!='A'],True)
        i=[k for k,l in enumerate(g) if l[0]=='A' and 'copy_few' in l][0];c=g[i].split('\t');h=g[:]
        c[10]='0';c[11]='0';h[i]='\t'.join(c);t('bad: launch without time stamps',h,True)
        h=g+[g[i]];t('bad: two launches at once in one queue',h,True)
        c=g[i].split('\t');c[11]=str(int(c[11])+10**6);h=g[:];h[i]='\t'.join(c);t('bad: launch longer than the window',h,True)
        sys.exit(not ok)
    b,t,w=check(open(sys.argv[1]),len(sys.argv)>2)
    print('window %.1f ms; per card: only main / both / only second / idle'%(w/1e3))
    for r in range(3):print(' card %d '%r,*('%7.1f'%(x/1e3) for x in t[r]),' sum %.1f'%(sum(t[r])/1e3))
    print('\n'.join(b[:10]) or 'PASS parts add up');sys.exit(bool(b))
