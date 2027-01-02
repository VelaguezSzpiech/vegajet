import re,sys,math
def rd(f):
    n,g={},{}
    for l in open(f):
        if m:=re.match(r'MEASURED quality phase=(\S+) pos=(\d+) nll=([\d.eE+-]+) margin=([\d.eE+-]+)',l): n[m[1],int(m[2])]=(float(m[3]),float(m[4]))
        if m:=re.match(r'MEASURED T1 phase=(\S+) pos=(\d+) .*greedy=(\d+)',l): g[m[1],int(m[2])]=m[3]
    return n,g
R={f:rd(f+'.log') for f in sys.argv[1:]}
f0=sys.argv[1]
for k in ('fit-code','fit-prose','test-code','test-prose'):
    print(k,' '.join('%s %.4f'%(f,sum(v[0] for (n,p),v in R[f][0].items() if n==k)/max(1,sum(n==k for n,p in R[f][0]))) for f in R),'nats/token')
for f in sys.argv[2:]:
    a,b=R[f0],R[f]; K=[k for k in a[0] if k in b[0]]; d=[b[0][k][0]-a[0][k][0] for k in K]; mean=sum(d)/len(d); se=math.sqrt(sum((x-mean)**2 for x in d)/len(d)/len(d))
    flip=[a[0][k][1] for k in K if a[1][k]!=b[1][k]]
    print(f,'vs',f0,'loss diff %.5f +- %.5f'%(mean,se),'flips',len(flip),'of',len(K),'margin at flips max %.3f median %.3f'%(max(flip),sorted(flip)[len(flip)//2]) if flip else '')
