import re,sys
sys.argv,a=['q','x'],sys.argv[1:]
def rd(f):
    n,g={},{}
    for l in open(f):
        if m:=re.match(r'MEASURED quality phase=(\S+) pos=(\d+) nll=([\d.eE+-]+) margin=([\d.eE+-]+)',l): n[m[1],int(m[2])]=(float(m[3]),float(m[4]))
        if m:=re.match(r'MEASURED T1 phase=(\S+) pos=(\d+) .*greedy=(\d+)',l): g[m[1],int(m[2])]=m[3]
    return n,g
for x,y in zip(a[::2],a[1::2]):
    (na,ga),(nb,gb)=rd(x),rd(y); K=[k for k in na if k in nb]
    if not K: print(x,y,'no common tokens'); continue
    d=sorted(abs(nb[k][0]-na[k][0]) for k in K); f=sorted((na[k][1],k) for k in K if ga.get(k)!=gb.get(k)); q=lambda p:d[min(len(d)-1,int(p*len(d)))]
    print(x,'->',y,len(K),'tokens | |dloss| p50 %.4f p90 %.4f p99 %.4f max %.3f | flips %d margins top %s | flips/1000 %.1f'%(q(.5),q(.9),q(.99),d[-1],len(f),[round(m,2) for m,_ in f[-5:]],1e3*len(f)/len(K)))
