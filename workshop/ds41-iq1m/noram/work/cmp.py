import re,sys,math,collections,glob
N=collections.defaultdict(dict); G=collections.defaultdict(dict); T=collections.defaultdict(list)
for f in sorted(glob.glob('cards/q-*.log')):
    for l in open(f,errors='replace'):
        if m:=re.match(r'MEASURED quality phase=(\w+)@(\S+) pos=(\d+) nll=(\S+) margin=(\S+)',l): N[m[1]][m[2],int(m[3])]=(float(m[4]),float(m[5]))
        elif m:=re.match(r'MEASURED T1 phase=(\w+)@(\S+) pos=(\d+) forward_us=(\S+) .*greedy=(\d+) requests=(\d+) bytes=(\d+) wait_ns=(\d+)',l):
            G[m[1]][m[2],int(m[3])]=int(m[5])
            if int(m[3])>=20: T[m[1],m[2]].append((float(m[4])/1e3,int(m[8])/1e6,int(m[7])/1e6))
half={'code','maths','prose','thinking','german','tool-calls'} # first 400 tokens were used to choose the experts
docs=sorted({k[0] for k in N['full']})
for a in ('k90','k83','giga'):
    al=[]
    for d in docs+['ALL held out']:
        K=[k for k in N['full'] if k in N[a] and (d[0]=='A' or k[0]==d) and not(k[0] in half and k[1]<400)]
        if not K: continue
        x=[N[a][k][0]-N['full'][k][0] for k in K]; n=len(x); mu=sum(x)/n; se=math.sqrt(sum((v-mu)**2 for v in x)/n/n)
        b=[sum(x[i:i+50])/len(x[i:i+50]) for i in range(0,n,50)]; bs=math.sqrt(sum((v-mu)**2 for v in b)/len(b)/max(1,len(b)-1))
        print(f'{a:5}{d:14} n={n:5} full {sum(N["full"][k][0] for k in K)/n:.4f} loss {mu:+.4f} +- {se:.4f} (blocks of 50: {bs:.4f}) same top token {100*sum(G["full"][k]==G[a][k] for k in K)/n:.1f}%')
med=lambda v:sorted(v)[len(v)//2]
for k,v in sorted(T.items(),key=lambda x:x[0][::-1]): print(k,'ms/token mean %.2f median %.2f | RAM wait %.3f ms | %.2f MB'%(sum(x[0] for x in v)/len(v),med([x[0] for x in v]),sum(x[1] for x in v)/len(v),sum(x[2] for x in v)/len(v)))
