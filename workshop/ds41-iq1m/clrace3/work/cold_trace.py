import collections,sys
T=sys.argv[1]
P=collections.defaultdict(lambda:collections.defaultdict(list));M=collections.defaultdict(list);C=collections.defaultdict(dict)
for l in open(T):
    f=l.rstrip().split('\t'); s=int(f[1])
    if f[0]=='M': M[s].append((int(f[4]),f[3]))
    elif f[0]=='C': C[s][int(f[2])]=tuple(map(int,f[3:7]))
    elif f[4]!='BARRIER': P[s][int(f[2])].append((int(f[10]),int(f[11]),f[4].replace('vj_ds41_iq1m_','').replace('@vram','')))
def cv(s,r,g): a=C[s][r]; return a[1]+(g-a[0])*(a[3]-a[1])/(a[2]-a[0])
