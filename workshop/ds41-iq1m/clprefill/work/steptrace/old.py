"""old.py TRACE [CARD US] : (CARD US: clock of that card shifted, must be refused) the reader on a real older trace (whole passes of the target, no draft); S lines are made up from its own marks. Shows that kernels, clocks and marks of the real program are understood."""
import sys,collections; sys.path.insert(0,__file__.rsplit('/',1)[0]); import read,csv
L=[l.rstrip('\n').split('\t') for l in open(sys.argv[1])]; ex={int(r['layer']):r for r in csv.DictReader(open(read.EX))}; by=collections.defaultdict(list)
n=0
for a in L:
    if a[0]=='M' and a[3]=='begin': n+=1
    a[1]=str(n); by[a[1]].append(a)
O=collections.defaultdict(list)
for i,A in by.items():
    M=[(a[3],int(a[4])) for a in A if a[0]=='M']; b=next(t for n,t in M if n=='begin'); e=next(t for n,t in M if n=='end'); m=int(next(a[2] for a in A if a[0]=='M'))
    if len(sys.argv)>3: A=[[*a[:4],str(int(a[4])+int(sys.argv[3])*1000),a[5],str(int(a[6])+int(sys.argv[3])*1000)] if a[0]=='C' and a[2]==sys.argv[2] else a for a in A]
    A=[a for a in A if a[0]!='M']+[['M',i,str(m),n,str(t)] for n,t in [('begin',b),('verify',b+1)]+[x for x in M if x[0] not in('begin','end')]+[('verify over',e-1),('end',e)]]
    S=read.load(['\t'.join(a) for a in A]+[f'S\t{i}\tx\t1\t{m}\t1\t0\t{(e-b)/1e3}\t0\t0\t0\t0\t0\t{b}\t{e}'],read.fields())[0]; O[m].append(read.step(S[int(i)],ex,None))
for m,X in sorted(O.items()):
    print(m,'rows',len(X),'steps, mean ms',round(sum(x['wall'] for x in X)/len(X)/1e3,2)); 
    for b in sorted({b for x in X for b in x['T']},key=lambda b:-sum(x['G'][b] for x in X)): print(f"   {b:30s} {sum(x['T'][b] for x in X)/len(X)/1e3:7.2f} {sum(x['G'][b] for x in X)/len(X)/1e3:8.2f}")
R=[x['room'] for X in O.values() for x in X]; print('clock error not seen, us:',*(f'card {r} {-min(x[r][0] for x in R)/1e3-2:.0f} to +{min(x[r][1] for x in R)/1e3+2:.0f}' for r in(0,1,2)))
