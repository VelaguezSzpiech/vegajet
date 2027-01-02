import re,sys,collections,statistics as st
T=collections.defaultdict(lambda:collections.defaultdict(list))
for f in sys.argv[1:]:
    for l in open(f,errors='replace'):
        m=re.match(r'MRI layer=(\S+) part=(\S+) card=(\d) us=([\d.]+) launches=(\d+) rows=(\d) entry=(\d+)(?: case=(\S+))?',l)
        if m: T[f.split('/')[-1]+' k'+m[6]+' e'+m[7]+' '+str(m[8])][m[2]].append((int(m[3]),float(m[4])/int(m[5]),int(m[5])))
for k,v in T.items():
    print(k); 
    for p,x in sorted(v.items(),key=lambda q:-sum(a[1] for a in q[1])): print('   %-18s n %4d  med %6.2f min %6.2f  cards %s launches %s'%(p,len(x),st.median(a[1] for a in x),min(a[1] for a in x),[round(st.median([a[1] for a in x if a[0]==c] or [0]),1) for c in range(3)],x[0][2]))
