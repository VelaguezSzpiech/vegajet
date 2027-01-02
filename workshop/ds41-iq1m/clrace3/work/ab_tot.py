import re,sys,collections
T=collections.defaultdict(lambda:[0,0.,0,0]); E=collections.defaultdict(list)
for l in open(sys.argv[1],errors='replace'):
    m=re.search(r'MEASURED SPEC (\S+) (\S+) prompt=\d+ tokens=(\d+) steps=(\d+) raw=(\d+) .*?ms/token=([\d.]+)',l)
    if m: t=T[m[1]]; t[0]+=int(m[3]); t[1]+=int(m[3])*float(m[6]); t[2]+=int(m[4]); t[3]+=int(m[5])
    m=re.search(r'SPEC-EQUAL (\S+) (\S+) equal=(\S+) (\S+)',l)
    if m: E[m[1]].append(m[4]=='PASS')
for k,(n,ms,s,r) in T.items(): print('%-60s %d tokens %.1f tok/s, %.2f per step, %d raw of %d, text equal %s'%(k,n,1000*n/ms,n/s,r,s,'%d of %d'%(sum(E[k]),len(E[k])) if E[k] else '-'))
