import re,sys,collections
# instruction histogram of the hottest loop: from the longest backward branch target to the branch
cur=None;d={}
for l in open(sys.argv[1]):
    m=re.match(r'^([0-9a-f]+) <(.+)>:',l)
    if m: cur=m[2]; d[cur]=[]; continue
    m=re.match(r'^\s+([a-z]\w+)(.*?)//\s*([0-9A-F]+):',l)
    if cur and m: d[cur].append((int(m[3],16),m[1],m[2].strip()))
for k,v in d.items():
    if len(sys.argv)>2 and not re.search(sys.argv[2],k): continue
    best=None
    for a,i,o in v:
        if i.startswith('s_cbranch') or i=='s_branch':
            off=int(o.split()[0]); off-=65536*(off>32767); t=a+4+4*off
            if t<a and (best is None or best[1]-best[0]>a-t) and not any(t<=b<a and False for b,_,_ in v): 
                n=sum(1 for b,j,_ in v if t<=b<=a and re.match('v_(fmac|mac)',j))
                if n and (best is None or a-t<best[1]-best[0]): best=(t,a)
    c=collections.Counter(j for b,j,_ in v if best[0]<=b<=best[1]); f=c['v_fmac_f32_e32']+c['v_mac_f32_e32']+c['v_fma_f32']; va=sum(n for j,n in c.items() if j[:2]=='v_')
    print('%-32s loop valu %5d fmac %5d share %.3f'%(k,va,f,f/va)); 
    if len(sys.argv)>2: print('   ',dict(c.most_common(30)))
