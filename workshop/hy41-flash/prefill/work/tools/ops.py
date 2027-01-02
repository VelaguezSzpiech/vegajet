import re,sys,collections
# per kernel: instruction classes inside the largest loop body, and FMA share
cur=None;d={}
for l in open(sys.argv[1]):
    m=re.match(r'^[0-9a-f]+ <(.+)>:',l)
    if m: cur=m[1]; d[cur]=[]; continue
    m=re.match(r'^\s+([a-z]\w+)',l)
    if cur and m: d[cur].append(m[1])
for k,v in d.items():
    c=collections.Counter(v); f=sum(n for i,n in c.items() if re.match(r'v_(fmac|mac|fma|mad)_f32',i)); va=sum(n for i,n in c.items() if i.startswith('v_'))
    print('%-34s valu %5d fmac %5d share %.3f smem %4d vmem %3d lds %3d waits %3d bytes~'%(k,va,f,f/max(va,1),sum(n for i,n in c.items() if i.startswith('s_load')),sum(n for i,n in c.items() if re.match('flat|global|buffer',i)),sum(n for i,n in c.items() if i.startswith('ds_')),c['s_waitcnt']), dict((i,n) for i,n in c.most_common(12) if len(sys.argv)>2))
