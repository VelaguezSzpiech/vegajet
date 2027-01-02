# lines_once.py   sums of simcount's LINES: one launch / approved four, per layer and direction; exit 1 above 1.05 or if a file is missing or not clean
import re,sys,glob
O=sys.argv[1] if len(sys.argv)>1 else '/srv/dev-bulk/builds/hy41/decode3/once/lines_'; bad=0
for l in '20:0u 20:0d 3:0u 3:0d 10:0u 10:0d 17:0u 17:0d 30:0u 30:0d'.split():
    p=O+l.replace(':','_')+'.log'
    try: t=open(p).read()
    except OSError: print('missing',l); bad=1; continue
    K={}
    for m in re.finditer(r'^LINES (\S+) (\d+) (\d+) (\d+) (\S+)$',t,re.M): K[m[1]]=(int(m[3]),int(m[4]))
    new=[v for k,v in K.items() if k.endswith(('_one','_once'))]; old=[v for k,v in K.items() if re.search(r'_v[79]_t[8421]$',k)]
    if len(new)!=1 or len(old)!=4 or not re.search('^rc=0$',t,re.M) or 'FAILED' in t: print('not clean',l,len(new),len(old)); bad=1; continue
    a=[new[0][i]/sum(o[i] for o in old) for i in (0,1)]; ok=max(a)<=1.05; bad|=not ok
    print('%-6s %-32s lines into level 1 x%.3f, from card memory x%.3f  %s'%(l,[k for k in K if k.endswith(('_one','_once'))][0],*a,'ok' if ok else 'ABOVE 1.05'))
print('LINES PASS' if not bad else 'LINES FAIL'); sys.exit(bad)
