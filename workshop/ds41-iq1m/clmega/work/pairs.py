# pairs.py LOG: paired median differences between all arms (us, 95 % bootstrap range of the median), whole run and both halves
import re,sys,random,statistics as st
A={}
for l in open(sys.argv[1],errors='replace'):
    m=re.match(r'RAW ARM m=(\d+) pos=(\d+) arm=(\d+) opt=(\S+)((?: [\d.]+)+)',l)
    if m: A.setdefault((int(m[1]),int(m[2])),{})[int(m[3])]=(m[4],[float(x) for x in m[5].split()])
random.seed(1)
def boot(d):
    b=sorted(st.median(random.choices(d,k=len(d))) for _ in range(4000)); return f'{1000*st.median(d):+6.0f} [{1000*b[100]:+.0f}, {1000*b[3899]:+.0f}]'
for k,v in A.items():
    print('m,pos',k)
    for a,(o,x) in sorted(v.items()): print('  arm',a,o,'n',len(x),f'median {st.median(x):.3f} ms = {1000/st.median(x):.1f} steps/s')
    for i in sorted(v):
        for j in sorted(v):
            if i<j:
                d=[q-p for p,q in zip(v[i][1],v[j][1])]; h=len(d)//2
                print(f'  arm {j} - arm {i}: {boot(d)} us   halves {1000*st.median(d[:h]):+.0f} / {1000*st.median(d[h:]):+.0f}, faster in {sum(z<0 for z in d)} of {len(d)}')
