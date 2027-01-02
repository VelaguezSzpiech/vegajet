import re,sys
R=[l.split()[:4] for l in open('tl.txt.60') if l[:2]=='0 ']
R=[(int(b,16),float(c),float(d)) for a,b,c,d in R]
ins={};on=0
for l in open('o2/tab.dis'):
    m=re.match(r'^[0-9a-f]+ <(\S+)>:',l)
    if m: on=m[1]=='tab_gu_iq1s_k16'
    m=re.search(r'^\s+(\S.*?)\s+// ([0-9A-F]+):',l)
    if on and m: ins[int(m[2],16)]=m[1]
# find slow segment
idx=[i for i,(a,s,e) in enumerate(R) if 's_barrier' in ins.get(a-4,'')]
n=0
for a,b in zip(idx[200:],idx[201:]):
    if R[b-1][2]-R[a][1]>2400:
        seg=R[a:b]; 
        big=sorted(((seg[k+1][1]-seg[k][1],seg[k][0]) for k in range(len(seg)-1)),reverse=True)[:14]
        for d,p in big: print(round(d),hex(p),ins.get(p))
        n+=1; print('--')
        if n==2: break
