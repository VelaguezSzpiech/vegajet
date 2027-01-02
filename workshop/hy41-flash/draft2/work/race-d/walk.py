"""walk.py ISA TL GROUP [MIN]   where wave 0 of one group spends its time: stretches of code between barriers, and single instructions over MIN us"""
import re,sys
t={}
for l in open(sys.argv[1]):
    m=re.match(r'\s+(\S.*?)\s*// ([0-9A-F]+):',l)
    if m: t[int(m[2],16)]=m[1]
rows=[(int(a[1],16),int(a[2])/1725,int(a[3])/1725) for a in map(str.split,open(sys.argv[2])) if a[0]==sys.argv[3]]; mn=float(sys.argv[4]) if len(sys.argv)>4 else .25
off=rows[0][0]-min(t); beg=rows[0][1]; n=0; assert all(r[0]-off in t for r in rows[:50])
for ad,s,e in rows:
    i=t.get(ad-off,'?'); n+=1
    if i.startswith('s_barrier') or i.startswith('s_endpgm'): print(f'  {beg:6.2f} -> {s:6.2f} code {n} instr; barrier until {e:.2f}'); beg=e; n=0
    elif e-s>mn: print(f'      {s:6.2f} +{e-s:.2f} {hex(ad-off)} {i[:70]}')
