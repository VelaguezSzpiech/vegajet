# mix.py ISA TL GROUP: instruction mix, waits over 0.2 us, phases of one wave
import re,sys
from collections import Counter,defaultdict
txt={}
for l in open(sys.argv[1]):
    m=re.match(r'\s+(\S.*?)\s*// ([0-9A-F]+):',l)
    if m: txt[int(m[2],16)]=re.sub(' +',' ',m[1])
rows=[l.split() for l in open(sys.argv[2])]; lo=min(int(r[1],16) for r in rows); base=0 if lo in txt else lo-min(txt)
v=[(txt.get(int(r[1],16)-base,'?'),int(r[2])/1725,int(r[3])/1725) for r in rows if r[0]==sys.argv[3]]
n=Counter(re.sub(r'_(e32|e64|sdwa|dpp)$','',t.split()[0]) for t,_,_ in v); dur=defaultdict(float)
for i,(t,s,e) in enumerate(v): dur[t.split()[0].split('_')[0]+('_wait' if 's_waitcnt' in t else '')]+= (v[i+1][1] if i+1<len(v) else e)-s
print('group',sys.argv[3],len(v),'instructions',n.most_common(26)); print('  us by kind',{k:round(x,2) for k,x in sorted(dur.items(),key=lambda z:-z[1])[:8]})
print('  long',[(t[:34],round(s,2),round(e,2)) for t,s,e in v if e-s>.2][:24])
