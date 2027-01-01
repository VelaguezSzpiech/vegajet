"""verdict.py LOG RC RAS_SAME   keep rule of 64 rows: at least 60 us a token less on the cards in both directions, bits equal, status 0, RAS unchanged."""
import re,sys
t=open(sys.argv[1]).read(); s={}
for w,k,d,v in re.findall(r'^PASS SPEED (whole|relay) round (\d+) (forwards|backwards) batch=64 tokens=768: cards ([\d.]+) us/tok',t,re.M): s.setdefault((d,w),{})[int(k)]=float(v)
bad=[]; d0={}
for d,ks in (('forwards',{0,2}),('backwards',{1,3})):
    a,b=s.get((d,'whole'),{}),s.get((d,'relay'),{})
    if set(a)!=ks or set(b)!=ks: bad.append(f'{d}: passes missing, whole {sorted(a)} relay {sorted(b)}'); continue
    g=[a[k]-b[k] for k in sorted(ks)]; d0[d]=sum(g)/2; print(f'{d}: whole {sorted(a.values())} relay {sorted(b.values())} us a token on the cards, less {g[0]:.1f} and {g[1]:.1f}, mean {d0[d]:.1f}')
    if d0[d]<60: bad.append(f'{d}: {d0[d]:.1f} is under 60')
L=re.findall(r'^ARM relay round \d: last logits (.*)$',t,re.M); C=re.findall(r'^ARM relay caches of 768 positions, 42 layers, three cards.*: (.*)$',t,re.M)
if len(L)!=4 or any(not x.startswith('equal bit by bit') for x in L): bad.append(f'last logits: {L}')
if C!=['equal bit by bit']: bad.append(f'cache rows: {C}')
if 'all logits are zero' in t: bad.append('logits are zero')
st=re.findall(r'status=(\d+)',t)
if not st or set(st)!={'0'}: bad.append(f'status {sorted(set(st))}')
if sys.argv[2]!='0': bad.append('rc='+sys.argv[2])
if sys.argv[3]!='1': bad.append('RAS counters changed')
for b in bad: print('OUT:',b)
print('VERDICT','OUT' if bad else 'KEEP'); sys.exit(bool(bad))
