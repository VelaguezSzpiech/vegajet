import re,sys
bad=n=0; last=[]
for l in open(sys.argv[1]):
    p=l.split('//')[0].strip()
    if not re.match(r'[a-z]+_',p): last=[]; continue
    op=p.split()[0]; v=[int(x) for x in re.findall(r'\bv(\d+)',p)]
    if 'dpp' in op: n+=1; bad+=any(v[1] in w for w in last[-2:])
    last.append({v[0]} if op.startswith('v_') and v and not op.startswith(('v_cmp','v_readfirst')) else set())
    if op=='s_nop': last+=[set()]*int(p.split()[1],0)
print('dpp',n,'too close',bad)
