import sys,re,json
T={};names=[];cur=None
for l in open(sys.argv[1]):
    if l.startswith('run '): cur=l[4:].strip().strip('"'); names.append(cur)
    elif 'VJ_M5N_RESULT' in l:
        j=json.loads(l[l.index('{'):]); n=len(j['ids'])-1
        if n>8: print('%-24s %.3f ms %.1f tok/s ids %d'%(j['id'],j['decode_ms']/n,1e3*n/j['decode_ms'],sum((i+1)*x for i,x in enumerate(j['ids']))%99991))
    elif 'vj_m5n_engine:' in l: print(l.strip())
    else:
        m=re.match(r'path rank 1 (\S+)/(\d+)\s+(\d+) stages\s+(\S+) us\s+(\S+) us each',l)
        if m: T.setdefault(m[1],{}).setdefault(cur,[]).append(f'{float(m[4])/68:.0f}={int(m[3])//68}x{m[5]}({m[2]})')
        m=re.match(r'path rank 1: span (\S+) us',l)
        if m: T.setdefault(' span/token',{})[cur]=['%.0f'%(float(m[1])/66)]
print('us/token = stages x us (workgroups):',names)
for k in sorted(T): print(k.replace('vj_m5n_',''),'\n     '+'\n     '.join(' '.join(T[k].get(n,['-'])) for n in names))
