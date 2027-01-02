import re,sys,collections
# basic blocks with instruction classes; back edges mark loops
for f in sys.argv[1:]:
    L=[l.rstrip() for l in open(f+'.s')]; bb=[];cur=None
    for l in L:
        m=re.match(r'^(?:[0-9a-f]+ )?<(.+)>:',l.strip())
        if m: cur=[m[1],collections.Counter(),[]]; bb.append(cur); continue
        s=l.strip().split('//')[0].split()
        if not s or cur is None or not re.match(r'^[vsdbgtf][a-z_0-9]+$',s[0]): continue
        o=s[0]
        k='waitcnt' if o=='s_waitcnt' else 'nop' if o=='s_nop' else 'barrier' if o=='s_barrier' else 'valu' if o[0]=='v' else 'lds' if o.startswith('ds_') else 'smem' if re.match('s_(load|buffer|scalar)',o) else 'vmem' if re.match('buffer|global|tbuffer|flat',o) else 'salu'
        cur[1][k]+=1; cur[1]['ALL']+=1
        if 'branch' in o: cur[2].append(' '.join(s))
    print('==',f)
    names=[b[0] for b in bb]
    for i,b in enumerate(bb):
        if b[1]['ALL']<4: continue
        back=[x for x in b[2] if any(n in x and names.index(n)<=i for n in names if re.search(re.escape(n)+r'(\b|$)',x))]
        print(b[0][:40],dict(b[1]),'LOOP '+back[0] if back else '')
