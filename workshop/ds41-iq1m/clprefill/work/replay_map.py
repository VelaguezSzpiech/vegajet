"""Real addresses of one prompt (joint23.tsv, three cards): the address words of every launch by the table, grouped into buffers.
A word whose buffer is used by several cards must be a mailbox or the host stage; numbers that look like addresses are listed."""
import re,collections,struct
T={m[1]:(int(m[2]),int(m[3],16)) for m in re.finditer(r'\{"(\w+)", (\d+)u, (0x\w+)ull\}',open('../src/core/kernarg_pointers.inc').read())}
W=[];num=collections.Counter();miss=set();n=0
for l in open('joint23.tsv'):
    x=l.rstrip('\n').split('\t')
    if x[0]!='P' or x[4]=='BARRIER': continue
    k=x[4].split('@')[0];c=int(x[2]);b=bytes.fromhex(x[17]);n+=1
    if k not in T: miss.add(k);continue
    size,wide=T[k]
    for i in range(min(size,len(b))//8):
        v=struct.unpack_from('<Q',b,8*i)[0]
        if wide>>i&1:
            if v: W.append((v,c,k,i))
        elif 1<<36<=v<1<<47: num[k,8*i,hex(v)]+=1
W.sort();G=[]
for w in W:
    if not G or w[0]-G[-1][-1][0]>(64<<20): G.append([])
    G[-1].append(w)
print(n,'launches',len(W),'address words, kernels without a row:',sorted(miss) or 'none')
low=[w for w in W if w[0]<1<<36];print('address words below the start address:',len(low))
for g in G:
    if (1<<31)<0: pass
    print('0x%x - 0x%x cards %s words %d kernels %s'%(g[0][0],g[-1][0],sorted({w[1] for w in g}),len(g),','.join(sorted({w[2].replace('vj_ds41_','') for w in g}))[:90]))
print('pairs of numbers that look like addresses (no longer checked):',sum(num.values()));print(*[f'  {a} {b} {d} x{q}' for (a,b,d),q in num.most_common(8)],sep='\n')
for r,g in enumerate([g for g in G if len({w[1] for w in g})>1][2:]):
    own=[w[0] for w in g if w[1]==r];far=[w for w in g if w[1]!=r]
    print('card %d: own words 0x%x..0x%x; other cards use 0x%x..0x%x (%.1f MB above the start) with %s'%(r,min(own),max(own),min(w[0] for w in far),max(w[0] for w in far),(min(w[0] for w in far)-g[0][0])/2**20,sorted({w[2][13:] for w in far})))
