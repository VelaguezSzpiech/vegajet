import collections,struct
M=collections.defaultdict(list);C={};P=collections.defaultdict(list)
for q in open('/srv/dev/projects/ds41-iq1m/clpipe/work/fa24.tsv'):
    v=q.rstrip('\n').split('\t')
    if v[0]=='M': M[int(v[1])].append((v[3],int(v[4])))
    elif v[0]=='C': C[int(v[1]),int(v[2])]=tuple(map(int,v[3:7]))
    elif v[0]=='P' and v[4]!='BARRIER' and int(v[1]) in (1,14): P[int(v[1]),int(v[2])].append(v)
own={} # own mailbox / private address: y of launches of the card that writes locally is the one below the others' range
for l in (1,14):
  m=M[l]; lo=m[0][1]; hi=m[1][1]
  for r in range(3):
    g0,h0,g1,h1=C[l,r]; f=lambda g:(h0+(int(g)-g0)*(h1-h0)/(g1-g0)-lo)/1e6
    S=collections.defaultdict(lambda:[0,0.,0]); busy=0;prev=0;gap=0;end=0
    for v in sorted(P[l,r],key=lambda v:int(v[10])):
        x,y=f(v[10]),f(v[11])
        if v[4]=='vj_ds41_tile_q5k_2048':
            yy=struct.unpack('<Q',bytes.fromhex(v[17])[16:24])[0]; s=S[yy>>30]; rows=int(v[6])*16; s[0]+=rows; s[1]+=y-x; s[2]+=1; end=y
    ev=[(f(v[10]),f(v[11])) for v in sorted(P[l,r],key=lambda v:int(v[10])) if f(v[11])<=end+.02]
    for x,y in ev: gap+=max(0,x-prev); prev=max(prev,y)
    print('layer',l,'card',r,'phase %.1f end of products %.1f idle before it %.1f'%((hi-lo)/1e6,end,gap),{hex(k):'%d rows %.1f ms %.2f T/s'%(a,b,a*25600*2048/b/1e9) for k,(a,b,c) in S.items()})
