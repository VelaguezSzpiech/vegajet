# fit2.py   card fit of lane pq2 (LEARNED.tsv rows2, 44 cases, 10 % mean error) on the arms of the probe: arithmetic + 1 us per MB of weights + 10 us per MB of partial sums + 3.9 us per piece joined. Local sums: no partials, no join.
M=dict(qa=(1024,3072),gate=(5632,3072),kv=(576,3072),out=(3072,5632),rd=(1536,3072),sg=(512,3072),su=(512,3072),sd=(3072,512),rt=(512,3072))
def one(m,ch,N=128,lds=False):
    r,c=M[m]; G=N//32; K=-(-c//ch); st=c*4 if m=='rt' else c*17/16; return r*c*N/(3840*1725), r*st*G/1e6, 0 if lds else r*N*K*4/1e6*10, 0 if lds else K*3.9
def launch(ms,**k): p=[one(m,ch,**k) for m,ch in ms]; return sum(x[0]+x[1]+x[2] for x in p)+max(x[3] for x in p)
A={'out old 512':[[('out',512)]],'out new 512':[[('out',512)]],'shared_down old/new 128':[[('sd',128)]],'attention old':[[('qa',512),('gate',512)],[('kv',128)]],'attention new 256/256/128':[[('qa',256),('gate',256),('kv',128)]],'attention new 512/512/256':[[('qa',512),('gate',512),('kv',256)]],
 'experts side old':[[('rt',128)],[('rd',512),('sg',512),('su',512)]],'experts side new 256/128':[[('rd',256),('sg',256),('su',256),('rt',128)]],'experts side new 512/256':[[('rd',512),('sg',512),('su',512),('rt',256)]]}
for k,v in A.items(): print(f'{k:28} {sum(launch(l) for l in v):6.0f}')
for k,v in {'out':[('out',512)],'attention':[('qa',256),('gate',256),('kv',256)],'experts side':[('rd',256),('sg',256),('su',256),('rt',256)],'router':[('rt',256)],'kv_a':[('kv',256)]}.items(): print(f'{k+" local sums":28} {launch(v,lds=True):6.0f}')
for m in ('rt','kv'):
    for K in (2,6,12,24): print(f'{m} {K:2} pieces old and new    {launch([(m,3072//K)]):6.0f}')
