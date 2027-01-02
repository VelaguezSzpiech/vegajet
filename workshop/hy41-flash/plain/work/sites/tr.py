import collections,sys,statistics as S
T='/srv/dev-bulk/builds/hy41/decode3/engine_trace1/dump-trace64a/trace.txt'
L=collections.defaultdict(list)
for l in open(T):
    if l[0]=='L': q=l.rstrip('\n').split(' ',8); L[int(q[1]),int(q[2])].append((int(q[3]),int(q[4]),int(q[5]),int(q[6])/25,int(q[7])/25,*q[8].split('|',1)))
D=collections.defaultdict(list); G=collections.defaultdict(list)
for k,v in L.items():
    for i,x in enumerate(v):
        d=x[4]-x[3]; D[x[5],x[6]].append(d)
        if i: G[(v[i-1][5],x[5])].append(x[3]-v[i-1][4])
nb=len(L)
print('passes x cards',nb)
for k,d in sorted(D.items(),key=lambda z:-sum(z[1])):
    if 'site' in k[0] or 'relay' in k[0] or 'ex_' in k[0] or 'gate' in k[1] and 'attn' in k[1]: print(f'{k[0]:34}{k[1]:16} n/batch {len(d)/nb:5.1f} median {S.median(d):6.2f} min {min(d):6.2f} p90 {sorted(d)[int(.9*len(d))]:6.2f} us a token {sum(d)/nb/64:6.2f}')
print('gaps between end and next start:')
for k,d in G.items():
    if 'site' in k[0] or 'site' in k[1]: print(f'{k[0]:34}>{k[1]:30} n {len(d)/nb:4.1f} median {S.median(d):6.2f} sum us a token {sum(d)/nb/64:.2f}')
short=[(S.median(d),k,len(d)/nb) for k,d in D.items()]; print('shortest launches:',sorted(short)[:9])
