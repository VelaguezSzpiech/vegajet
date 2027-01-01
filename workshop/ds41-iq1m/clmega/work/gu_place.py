import collections,statistics as s
P=collections.defaultdict(list)
for l in open('traces/mega12-trace-p1200.tsv'):
    t=l.rstrip('\n').split('\t')
    if t[0]=='M': cur=(t[1],t[2])
    elif t[0]=='P' and cur[1]=='1' and 'gu_row1_m6_f32_iq1s' in t[4]: P[t[2],cur[0]].append((int(t[10]),int(t[11])))
S=[7,8,9,10,11,12,13,17,18,19,26,31,37,38]
print('layer   ',*[f'{x:5d}' for x in S])
for c in '012':
    r=[sorted(v) for (k,_),v in P.items() if k==c and len(v)==14]
    print('card',c,' ',*[f'{s.median((x[i][1]-x[i][0])*.04 for x in r):5.1f}' for i in range(14)],' steps',len(r))
