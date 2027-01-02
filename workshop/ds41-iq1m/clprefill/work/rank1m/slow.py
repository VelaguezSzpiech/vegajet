"""slow.py : slow stretches. Step time without RAM and Engram waits against the median of its width over all four places."""
import where,statistics as st
R=[r for r in where.load() if r['arm'].startswith('dspark')]; md={m:st.median(x['tar']-x['rw'] for r in R for x in r['s'] if x['m']==m) for m in range(1,7)}
ex=0; W=0
for r in R:
    d=[x['tar']-x['rw']-md[x['m']] for x in r['s']]; w=sum(x['k'] for x in r['s']); run=''.join('#' if v>1.2 else '.' for v in d); g=sum(max(0,v) for v in d if v>1.2); print(r['place'],f'over the median by more than 1.2 ms: {sum(v>1.2 for v in d)} of {len(d)}, costs {g/w:.2f} ms per word'); print('  ',run); ex+=g/w/len(R)
print('mean over the passes',round(ex,2),'ms per word; median by width',{m:round(v,2) for m,v in md.items()})
# fixed part and part per row
