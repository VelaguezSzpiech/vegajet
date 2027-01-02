import re,sys,json,statistics as st
from pathlib import Path
s=Path(sys.argv[1]).read_text()
a={}
for line in s.splitlines():
 m=re.match(r'RAW ARM m=1 pos=1200 arm=(\d+) opt=0x5f597ffe (.*)',line)
 if m:a[int(m[1])]=list(map(float,m[2].split()))
r={'kind':'MEASURED diagnostic; no optimization credit','samples':{k:{'n':len(v),'median_ms':st.median(v),'mean_ms':st.mean(v),'min_ms':min(v),'max_ms':max(v)} for k,v in a.items()}}
if set(a)=={0,1,2,3}:
 assert len({len(v) for v in a.values()})==1
 ordered=[(x+y)/2 for x,y in zip(a[0],a[1])];unordered=[(x+y)/2 for x,y in zip(a[2],a[3])]
 r['DERIVED_ordered_minus_unordered_ms']={'paired_median':st.median(x-y for x,y in zip(ordered,unordered)),'mean':st.mean(ordered)-st.mean(unordered)}
 r['DERIVED_duplicate_control_delta_ms']={str((i,j)):st.median(x-y for x,y in zip(a[i],a[j])) for i,j in [(0,1),(2,3)]}
r['exact_and_verdict']=[x for x in s.splitlines() if x.startswith(('FIRST_DIFF','NO_DIFF','VERDICT','EXACT','EXPERT_ORDER','MEASURED ARM','LOGITS'))]
print(json.dumps(r,indent=2))
