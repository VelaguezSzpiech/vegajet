from pathlib import Path
import re,sys,statistics as st,csv
d=Path(__file__).resolve().parents[1]
matches={}
times=[]
def med(x):return round(st.median(x),3)
for path in sys.argv[1:]:
    for l in Path(path).read_text().splitlines():
        if l.startswith('CASE M='):
            op=int(l.split('prefix=')[1])
            times=[]
        if l.startswith('pair '):
            p,ctrl,prop=map(float,l.split()[1:])
            assert p==len(times)
            times.append((ctrl,prop,ctrl-prop))
        if 'guards exact 41 pairs median us' not in l:continue
        assert len(times)==41
        m=int(l.split()[0].split('=')[1]);n=int(l.split()[1].split('=')[1])
        a,b,diff=map(med,zip(*times))
        p10,p90=[round(sorted(t[2]for t in times)[i],3)for i in [4,36]]
        matches[m,op]=(n,a,b,diff,p10,p90, int(diff>0 and a>b and p10>0))
        times=[]
writer=csv.writer(sys.stdout,delimiter='\t',lineterminator='\n')
writer.writerow(('M','prefix','N','old_us','new_us','delta_us','p10','p90','select'))
for k,v in sorted(matches.items()):writer.writerow((*k,*v))
