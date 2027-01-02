"""ram.py : waits for experts from main memory in recorded draft runs, by rows. MEASURED per step in the logs of clrace3."""
import re,statistics as st,collections
W={2:9,3:20,4:12,5:8,6:4}
for f,tag in(('prose_p12k','p12k_on@12480'),('long3_m12k','m12k_on@12480')):
    t=open(f'clrace3/work/cards/{f}.log',errors='replace').read()
    for arm in sorted(set(re.findall(r'SPEC STEP (\S+) ',t))):
        S=[(int(r),float(tg),int(n),float(w)/1e3,float(e)) for r,tg,e,n,w in re.findall(r'SPEC STEP '+re.escape(arm)+r' \S+ s=\d+ rows=(\d) keep=\d wall=[\d.]+ms target=([\d.]+)ms eng=([\d.]+)ms.*? ram=(\d+) ram_wait=(\d+)us',t)]
        if len(S)<50: continue
        d=[x for x in S if x[0]>1]; line=f'{f} {arm}: {len(S)} steps; '
        for m in range(1,7):
            z=[x for x in S if x[0]==m]
            if z: line+=f'{m} rows n={len(z)} RAM {st.mean(x[2] for x in z):.1f} wait {st.mean(x[3] for x in z):.2f} ms (none: {sum(x[2]==0 for x in z)}); '
        if d: line+=f'mean of passes with 2 to 6 rows: {st.mean(x[3] for x in d):.2f} ms; all steps {st.mean(x[3] for x in S):.2f}; Engram wait {st.mean(x[4] for x in d):.2f}'
        print(line)
