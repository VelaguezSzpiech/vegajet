"""guess.py : how often is 'all checked words right and the next draft word right too' true? drafttrace1, 4 short prose texts: checked rows of arm dspark-lazy-prune, truth from the depth-5 arm at the same place. MEASURED words, small sample."""
import re,collections
L=open('/srv/dev/projects/ds41-iq1m/clrace3/work/cards/drafttrace1.log',errors='replace').read(); pr={'prose1':25,'prose2':20,'prose3':31,'prose4':21}; n=collections.Counter(); ok=collections.Counter(); full=collections.Counter(); tot=collections.Counter()
for t,p0 in pr.items():
    def S(a): return [(int(x),int(y)) for x,y in re.findall(r'SPEC STEP '+a+' '+t+r' s=\d+ rows=(\d) keep=(\d)',L)]
    p=p0; five={}
    for r,k in S('dspark-depth-5-early-prune-timeline'):
        if r==6: five[p]=k
        p+=k
    p=p0
    for r,k in S('dspark-lazy-prune'):
        tot[r]+=1; full[r]+=k==r
        if p in five and r<6 and k==r: n[r]+=1; ok[r]+=five[p]>r
        p+=k
print('steps by rows',dict(sorted(tot.items())),'all kept',dict(sorted(full.items()))); print('all kept and known: next draft word right',{r:f'{ok[r]}/{n[r]}' for r in sorted(n)},f'together {sum(ok.values())}/{sum(n.values())}; all steps kept in full {sum(full.values())}/{sum(tot.values())}')
