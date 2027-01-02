import json,os,sys,time,glob,re,collections
B=time.mktime((2026,12,25,1,30,0,0,0,-1)); C=time.mktime((2026,12,25,10,6,0,0,0,-1))
for root in ('/srv/dev/projects/ds41-iq1m','/srv/dev/projects/hy41-flash','/srv/dev-bulk/builds/hy41'):
    res=collections.defaultdict(lambda:[0,0,0,'',collections.Counter()])
    for l in sorted(os.listdir(root)):
        p=f'{root}/{l}'
        if not os.path.isdir(p) or l in('gate','meta','main'): continue
        for d,ds,fs in os.walk(p):
            ds[:]=[x for x in ds if x not in('.git','src','traces','node_modules','obj')]
            if d.count('/')-p.count('/')>5: ds[:]=[]
            for f in fs:
                if not f.endswith(('.json','.jsonl')): continue
                q=f'{d}/{f}'
                try: st=os.stat(q)
                except OSError: continue
                if st.st_mtime<B or st.st_size>5e7: continue
                try: h=open(q).read(4000)
                except Exception: continue
                if 'irongate-sim' not in h: continue
                m=re.search(r'"model": *"(\w+)"',h); r=res[l]; r[0]+=1; r[4][m and m[1]]+=1
                if st.st_mtime>C: r[1]+=1
                r[3]=max(r[3],time.strftime('%H:%M',time.localtime(st.st_mtime)))
    print(root)
    for l,r in res.items(): print(f'  {l:12} logs {r[0]:4}  since 10:06 {r[1]:3}  last {r[3]}  {dict(r[4].most_common(4))}')
