import re,collections,statistics
A=collections.defaultdict(list); prof=collections.defaultdict(list); cards=collections.defaultdict(float)
mode=0
for line in open('work/split-card.log'):
    if line.startswith('SWITCH VJ_Q4_AR_SPLIT='): mode=int(line.strip().split('=')[-1]); continue
    if line.startswith('STEP') or line.startswith('EXACT'): print(mode,line.strip())
    m=re.match('RESULT chats=(\\d+).*step median ([0-9.]+)',line)
    if m: A[int(m[1]),mode].append(float(m[2])); continue
    m=re.match(r'MRI layer=(\d+) part=(site_attn|site_moe):vj_q4_ar_(\w+) card=(\d+) us=([\d.]+).*case=(\d+)x1',line)
    if m:
        l,part,name,r,us,n=m.groups(); kind='experts' if part=='site_moe' else 'full' if int(l)%4==3 else 'linear'
        prof[int(n),mode,name,kind,l].append(float(us)); cards[n,name,kind,int(r)]+=float(us)
for n in (30,16):
    a,b=A[n,0],A[n,1];print(n,'old/new',a,b)
    if a and b:print('step delta ms',round(statistics.mean(a)-statistics.mean(b),3))
    for mode in [0,1]:
        x=collections.defaultdict(list)
        for (k,v,name,kind,l),us in prof.items():
            if k==n and mode==v and len(us)==3:x[name,kind].append(min(us))
        for (name,kind),v in x.items(): print(n,name,kind,'n',len(v),'per-card',*[round(cards[str(n),name,kind,r]/len(v),2) for r in range(3)],'min',round(statistics.mean(v),2))
        print(n,mode,'sites',sum(map(len,x.values())),'min-card exchange proxy us',round(sum(map(sum,x.values())),1))
