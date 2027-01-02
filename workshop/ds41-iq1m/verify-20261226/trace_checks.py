# trace_checks.py : idle windows for an async drafter, RAM waits, copy times, launch and AllReduce counts (files only, from the mri zip)
import csv,gzip,collections,statistics as st,sys
Z=sys.argv[1]; rd=lambda f:csv.DictReader(gzip.open(Z+'/'+f,'rt'))
S=list(rd('1m_steps.csv.gz'))
for t in ('pn1m@1047744','p1m@1047744'):
    steps={int(r['pos']):r for r in S if r['text']==t}
    iv=collections.defaultdict(lambda:[[],[],[]]); dr=collections.defaultdict(list); cnt=collections.Counter()
    for r in rd('1m_launches.csv.gz'):
        if r['text']!=t: continue
        p=int(r['position']); c=int(r['card']); a=float(r['start_us']); b=a+float(r['length_us']); k=r['kernel']
        cnt[k,c]+=1
        if k=='p2p_wait_m6': continue
        iv[p][c].append((a,b))
    allidle=[]; step=[]; longw=[]; idle=[[],[],[]]
    for p,r in steps.items():
        wall=float(r['ms'])*1e3; merged=sorted(x for c in iv[p] for x in c if x[1]>0)
        # time with NO card busy, and with each card idle
        def gaps(xs,lo,hi):
            out=[]; e=lo
            for a,b in sorted(xs):
                a=max(a,lo); b=min(b,hi)
                if b<=a: continue
                if a>e: out.append(a-e)
                e=max(e,b)
            if hi>e: out.append(hi-e)
            return out
        g=gaps(merged,0,wall); allidle.append(sum(g)); longw.append(sum(x for x in g if x>100)); step.append(wall)
        for c in range(3): idle[c].append(sum(x for x in gaps(iv[p][c],0,wall) if x>100))
    n=len(steps)
    print(t,'steps',n,'mean step ms %.2f'%(st.mean(step)/1e3))
    print('  all three cards idle: mean %.2f ms a step, in gaps over 100 us %.2f ms'%(st.mean(allidle)/1e3,st.mean(longw)/1e3))
    print('  single card idle in gaps over 100 us, ms a step: card0 %.2f card1 %.2f card2 %.2f'%tuple(st.mean(x)/1e3 for x in idle))
    print('  per step: p2p_pub card0 %.0f card1 %.0f, p2p_wait card1 %.0f, gtt_pub card1 %.0f, all launches %.0f'%(cnt['p2p_pub_m6',0]/n,cnt['p2p_pub_m6',1]/n,cnt['p2p_wait_m6',1]/n,cnt['gtt_pub_m6',1]/n,sum(cnt.values())/n))
    w=[float(r['ram_wait_ms']) for r in steps.values()]; print('  RAM expert wait ms a step mean %.2f'%st.mean(w))
R=list(rd('1m_ram.csv.gz'))
for c in '012':
    d=[float(r['copy_end_us'])-float(r['copy_start_us']) for r in R if r['card']==c and r['copy_end_us']]
    mb=[float(r['MB']) for r in R if r['card']==c]
    print('expert copy card',c,'mean us %.0f median %.0f mean MB %.3f'%(st.mean(d),st.median(d),st.mean(mb)))
