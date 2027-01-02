"""where.py : the 12.2 ms per kept word at 1M (score1m_stack, score1n_stack, three drafted passes at each of four places), from the step lines. MEASURED unless marked."""
import re,collections,statistics as st
P='/srv/dev/projects/ds41-iq1m/clprefill/work/cards/'
def load():
    R=[]
    for run in('score1m_stack','score1n_stack'):
        cur=None; cost=[]
        for l in open(P+run+'.log',errors='replace'):
            m=re.match(r'SPEC STEP (\S+) (\S+)@(\d+) s=(\d+) rows=(\d) keep=(\d) wall=([\d.]+)ms target=([\d.]+)ms eng=([\d.]+)ms\(pf=([\d.]+),l1=([\d.]+),l14=([\d.]+)\).*? ram=(\d+) ram_wait=(\d+)us drafted=(\d+) at=\S+ run_delay=(\d+)us',l)
            if m:
                if m[4]=='1': cur=dict(run=run,arm=m[1],place=m[2]+'@'+m[3],s=[]); R.append(cur)
                cur['s'].append(dict(m=int(m[5]),k=int(m[6]),wall=float(m[7]),tar=float(m[8]),eng=float(m[9]),ram=int(m[13]),rw=int(m[14])/1e3,dr=int(m[15]),rd=int(m[16])/1e3)); continue
            m=re.match(r'MEASURED SPEC draft cost \S+: (\d+) drafts, enqueue (\d+) us, wait (\d+) us, read (\d+) us; commit (\d+) us \((\d+) calls',l)
            if m: cur['cost']=tuple(map(float,m.groups()))
            m=re.match(r'MEASURED SPEC (\S+) \S+ prompt=.*ms/token=([\d.]+)',l)
            if m: cur['mspw']=float(m[2])
            m=re.match(r'MEASURED SPEC tool .*inside the loop ([\d.]+), Engram reads ahead ([\d.]+), disk statistics [\d.]+, bookkeeping before ([\d.]+) after ([\d.]+)',l)
            if m: cur['tool']=tuple(float(x)/1e3 for x in m.groups())
    return R
if __name__=='__main__':
    R=[r for r in load() if r['arm'].startswith('dspark')]; G=collections.defaultdict(list)
    for r in R: G[r['place']].append(r)
    print('pass by pass: place, steps, words/step, ms/word of the log, sum of step walls/word'); tot=collections.defaultdict(float)
    for r in R:
        s=r['s']; w=sum(x['k'] for x in s); print(f"{r['place']:14s} {len(s):4d} {w/len(s):.3f} {r['mspw']:.3f} {sum(x['wall'] for x in s)/w:.3f}  one-row target-ram {st.mean(x['tar']-x['rw'] for x in s if x['m']==1):.2f}  tool {r['tool']} cost {r['cost']} run_delay {sum(x['rd'] for x in s)/w:.3f}")
    names=['cards: target step without RAM waits','RAM expert waits','Engram waits','draft: wait for the cards','draft: enqueue, read','draft: commit','host rest inside the step','between steps (bookkeeping)']
    T={}; print('\nms per kept word'); print(f"{'part':40s}"+''.join(f'{p:>15s}' for p in G)+'       mean   per step')
    allsteps=[]; 
    for p,g in G.items():
        acc=collections.defaultdict(list)
        for r in g:
            s=r['s']; w=sum(x['k'] for x in s); n=len(s); d,enq,wt,rd,cm,calls=r['cost']; S=lambda k:sum(x[k] for x in s)
            v=[(S('tar')-S('rw'))/w,S('rw')/w,S('eng')/w,wt/1e3*d/w,(enq+rd)/1e3*d/w,cm/1e3*n/w]; v.append(S('wall')/w-sum(v)); v.append(r['mspw']-S('wall')/w); 
            for a,b in zip(names,v): acc[a].append(b)
            acc['SUM'].append(r['mspw']); acc['steps/word'].append(n/w); acc['rows/word'].append(S('m')/w); acc['experts/word'].append(S('ram')/w)
        T[p]={a:st.mean(b) for a,b in acc.items()}
    for a in names+['SUM','steps/word','rows/word','experts/word']:
        me=st.mean(T[p][a] for p in T); print(f'{a:40s}'+''.join(f'{T[p][a]:15.2f}' for p in T)+f'{me:11.2f}'+(f'{me/st.mean(T[p]["steps/word"] for p in T):11.2f}' if a not in('steps/word',) else ''))
    print('\nby rows of the step, all places: steps %, kept words, target-ram ms, ram wait, experts, eng, wall; ms per kept word that this width costs')
    # each place weighs the same: weight of a step = 1/(kept words of its place)
    ws=collections.defaultdict(lambda:collections.defaultdict(float))
    for p,g in G.items():
        w=sum(x['k'] for r in g for x in r['s'])
        for r in g:
            for x in r['s']:
                for k in('k','tar','rw','ram','eng','wall'): ws[x['m']][k]+=x[k]/w/len(G)
                ws[x['m']]['n']+=1/w/len(G)
    N=sum(ws[m]['n'] for m in ws)
    for m in sorted(ws):
        q=ws[m]; n=q['n']; print(f"{m} rows {100*n/N:5.1f} %  kept {q['k']/n:.2f}  target-ram {(q['tar']-q['rw'])/n:6.2f}  ram {q['rw']/n:5.2f} ({q['ram']/n:5.1f})  eng {q['eng']/n:4.2f}  wall {q['wall']/n:6.2f} | {q['wall']:.2f} ms per word, {q['k']*100:.0f} % of the words")
    TT={m:(ws[m]['tar'])/ws[m]['n'] for m in ws}; print('\nthrown-away checked words, DERIVED: target time of the width minus that of the words kept (mean times per width, RAM waits inside), ms per kept word')
    for p,g in G.items():
        tm={m:st.mean(x['tar'] for r in g for x in r['s'] if x['m']==m) for m in range(1,7) if any(x['m']==m for r in g for x in r['s'])}
        for m in range(1,7): tm.setdefault(m,TT[m])
        w=sum(x['k'] for r in g for x in r['s']); print(p, f"{sum(tm[x['m']]-tm[x['k']] for r in g for x in r['s'])/w:.2f}", 'checked and dropped', f"{sum(x['m']-x['k'] for r in g for x in r['s'])/w:.2f} per word; one-row steps with a draft {sum(x['m']==1 and x['dr']>0 for r in g for x in r['s'])/sum(len(r['s']) for r in g):.2f}")
