# whyfit.py   card times of attend64a against the simulator with several rates of the second-level cache; new and today at the same shapes. One offset (submit) for all.
import re,sys,json
src=open('sim.py').read().replace("PAR=dict(dram=520.)","PAR=dict(dram=520.,l2=L2)")
import io,contextlib
card={}
for l in open('../cards/attend64a.log'):
    m=re.match(r'(window|sparse) at (\d+) (today|new) +forwards +([\d.]+) +[\d.]+ +backwards +([\d.]+)',l)
    if m: card[m[1],int(m[2]),m[3]]=(float(m[4])+float(m[5]))/2
for L2 in (1200.,900.,700.,550.):
    rows=[]
    for k,p in (('window',0),('window',320),('window',1536),('sparse',320),('sparse',1536),('sparse',1856)):
        sp=int(k=='sparse'); sys.argv=['sim.py','vj_hy41_prefill_score',k[0],str(sp),str(p),'11' if sp else '22']; g=dict(L2=L2)
        with contextlib.redirect_stdout(io.StringIO()): exec(src,g)
        for n,r in (('today',g['a'][0]),('new',g['b'][0])): rows.append((k,p,n,r['us'],card[k,p,n],r['l2_b']/1e6))
    o=sorted(c-s for *_,s,c,_ in rows)[len(rows)//2]; print(f'L2 {L2:.0f} offset {o:.0f} rms {(sum((c-s-o)**2 for *_,s,c,_ in rows)/len(rows))**.5:.1f}: '+', '.join(f'{k[0]}{p} {n} {s:.0f}+{o:.0f}/{c:.0f} ({m:.0f} MB)' for k,p,n,s,c,m in rows),flush=True)
print('DONE')
