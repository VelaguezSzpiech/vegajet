# forecast1m.py : drafted writing at 1,047,744, before the run draft1m. As forecast256.py, with the passes MEASURED in all1b at 1,047,856.
# RAM factor 3.40: at 1M every slot lent from the K/V area is taken back, 36 stay. SIMULATED on the recorded routes of this text (clrace3 place_p12k.log): 11.40 RAM experts per word at 36 slots, 3.35 at 236 (MEASURED 3.39).
# Only the steps MEASURED at 12,480: the same text goes on behind the far state (tail p12k). wall = wall there + (pass at 1M - pass at 1,200, same switches) + (RAM factor - 1) x RAM wait.
import re,collections
C='/srv/dev/projects/ds41-iq1m/clprefill/work/cards/'
A={(int(m),p,int(a)):float(v) for m,p,a,v in re.findall(r'MEASURED ARM m=(\d) pos=(1200|1047856) arm=(\d) .*?median=([\d.]+)',open('/srv/dev/projects/ds41-iq1m/clctx/work/cards/all1b.log').read())}
more={a:{m:A[m,'1047856',a]-A[m,'1200',a] for m in range(1,7)} for a in(0,1)}; E={1:0,2:.806,3:.816,4:.998,5:1.334,6:1.026}
S=collections.defaultdict(list)
for f in('prose1.log','prose2.log'):
    for l in open(C+f):
        m=re.match(r'SPEC STEP (\S+) \S+@12480 s=\d+ rows=(\d) keep=(\d) wall=([\d.]+)ms .*ram_wait=(\d+)us',l)
        if m and m[1] in('plain','dspark-lazy-prune','dspark-lazy-prune-new'): S[m[1]].append((int(m[2]),int(m[3]),float(m[4]),int(m[5])/1e3,E[int(m[2])] if m[1].endswith('new') and f=='prose1.log' else 0))
print('MEASURED longer passes at 1,047,856, ms by rows: today',{m:round(v,2) for m,v in more[0].items()},'new',{m:round(v,2) for m,v in more[1].items()})
for RAM,what in((3.4,'this text with the 36 own slots, THE FORECAST'),(1.,'waits as at 12,480'),(2.75,'mean of the four long texts'),(5.,'half as much again')):
    r={}
    for a,s in S.items():
        t=sum(w+more[a.endswith('new')][m]+(RAM-1)*x-e for m,k,w,x,e in s); r[a]=1e3*sum(x[1] for x in s)/t
        if RAM==3.4: print(f'DERIVED {a}: RAM wait {RAM*sum(x[3] for x in s)/len(s):.2f} ms per step = {100*RAM*sum(x[3] for x in s)/t:.0f} % of the step')
    print(f'{"FORECAST" if RAM==3.4 else "DERIVED"} RAM factor {RAM} ({what}):',{a:round(v,1) for a,v in r.items()},'new against today %+.1f %%'%(100*(r['dspark-lazy-prune-new']/r['dspark-lazy-prune']-1)))
s=S['dspark-lazy-prune']; o=sum(w+more[0][m]+2.4*x for m,k,w,x,e in s); d=sum(A[m,'1047856',0]-A[m,'1047856',1]+E[m] for m,*_ in s)
print('DERIVED same steps for both arms: %.0f us saved per step, %+.1f %%'%(1e3*d/len(s),100*(o/(o-d)-1)))
