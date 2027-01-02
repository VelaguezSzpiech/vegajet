# forecast256.py : drafted writing at 262,336 with the MEASURED passes of all1b (262,064, bit-equal arms), before the run draft256. Step mixes: prose2 (12,480 and 12,672) and prose1, today's and the new arm.
# wall(step) = wall there + (pass at 262,064 - pass at 1,200 with the same switches, both all1b) + (RAM factor - 1) x RAM wait - what the loop's own expert kernels save is already in the walls of the new arm.
import re,collections,sys
PLACE=sys.argv[1] if len(sys.argv)>1 else ''  # @12480: only that place; 262,336 goes on with the same text as 12,480 (state = tail of p12k)
C='/srv/dev/projects/ds41-iq1m/clprefill/work/cards/'
A={int(m)*100+int(a)+(50 if p=='262064' else 0):float(v) for m,p,a,v in re.findall(r'MEASURED ARM m=(\d) pos=(1200|262064) arm=(\d) .*?median=([\d.]+)',open('/srv/dev/projects/ds41-iq1m/clctx/work/cards/all1b.log').read())}
more={a:{m:A[m*100+a+50]-A[m*100+a] for m in range(1,7)} for a in(0,1)}
RAM=(.90+.78+1.16+1.70)/(.83+.70+1.03+1.53)   # expert slots lent to the K/V area, mean of the four long texts (real_long.log)
print('MEASURED longer passes at 262,064, ms by rows: today',{m:round(v,2) for m,v in more[0].items()},'new',{m:round(v,2) for m,v in more[1].items()},'RAM factor %.2f'%RAM)
S=collections.defaultdict(list)
for f in('prose1.log','prose2.log'):
    for l in open(C+f):
        m=re.match(r'SPEC STEP (\S+) (\S+) s=(\d+) rows=(\d) keep=(\d) wall=([\d.]+)ms .*ram_wait=(\d+)us',l)
        if m and (PLACE in m[2]) and m[1] in('plain','dspark-lazy-prune','dspark-lazy-prune-new'): S[m[1],f[:6]].append((int(m[4]),int(m[5]),float(m[6]),int(m[7])/1e3))
# prose1's new arm had no expert kernels: they are taken off there
E={1:0,2:.806,3:.816,4:.998,5:1.334,6:1.026}; T=collections.defaultdict(lambda:[0,0.])
for (a,f),s in sorted(S.items()):
    new=a.endswith('new'); t=sum(w+more[new][r]+(RAM-1)*x-(E[r] if new and f=='prose1' else 0) for r,k,w,x in s); n=sum(k for _,k,_,_ in s); T[a][0]+=n; T[a][1]+=t
    print(f'DERIVED {f} {a}: {n} words, there {1e3*n/sum(x[2] for x in s):.1f} tok/s, at 256K {1e3*n/t:.1f}')
v={a:1e3*n/t for a,(n,t) in T.items()}; print('FORECAST at 262,336:',{a:round(x,1) for a,x in v.items()},'new against today %+.1f %%'%(100*(v['dspark-lazy-prune-new']/v['dspark-lazy-prune']-1)))
# the same steps for both arms (today's mix): what the kernels alone give, without another word mix
s=S['dspark-lazy-prune','prose1']+S['dspark-lazy-prune','prose2']; o=sum(w+more[0][r]+(RAM-1)*x for r,k,w,x in s); d=sum(A[r*100+50]-A[r*100+51]+E[r] for r,k,w,x in s)
print('DERIVED same steps for both arms: %.0f us saved per step, %.1f -> %.1f tok/s, %+.1f %%'%(1e3*d/len(s),1e3*sum(x[1] for x in s)/o,1e3*sum(x[1] for x in s)/(o-d),100*(o/(o-d)-1)))
