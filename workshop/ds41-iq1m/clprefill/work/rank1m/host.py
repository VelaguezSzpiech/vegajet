"""host.py TRACE : the host between the router's result on card 1 and the first routed launch (replay.py, same dependencies). What is it made of, and what would it save?
ram = layer with a RAM expert that was waited for more than 5 us; typical = median lag of the layers without one, by rows; late = more than 100 us."""
import sys,collections,json,os,statistics as st,replay
TR=sys.argv[1]; MIX=replay.MIX; R={}
for text,ok in(('pn1m',lambda m:m<4),('p1m',lambda m:m>=4)):
    for m,d,X,g in replay.steps(TR,text):
        if not ok(m): continue
        acc=collections.defaultdict(list); L=[]; rows=[]
        for q in d['res']:
            N,dep,pure,role,Q,T,first,ht,by=d['build'](q); x=replay.WHO[N[0].r,N[0].i][1]; ram={c[0] for c in x['R'] if c[9]-c[8]>5000}; lag={}
            for k,v in dep.items():
                for p,l in v:
                    if l>0: lag.setdefault(k.layer,[]).append(l)
            L+=[min(v) for l,v in lag.items() if l not in ram]; rows.append((N,dep,pure,Q,first,ht,d,ram))
        typ=st.median(L); W=collections.defaultdict(float)
        for N,dep,pure,Q,first,ht,d,ram in rows:
            run=lambda f:d['span'](N,collections.defaultdict(list,{k:[(p,f(k,l) if l>0 else l) for p,l in v] for k,v in dep.items()}),pure,Q,first,lambda q,i:True)[0]+ht; b=run(lambda k,l:l); n=len(rows)
            W['all of it gone']+=(b-run(lambda k,l:0.))/n; W['layers with a RAM wait: down to typical']+=(b-run(lambda k,l:min(l,typ) if k.layer in ram else l))/n; W['layers without: down to typical']+=(b-run(lambda k,l:min(l,typ) if k.layer not in ram else l))/n
            W['typical part gone, rest stays']+=(b-run(lambda k,l:max(0.,l-typ)))/n; W['typical part halved']+=(b-run(lambda k,l:l-min(l,typ)/2))/n
            # two parts at once at the floor of read.py is in replay.py; here: experts of both kinds, and all matrices
            info={k:replay.WHO[k.r,k.i][0] for k in N}
        W['typical lag us']=typ*1e3; W['layers with a RAM wait']=1e3*sum(len(r[7]) for r in rows)/len(rows); R[m]=W
tot=sum(MIX.values())
for k in R[2]: print(f"{k:45s} mix {sum(MIX[m]*R[m][k] for m in R)/tot/1e3:7.2f} | by rows "+' '.join(f'{R[m][k]/1e3:.2f}' for m in sorted(R)))
