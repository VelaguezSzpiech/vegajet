import sys,importlib.util,collections,statistics as st
D='/srv/dev/projects/ds41-iq1m/clprefill/work/steptrace/'; sp=importlib.util.spec_from_file_location('read',D+'read.py'); R=importlib.util.module_from_spec(sp); sp.loader.exec_module(R)
S=list(R.load(open('/srv/dev-bulk/builds/ds41-iq1m-clprefill/steptrace/steptrace1.tsv').read().splitlines(),R.fields())[0].values())
print(len(S),[k for k in S[0]])
ex={l:{'gate_up_MB_a_card':9.,'down_MB_a_card':5.} for l in range(40)}
X=[R.step(x,ex) for x in S]
for text in sorted({x.get('text') for x in X}):
    Y=[x for x in X if x.get('text')==text]; v=[x['T']['host: main model']/1e3 for x in Y]
    print(text,'host main ms: median %.2f, 90 %% %.2f, max %.2f, share of steps above 2 ms %.2f'%(st.median(v),st.quantiles(v,n=10)[8],max(v),sum(a>2 for a in v)/len(v)))
    print('  by step:',' '.join('%.1f'%a for a in v))
    print('  card work ms, 1 row, median: %.2f'%st.median([(x['wall']/1e3-x['T']['host: main model']/1e3) for x in Y if x['m']==1]))
    # idle stretches of all three cards inside verify: where, how long
    C=collections.Counter(); H=collections.Counter(); big=[]
    for x in Y:
        M=x['M']; a,b=[t for n,t in M if n=='verify'][0],[t for n,t in M if n=='verify over'][0]; iv=[]
        for r in(0,1,2):
            g0,h0,g1,h1=x['C'][r]; f=(h1-h0)/(g1-g0); iv+=[(h0+(k[5]-g0)*f,h0+(k[6]-g0)*f) for k in x['K'][r] if k[1] not in R.WAIT]
        iv.sort(); e=a
        for p,q in iv+[(b,b)]:
            p=min(max(p,a),b)
            if p>e:
                l=[n for n,t in M if t<=e][-1]; ce=sum(1 for n,t in M if n=='chain_enqueued' and t<=e); C[l]+=(p-e)/1e6/len(Y); H[ce]+=(p-e)/1e6/len(Y)
                if p-e>3e5: big.append((round((p-e)/1e6,2),x['pos'],x['m'],ce,l))
            e=max(e,min(max(q,a),b))
    print('  idle ms a step by last host mark:',{k:round(c,2) for k,c in C.most_common(6)}); print('  by number of chains enqueued:',{k:round(c,2) for k,c in H.most_common(12)}); print('  gaps above 0.3 ms:',len(big),'sum a step %.2f'%(sum(b[0] for b in big)/len(Y)),sorted(big,reverse=True)[:8])
print('=== slow stretch against calm, pn1m')
Y=[x for x in X if x['text'].startswith('pn1m')]; slow=set(range(47,132))
def med(v): return round(st.median(v),1) if v else None
for m in(1,2,3):
    for name,sel in(('calm',lambda i:i not in slow),('slow',lambda i:i in slow)):
        Z=[x for i,x in enumerate(Y) if sel(i) and x['m']==m]
        if not Z: continue
        out=collections.defaultdict(list); bl=collections.defaultdict(list); after=collections.Counter(); n1=collections.defaultdict(list)
        for x in Z:
            for k,v in x['T'].items(): bl[k].append(v/1e3)
            M=[(n,t) for n,t in x['M']]; ce=[t for n,t in M if n=='chain_enqueued']; hr=[t for n,t in M if n=='host_ready']; rs=[t for n,t in M if n=='routed_submitted']
            K={}
            for r in(0,1,2):
                g0,h0,g1,h1=x['C'][r]; f=(h1-h0)/(g1-g0); K[r]=[(h0+(k[5]-g0)*f,h0+(k[6]-g0)*f,k[1],k[4]) for k in x['K'][r]]
            out['ce->host_ready'].append(sum(b-a for a,b in zip(ce,hr))/1e6); out['host_ready->next ce'].append(sum(b-a for a,b in zip(hr,ce[1:]))/1e6)
            # queue delay: launch start minus the later of queued and end of the launch before on the card
            for r in(0,1,2):
                d=0; e=0
                for a,b,n,q in K[r]:
                    if e: d+=max(0,a-max(q,e))
                    e=max(e,b)
                out[f'card {r}: start late after queued and predecessor'].append(d/1e6)
            # idle gaps of all cards by the launch that ends them
            a0=[t for n,t in M if n=='verify'][0]; b0=[t for n,t in M if n=='verify over'][0]; iv=sorted((a,b,n,r,q) for r in K for a,b,n,q in K[r] if n not in R.WAIT); e=a0
            for a,b,n,r,q in iv:
                if a>e and a<b0:
                    late='queued before the gap' if q<=e else 'queued inside the gap'; after[(n.split('_f32')[0],r,late)]+=(a-e)/1e6/len(Z)
                e=max(e,b)
        print(m,'rows',name,len(Z),'steps, idle',med([v for v in bl['host: main model']]),{k:round(st.median(v),2) for k,v in out.items()})
        print('    gaps end with:',[(k,round(c,2)) for k,c in after.most_common(7)])
        print('    blocks:',{k:round(st.median(v),2) for k,v in sorted(bl.items(),key=lambda a:-st.median(a[1]))[:12]})
print('=== signal')
import bisect
def lat(x):
    M=x['M']; g0,h0,g1,h1=x['C'][1]; f=(h1-h0)/(g1-g0); one=x['m']==1; E=sorted(h0+(k[6]-g0)*f for k in x['K'][1] if (k[1].startswith('bf16_row1_pub') if one else (k[1]=='gtt_pub_m6' and k[2]==256)))
    out=[]; ce=None
    for n,t in M:
        if n=='chain_enqueued': ce=t
        if n=='host_ready':
            i=bisect.bisect_right(E,t+8000)-1
            if i>=0 and E[i]>ce-8000: out.append((t-E[i])/1e3)
    return out
P1=[x for x in X if x['text'].startswith('p1m')]
for nm,Z in(('pn1m calm',[x for i,x in enumerate(Y) if i not in slow]),('pn1m slow',[x for i,x in enumerate(Y) if i in slow]),('p1m',P1)):
    A=[lat(x) for x in Z]; v=sorted(a for z in A for a in z); print(nm,'signals found a step',len(v)/len(Z),'signal end -> host_ready us: median %.1f, 90 %% %.1f, 99 %% %.1f; sum a step ms: median %.2f'%(st.median(v),v[len(v)*9//10],v[len(v)*99//100],st.median([sum(z)/1e3 for z in A])))
    b=[]
    for x in Z:
        c=[(n,t) for n,t in x['M']]; hr=[t for n,t in c if n=='host_ready']; q=sorted(k[4] for r in(0,1,2) for k in x['K'][r]); b.append(sum(q[i]-t for t in hr if (i:=bisect.bisect_right(q,t))<len(q))/1e6)
    print('   host_ready -> first launch queued, sum a step ms: median %.2f'%st.median(b))
t0=Y[0]['b']; print('slow stretch from %.1f to %.1f s after the start of the stamped pass'%((Y[47]['b']-t0)/1e9,(Y[131]['b']-t0)/1e9))
print('=== late')
for nm,Z in(('pn1m calm',[x for i,x in enumerate(Y) if i not in slow]),('pn1m slow',[x for i,x in enumerate(Y) if i in slow]),('p1m',P1)):
    v=sorted(a for x in Z for a in lat(x) if a>100); n=sum(any(a>100 for a in lat(x)) for x in Z); print(nm,len(Z),'steps,',n,'with a signal seen more than 100 us late; delays us:',[round(a) for a in v][:60])
