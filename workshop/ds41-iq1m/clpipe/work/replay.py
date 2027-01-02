"""Replays the traced launches of the prompt under another order: python3 replay.py FILE.tsv
DERIVED: kernel times are the traced ones (dense launches T=a+b*blocks from launch-ends.log), link rates the traced ones of long pushes."""
import sys
from tl import load
L=load(sys.argv[1]);N=1200;X8,X16=6.4e3,12.2e3 # MB/s -> bytes per us
own0=[448,304,448];H=20544;PB=20480
def rate(a,b): return X8 if 1 in(a,b) else X16
split={}  # where the time of a card goes
def share():
    C=[dict(compute=0,copy=0,peer=0,host=0) for _ in range(3)]
    for s,q in L.items():
        ev=[sorted((a,b,n) for n,x,y,a,b,_ in q['p'][r]) for r in range(3)]
        end=q['m'][-1][1]
        busy=[[(a,b) for a,b,n in v] for v in ev]
        for r in range(3):
            t=0.
            for a,b,n in ev[r]+[(end,end,'')]:
                a=max(a,0);b=min(max(b,a),end)
                if a>t: # idle: another card busy or none
                    k=0.;pts=sorted({t,a}|{p for o in range(3) if o!=r for z in busy[o] for p in z if t<p<a})
                    for u,v in zip(pts,pts[1:]):
                        m=(u+v)/2;any_=any(x<=m<y for o in range(3) if o!=r for x,y in busy[o])
                        C[r]['peer' if any_ else 'host']+=v-u
                    t=a
                if b>t:
                    C[r]['copy' if n in('copy','reduce_dir','stamp','kfd_memcpy_u32') else 'compute']+=b-t;t=b
    print('per card, ms: compute / copy and exchange / other card still works / no card works (host)')
    for r in range(3):print(' card %d  %5.0f  %5.0f  %5.0f  %5.0f  = %.0f'%(r,*(C[r][k]/1e3 for k in('compute','copy','peer','host')),sum(C[r].values())/1e3))
share()
fix={'q8_5120':(642.3,23.45),'bf16_5120':(807.9,2.79),'gu_q5k_k16':(386.4,34.68),'dn_q5k_k16':(47.5,14.62)}
def ph(q,name):
    m=q['m'];i=[n for n,_ in m].index(name);return m[i][1],m[i+1][1]
def model(even,second,qa,flush,push_rate=1.0):
    """push_rate: share of the link rate the pushes reach (traced: about 0.75 with two senders on one receiver)"""
    own=[400]*3 if even else own0;tot=0.;D=dict(A=0.,B=0.,start=0.,routed=0.,end=0.);lim={}
    px=lambda o,row:max(N-o[1],2*o[1])*row/X8/push_rate
    law=lambda o:sum(fix[n][0]+fix[n][1]*o/16 for n in('gu_q5k_k16','dn_q5k_k16'))+9
    for s,q in L.items():
        a0,a1=ph(q,'begin');i0,i1=ph(q,'index');b0,b1=ph(q,'attention');c0,c1=ph(q,'router');d0,d1=ph(q,'experts')
        def dur(r,names,lo,hi): return sum(b-a for n,x,y,a,b,_ in q['p'][r] if n in names and lo<=a<hi)
        def ownA(r,o):
            f=o/own0[r];v=dur(r,('post','hcmix','hcout','prep','query','keys','select'),a0,a1)*f
            return v+sum((b-a)*(fix[n][0]+fix[n][1]*o/16)/(fix[n][0]+fix[n][1]*own0[r]/16) for n,x,y,a,b,_ in q['p'][r] if n in('q8_5120','bf16_5120') and a0<=a<a1)
        pushA=max(sum(b-a for n,x,y,a,b,_ in q['p'][r] if n=='copy' and a0<=a<a1 and x*16>150000 and b-a>20) for r in range(3))
        plain=s not in(2,8,14,20,24,28,32,36,39)
        A=(a1-a0)-max(ownA(r,own0[r]) for r in range(3))+max(ownA(r,own[r]) for r in range(3))
        if qa and plain: A-=pushA
        elif even: A-=pushA*(1-800/896)
        B=(i1-i0)+(b1-b0)
        g=[min(a for n,x,y,a,b,_ in q['p'][r] if n=='gather' and a>c0) for r in range(3)]
        st=max([a for n,x,y,a,b,_ in q['p'][r] if n=='gu_q5k_k16' and c0<a<g[r]][1] for r in range(3))-c0
        xr=[dur(r,('post','hcmix','hcout'),c0,d0)*own[r]/own0[r]+110 for r in range(3)]
        sc=[fix['bf16_5120'][0]+fix['bf16_5120'][1]*own[r]/16+225*own[r]/own0[r]+35 for r in range(3)]
        if second:
            t=dict(main=max(xr[r]+sc[r]+law(own[r]) for r in range(3)),push=max(xr)+px(own,H),host=max(xr[r]+sc[r] for r in range(3))+1000)
            k=max(t,key=t.get);lim[k]=lim.get(k,0)+1;start=t[k]+60
        elif even: start=st-(px(own0,H)-px(own,H))-(law(448)-law(400))-max(xr)*(448/400-1)
        else: start=st
        peers=max(g)-c0-st-(law(N-304)-law(N-400) if even else 0)
        rd=[[(a,b) for n,x,y,a,b,_ in q['p'][r] if n=='reduce_dir'] for r in range(3)]
        mid=max(sum(b-a for a,b in v[:-3]) for v in rd);fin=max(sum(b-a for a,b in v[-3:]) for v in rd)
        waves=sum(n=='gather' for n,*_ in q['p'][0])
        body=(d1-c0)-(max(g)-c0)-mid-fin; k=800/896 if even else 1.
        if flush:
            early=0. if mid else fin*k*.30      # tokens without an expert in the last wave: (1-1376/7488)^6
            end=fin*k-early                     # what is sent earlier runs beside the next products
        else: end=(mid+fin)*k
        for n,v in(('A',A),('B',B),('start',start+peers),('routed',body),('end',end)):D[n]+=v
        tot+=A+B+start+peers+body+end
    return tot/1e3,{k:round(v/1e3) for k,v in D.items()},lim
base=sum(q['m'][-1][1] for q in L.values())/1e3
if __name__=='__main__':
    print('base %.0f ms'%base)
    for name,a in (('today, must equal base',(0,0,0,0)),('even rows',(1,0,0,0)),('x push in the second queue',(0,1,0,0)),('finished sums in the second queue',(0,0,0,1)),('even + x push',(1,1,0,0)),('even + x push + finished sums',(1,1,0,1)),('all, with the query push',(1,1,1,1)),('all, pushes at 75 % of the link',(1,1,1,1,.75))):
        t,d,l=model(*a);print('%-36s %5.0f ms %+5.0f %4.0f tok/s %s %s'%(name,t,t-base,1200e3/t,d,l))
