# Thermal model of one card (heat sink slow, chip fast) with the reader's parts and the regulator of core/hy41_serve.hpp. Fitted roughly to live8/live9.
import sys
def run(ctrl, amb=40., Rs=47., taus=60., Rj=15., tauj=.05, T0=53., secs=900, power=1.0, n=10):
    dt=.004; Ts=T0; Tj=T0; t=0; part=.167/n; left=part; rest=0; seen=T0; nextlook=0; done=0; peak=0; hist=[]; st={}; late=[]
    while t<secs:
        on=left>0; P=power if on else .12
        Ts+=dt/taus*(amb+Rs*P-Ts); Tj+=dt/tauj*(Ts+Rj*P-Tj)
        if t>=nextlook: seen=round(Tj-.5); nextlook+=.2+.013*((int(t*7))%3)
        if on:
            left-=dt
            if left<=0: done+=1; rest=ctrl(st,seen,t)/1e3/n
        else:
            rest-=dt
        if left<=0 and rest<=0: left=part
        peak=max(peak,Tj); t+=dt
        if t>secs/2: late.append(Tj)
    return done/n*64/secs, peak, max(late)
def old(st,j,t): return max(0,20*(j-66)+100*max(0,j-72))
def reg(target,up,down,kick):
    def f(st,j,t):
        if not st: st.update(B=0.,h=[],last=t)
        if t-st['last']>=.2:
            st['last']=t; st['h']=(st['h']+[j])[-5:]; e=max(st['h'])-target; st['B']=min(900,max(0,st['B']+(up if e>0 else down)*e))
        return st['B']+kick*max(0,j-target-1)
    return f
print('live8: one break a batch       ','%4.0f tok/s peak %.1f late %.1f (measured 133, 78)'%run(old,n=1)); print('live9: old rule, ten breaks     ','%4.0f tok/s peak %.1f late %.1f (measured 230 for 60 s, then 81)'%run(old,n=10,secs=80))
for name,c in [(f'reg T{T} up{u} down{d} kick{k}',reg(T,u,d,k)) for T in (74,75,76) for u,d,k in ((2,.5,20),(4,1,40),(8,2,60))]:
    print(name.ljust(30),*('%4.0f tok/s peak %.1f late %.1f |'%run(c,**q) for q in ({},{'power':1.15},{'T0':62.},{'n':1})))
