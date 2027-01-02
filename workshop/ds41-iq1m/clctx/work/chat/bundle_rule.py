"""verdict.py POSITIONS.tsv  |  verdict.py rates
Reading rule for 1fe on the new texts (ced/in16), fixed on 2026-12-25 BEFORE any card had seen them. Version 2, also before any run: two loads with rest by
temperature hold about 14 to 16 texts with float, 1fe and ONE nudge and 80 following words (scr/heat5.py), not five arms with 160 words.
Changed against version 1: one nudge instead of three, 80 words, 1fe is compared with float itself (float is the true value; a single nudge adds only scatter),
any number of complete texts from 12 on, in the fixed order of qual5.sh, and a third outcome. The margins are the same.
A TEXT is the unit, because the words of one text share one state. One-sided 97.5 % bounds (t).
   L  loss change of 1fe against float: upper bound below 0.010 nats per word (half of the old limit of 0.02)
   K  KL of 1fe over the KL of the nudge, geometric mean over the texts: upper bound below 2
   TEXT  one text is worse by more than 0.02 AND significantly (t, scatter from the nudges, scaled by the root of the KL; Holm over the texts, 5 %)
 PASS: L and K hold, no text fails. FAIL: a text fails, or the LOWER bound of L is above 0.010 or that of K above 2. Else NOT DECIDED, which is no pass.
 No text is dropped, no other texts after a FAIL. After NOT DECIDED only the missing texts of the list may be added.
 The old limits of qual1.sh are printed beside it for 1fe and the nudge, unchanged. Which rule counts is the user's decision."""
import sys,math,random,statistics as st
from collections import defaultdict
ML,MK,SEEN=.010,math.log(2),{}
def tail(t,df):
    if t<0:return 1-tail(-t,df)
    c=math.exp(math.lgamma((df+1)/2)-math.lgamma(df/2))/math.sqrt(df*math.pi);a=math.atan(t/math.sqrt(df));n=300;h=(math.pi/2-a)/n   # x = sqrt(df) tan u
    return c*math.sqrt(df)*sum(math.cos(a+(i+.5)*h)**(df-1) for i in range(n))*h
def quant(df,p=.025):
    if (df,p) not in SEEN:
        a,b=0,50
        for _ in range(50):
            m=(a+b)/2;a,b=(m,b) if tail(m,df)>p else (a,m)
        SEEN[df,p]=a
    return SEEN[df,p]
def pval(t,df):
    if ('t',df) not in SEEN:SEEN['t',df]=[tail(i/20,df) for i in range(401)]
    if t<0:return 1-pval(-t,df)
    T=SEEN['t',df];i=min(int(t*20),399);w=min(t*20-i,1);return T[i]*(1-w)+T[i+1]*w
def rule(L,K,n):     # L[text]=[1fe, nudge...] loss change per word against float, K the same for the KL
    N=len(L);x=[l[0] for l in L];y=[math.log(k[0])-st.mean(map(math.log,k[1:])) for k in K];q=quant(N-1)
    b=lambda v,s:st.mean(v)+s*q*st.stdev(v)/N**.5
    d=[l[j]**2/(2*k[j]/n) for l,k in zip(L,K) for j in range(1,len(l))];s=math.sqrt(st.mean(d));p=[pval(x[i]/(s*math.sqrt(2*K[i][0]/n)),len(d)) for i in range(N)];bad=[]
    for r,i in enumerate(sorted(range(N),key=lambda i:p[i])):
        if p[i]>.05/(N-r):break
        if x[i]>.02:bad.append(i)
    out='FAIL' if bad or b(x,-1)>ML or b(y,-1)>MK else 'PASS' if b(x,1)<ML and b(y,1)<MK else 'NOT DECIDED'
    return out,b(x,1),b(y,1),bad,p,s
def rates():
    # KL per text log-normal around 0.0023 (nudge), 0.0029 (1fe); scatter of a text mean 1.4 x sqrt(2 KL / words), as in qual3 and qual4, with heavy tails (t, 5 degrees). An ASSUMPTION taken from 8 texts.
    rnd=random.Random(1);t5=lambda:rnd.gauss(0,1)/math.sqrt(sum(rnd.gauss(0,1)**2 for _ in range(5))/5)/math.sqrt(5/3);R=2000
    for N,n,m in((16,80,1),(14,80,1),(12,80,1),(16,160,3)):
        print('%d texts, %d words, %d nudge(s)'%(N,n,m))
        for name,ex,ratio in(('harmless: loss +0.001, KL x1.25',.001,1.25),('same as a nudge: 0, x1',0,1.),('at the loss margin: +0.010',.010,1.25),('at the KL margin: x2',.001,2.),('one text +0.06, rest harmless',.001,1.25),('clearly harmful: +0.025, x3',.025,3.)):
            c=defaultdict(int)
            for _ in range(R):
                L=[];K=[]
                for i in range(N):
                    b=.0023*math.exp(rnd.gauss(0,.8));k=[b*ratio*math.exp(rnd.gauss(0,.35))]+[b*math.exp(rnd.gauss(0,.35)) for _ in range(m)];l=[1.4*math.sqrt(2*q/n)*t5() for q in k];l[0]+=ex+(.06 if 'one text' in name and i==0 else 0);L.append(l);K.append(k)
                c[rule(L,K,n)[0]]+=1;c['old']+=max(l[0] for l in L)<=.02
            print('  %-34s PASS %4.1f %% | NOT DECIDED %4.1f %% | FAIL %4.1f %% || old limit +0.02 kept on all texts %4.1f %%'%(name,*(100*c[k]/R for k in('PASS','NOT DECIDED','FAIL','old'))))
def main():
    D=defaultdict(dict)
    for f in sys.argv[1:]:
        for q in open(f):
            v=q.rstrip('\n').split('\t')
            if len(v)==13 and v[0]=='P':D[v[1],v[3]][int(v[5])]=(float(v[6]),int(v[7]),float(v[8]),float(v[9]),v[10]!=v[11],float(v[12]))
    A=['1fe','10000'];most=max((len(p) for p in D.values()),default=0);X=[t for t in dict.fromkeys(t for t,_ in D) if all(len(D[t,a])==most for a in A)];n=most-1
    print('%d complete texts, %d following words each; incomplete and not counted: %s'%(len(X),n,sorted({t for t,_ in D}-set(X)) or 'none'))
    if len(X)<12 or n<64:sys.exit('NOT DECIDED: the rule needs at least 12 complete texts with 64 words')
    dl=lambda t,a:[p[3]-p[2] for p in D[t,a].values() if p[1]>=0];kl=lambda t,a:st.mean(p[0] for p in D[t,a].values())
    L=[[st.mean(dl(t,a)) for a in A] for t in X];K=[[max(kl(t,a),1e-9) for a in A] for t in X];out,a,c,bad,p,s=rule(L,K,n)
    for i,t in enumerate(X):
        d=sorted(dl(t,'1fe'),key=abs,reverse=True);print('%-14s loss 1fe %+.4f nudge %+.4f p %.3f | KL %.4f / %.4f | five largest words carry %+.4f of %+.4f'%(t,*L[i],p[i],*K[i],sum(d[:5])/n,L[i][0]))
    print('TOTAL L %+.4f, upper bound %+.4f (limit %.3f) | K x%.2f, upper bound x%.2f (limit x2) | failed texts %s | scatter %.2f | %s'%(st.mean(l[0] for l in L),a,ML,math.exp(st.mean(math.log(k[0]/k[1]) for k in K)),math.exp(c),[X[i] for i in bad] or 'none',s,out))
    for j,q in enumerate(A):
        P=[p for t in X for p in D[t,q].values()];print('old limits, %-6s changed first words %d of %d (1 %%), at margin >=0.5: %d, mean KL %.4f, worst text %.4f (0.005), largest %.3f (0.1), worst text loss %+.4f (0.02)'%(q,sum(p[4] for p in P),len(P),sum(p[4] and p[5]>=.5 for p in P),st.mean(p[0] for p in P),max(k[j] for k in K),max(p[0] for p in P),max(l[j] for l in L)))
if __name__=='__main__': rates() if sys.argv[1:]==['rates'] else main()
