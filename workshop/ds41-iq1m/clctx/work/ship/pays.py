# pays.py : from how many written words on does the rewriting pay? p8 alone, dmodel2/dmodel256 medians; steps of the draft loop: today's arm of prose1 (first place)
import re
P='/srv/dev/projects/ds41-iq1m/'
def T(f): t=open(P+f,errors='replace').read(); return {(int(m),int(p),int(a)):float(v) for m,p,a,v in re.findall(r'MEASURED ARM m=(\d+) pos=(\d+) arm=(\d+) .*?median=([\d.]+)',t)}
D=T('clprefill/work/cards/dmodel2.log'); E=T('clprefill/work/cards/dmodel256.log'); t=open(P+'clprefill/work/cards/prose1.log',errors='replace').read()
S=[int(x) for x in re.findall(r'SPEC STEP dspark-lazy-prune p12k_on@12480 s=\d+ rows=(\d)',t)]; W=191*len(re.findall(r'MEASURED SPEC dspark-lazy-prune p12k_on@12480',t)); print('steps by rows',{m:S.count(m) for m in range(1,7)},'words',W)
F=[(k,float(s)) for k,s in re.findall(r'DENSEFORM (\w+) parts=360, ends read back, ([\d.]+) s',t)]; to=[s for k,s in F if k=='p8']; back=[s for k,s in F if k=='normal']; print('to p8',to,'back',back)
a,b=sum(to)/len(to),sum(back)/len(back)
for p,X in((1200,D),(262064,E),(1047856,D)):
    g=sum(X[m,p,0]-X[m,p,1] for m in S)/W; one=X[1,p,0]-X[1,p,1]
    print(f'{p}: p8 saves {g:.3f} ms per word with drafts, {one:+.3f} plain | there and back {a+b:.2f} s pays from {1000*(a+b)/g:.0f} words; with a prepared p8 image in RAM {2*b:.2f} s from {2000*b/g:.0f}; once, not back: {1000*a/g:.0f} / {1000*b/g:.0f}')
