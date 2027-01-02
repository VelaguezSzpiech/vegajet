"""forecast.py: tile memory of the chat as expert slots past 16,384 words. Nothing built.
1 memory per card (addresses of the chat start on the mock device), 2 RAM waits of the combined run (MEASURED), arm of 36 slots against 188 (+437 MB), same text and steps, 3 the larger memory here with the real Cache (lent_sim), 4 p8 at the same point."""
import re, subprocess
from statistics import mean
P='/srv/dev/projects/ds41-iq1m/'; C=P+'clprefill/work/cards/comb'; F=4546560; S=2498560
priv=0x281c48e000-0x28007bc000; eng=0x2a6b200000-0x2a62880000; mail=0x2860c9b000-0x285c48e000
print(f'bytes per card: private {priv}, Engram matrices {eng}, mailbox {mail} (stays: shared memory of another kind); free under the 31.5 GiB limit 92393856, not touched')
full=28; a=(priv-full*F)//S; b=eng//S; small=a+b
print(f'slots cards 0 and 2: today 36 full of {F}; + {full} full + {a} of {S} in the private part (rest {priv-full*F-a*S}) + {b} in the Engram part (rest {eng-b*S}) = 64 full + {small} small; card 1: {(full+small)*F//2} bytes of {priv+eng}, all full ones; added {full*F+small*S} bytes, the combined run added {28*F+124*S}')
o=lambda f,n,k: [ [float(x) for x in l.split()] for l in re.findall(r'^ONE p12k/\d (.*)$',subprocess.run(['/srv/dev-bulk/builds/ds41-iq1m-clprefill/draft8/lent_sim','/srv/dev-bulk/builds/ds41-iq1m-clrace3/split/in.txt',str(f),str(S),str(n),str(k)],capture_output=True,text=True).stdout,re.M)]
v=o(64,124,36); w=o(64,small,36); m=lambda q,i: mean(x[i] for x in q)
print(f'SIMULATED at 1M, p12k, RAM experts per step: 36 slots {m(v,0):.1f}, 64+124 {m(v,2):.1f}, 64+{small} {m(w,2):.1f}; MB on the slowest link {m(v,1):.1f}, {m(v,3):.1f}, {m(w,3):.1f}')
more=(m(v,1)-m(w,3))/(m(v,1)-m(v,3))
P8={'12':[292,634,987,754,1047,1179],'256':[-78,1585,713,889,837,1166],'1m':[80,805,794,893,733,1031]}
R=re.compile(r'^SPEC STEP (\S+?)(?:-sametext)? \S+ s=\d+ rows=(\d) keep=(\d) wall=([\d.]+)ms .*? ram=(\d+) ram_wait=(\d+)us',re.M)
for k,n in (('12',12480),('256',262336),('1m',1047744)):
    A={}
    for f in 'ab':
        for x,r,q,t,c,u in R.findall(open(f'{C}{k}_{f}.log',errors='replace').read()): A.setdefault(x,[]).append((int(r),int(q),float(t)*1e3,int(c),int(u)))
    x,y=A['dspark-lazy-prune-s36'],A['dspark-lazy-prune-new-s188']; d=mean(q[4] for q in x)-mean(q[4] for q in y); p=mean(P8[k][q[0]-1] for q in x); st=mean(q[2] for q in x)
    rows={r:round(mean(q[4] for q in x if q[0]==r)-mean(q[4] for q in y if q[0]==r)) for r in range(1,7) if any(q[0]==r for q in x) and any(q[0]==r for q in y)}
    print(f'{n} words: step {st/1e3:.2f} ms, {len(x)}/{len(y)} steps, RAM experts {mean(q[3] for q in x):.1f} -> {mean(q[3] for q in y):.1f}, wait {mean(q[4] for q in x):.0f} -> {mean(q[4] for q in y):.0f}: saved {d:.0f} us MEASURED, by rows {rows}; after 0.641 {0.641*d:.0f}; p8 {p:.0f} us more (DERIVED); both {d+p:.0f}, after 0.641 {0.641*(d+p):.0f}; p8 pays back its 1.81 to 1.90 s after {1.9e6/p:.0f} steps')
print(f'1M with the larger memory: x{more:.2f} of the measured saving (SIMULATED link bytes), not claimed')
# Full slots a card has at a length: 36 + lent K/V (clrace3 NOTES: 226 at 64K, 183 at 256K, 133 at 512K, 36 at 1M). Link bytes from lent_sim, scaled so that 36 -> 64+124 is the MEASURED 3,517 us. This simulation was too LOW at 12K and 256K.
u=3517/(m(v,1)-m(v,3))
for t,n in (('256K',183),('512K',133),('640K',109),('768K',85),('896K',60),('1M',36)):
    q=o(28+n,small,n); g=u*(m(q,1)-m(q,3)); print(f'length {t}: {n} slots today, SIMULATED saving {g:.0f} us, after 0.641 {0.641*g:.0f}')
print('reading up to a length past 16,384 words, six words a step, 26.1 ms per word (time estimate of the chat program, six_seconds(); 22 to 26 MEASURED in chat2/chat3 with heat pauses): '+', '.join(f'{n//1024}K {(n-16384)*.02613/60:.0f} min' for n in (32768,65536,262144,524288,917504,1047552)))
