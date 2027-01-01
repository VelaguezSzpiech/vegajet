"""forecast.py: expert slots in a chat near the longest context, numbers of 26 Dec afternoon. CPU only.
A more slots beside the booking of the chat; B tile memory lent past 16,384 words; A+B. Memory from the chat logs with p8, waits from the real prose runs (waits.py) and comb1m, slot counts with the real Cache (lent_sim)."""
import re,subprocess,glob
from pathlib import Path
P='/srv/dev/projects/ds41-iq1m/'; F,S=4546560,2498560; M=2<<20; LIM=33822867456; LEFT=64<<20; TILE=466427904; MAIL=75550720
beside=[];low=[]
for f in sorted(glob.glob(P+'main/work/cards/*.log')):
    t=open(f,errors='replace').read()
    if 'CHAT TABLE' not in t or 'VJ_IQ_DENSE_P8=1' not in t: continue
    b=[int(x) for x in re.findall(r'SPEC-MEMORY \S+ card \d: .*?beside it (\d+),',t)]; l=re.search(r'SPEC-MEMORY lowest: (\d+)',t)
    if b and l: beside+=[max(b)]; low+=[int(l[1])]; print(f'{Path(f).name}: beside the big block at most {max(b)}, lowest free {l[1]}')
others=max(beside)-TILE-MAIL; print(f'beside the block without the tile buffers, at most: {others} (index split inside); lowest free of all: {min(low)}')
OTHERS=130500000; RES=TILE+MAIL+OTHERS+LEFT+(16<<20); block=32780582912; new=(LIM-RES)//M*M; grow=new-block
print(f'A: reserve {RES} = tiles {TILE} + mailbox {MAIL} + others {OTHERS} + 64 MiB + 16 MiB; block {block} -> {new}, +{grow}; the runtime takes up to 33216790528; expected free {min(low)-grow}, limit {LEFT}')
X='/srv/dev-bulk/builds/ds41-iq1m-clprefill/draft8/lent_sim'; I='/srv/dev-bulk/builds/ds41-iq1m-clrace3/split/in.txt'; from statistics import mean
def sim(f,n):
    r=re.findall(r'^ONE (\S+) (\S+) (\S+) (\S+) (\S+)$',subprocess.run([X,I,str(f),str(S),str(n),'36'],capture_output=True,text=True).stdout,re.M)
    return [mean(float(x[i]) for x in r if x[0].startswith('p12k')) for i in (1,2,3,4)]
ref=sim(64,124); whole=ref[1]-ref[3]; chk=subprocess.run([X,I,'64',str(F),'0','36'],capture_output=True,text=True).stdout
c=[[float(x) for x in l.split()] for l in re.findall(r'^ONE p12k\S* (.*)$',chk,re.M)]; c=(mean(x[1] for x in c)-mean(x[3] for x in c))/whole
print(f'check of the simulation: 36 -> 64 full slots {c:.2f} of 36 -> 64+124; MEASURED 2.22 ms (slots1mb) of 3.52 (comb1m, same steps) = {2.22/3.517:.2f}')
best=None
for f in (36,40,44,48,52,56,64):
    n=(grow-4096-M-(f-36)*F)//S; q=sim(f,n); print(f'  A {f}+{n}: RAM experts {q[0]:.1f} -> {q[2]:.1f}, MB {q[1]:.1f} -> {q[3]:.1f}'); best=min(best or (9e9,),(q[3],f,n))
_,f,n=best; low_us,high_us=3517,4326 # comb1m same steps; mean of four real prose places, waits.py
def tell(name,f,n):
    q=sim(f,n); k=(q[1]-q[3])/whole; print(f'{name}: {f}+{n} slots, {k:.2f} of the saving of 64+124: {k*low_us:.0f} to {k*high_us:.0f} us per step, after 0.641 {k*low_us*.641:.0f} to {k*high_us*.641:.0f}'); return k
a=tell('A slots beside the booking',f,n); tn=(TILE-28*F)//S; b=tell('B tile memory alone',64,tn); d=tell('A+B',f+28,n+tn)
print(f'B more than A: {(b-a)*low_us:.0f} to {(b-a)*high_us:.0f} us, after 0.641 {(b-a)*low_us*.641:.0f} to {(b-a)*high_us*.641:.0f}; B on top of A: {(d-a)*low_us:.0f} to {(d-a)*high_us:.0f} us, after 0.641 {(d-a)*low_us*.641:.0f} to {(d-a)*high_us*.641:.0f}')
