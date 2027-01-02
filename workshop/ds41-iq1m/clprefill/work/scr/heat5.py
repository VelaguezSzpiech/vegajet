# How many texts fit in a load: heat sink with 60 s, 43 C idle, 77 C under full load (cooling of hunt1, 30 min history); check: qual4, 21 arms, 3 s rest -> 61 C measured. Rest until 54 C. DERIVED
import math
TAU,LO,HI=60,43,77
def run(H,on,s): t=HI if on else LO; return t+(H-t)*math.exp(-s/TAU)
H=46;pk=0
for i in range(21): H=run(H,1,3.2);pk=max(pk,H);H=run(H,0,3.0)
print('check qual4: peak %.0f C (61 measured)'%pk)
def load(sec,n,nudges,H=46):
    t=0;texts=0;pk=0
    while 1:
        for a in [1.84,1.32]+[1.84]*nudges:
            r=.5
            while run(H,0,r)>54:r+=.5
            H=run(H,0,r);t+=r;on=a+.0125*n;H=run(H,1,on);pk=max(pk,H);t+=on+.4
            if t>sec:return texts,pk
        texts+=1
for name,sec in(('alone, 270 s less 85 s loading',185),('attached, 165 s',160)):
    for n in(64,80,96,128,160):
        print(name,'words',n,'| texts per load:',{m:load(sec,n,m)[0] for m in(1,2,3)},'peak mem %.0f'%load(sec,n,1)[1])
