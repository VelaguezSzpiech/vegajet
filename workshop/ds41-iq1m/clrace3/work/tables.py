from pol import *
B,C=2.25,.12   # new body on the cards (v8ab1: wait 2.08-2.20 + enqueue 0.07, commit call 0.12)
one={100:V8[1],70:V8[1]*.7,61:V8[1]*.61,54:V8[1]*.54}
def tab(a,b): # row 1 at a percent, rows 2..6 at b percent
    return [0]+[V8[1]*a/100]+[v*b/100 for v in V8[2:]]
print('one-row %, more rows % | rule tok/s, tok/step, fresh/raw steps | always depth 1..5 (no skip)')
for a in (100,70,61,54):
    for b in (100,70,61,54):
        V=tab(a,b)
        if V[2]<V[1]: continue
        r=run(PROSE,V,B,C); st=r[2]
        fx=[]
        for d in range(1,6):
            tt=mm=0
            for n in PROSE:
                i=0;A_=len(T[n]['a'])
                while i<A_:
                    g=1
                    for j in range(d):
                        if not F[n,0][1][i][j]: break
                        g+=1
                    i+=g; tt+=g; mm+=B+C+V[d+1]
            fx.append(1000*tt/mm)
        print('%3d %3d  V1 %.1f V2 %.1f V6 %.1f | %6.1f  %.2f  %d/%d | plain %5.1f | %s'%(a,b,V[1],V[2],V[6],r[0],r[1],st['fresh'],st['raw'],1000/V[1],' '.join('%.1f'%x for x in fx)),flush=True)
