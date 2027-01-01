"""Drain at the end of a launch on the simulator: time of n and of 2n token blocks; tail = 2 T(n) - T(2n)."""
import sys
sys.path.insert(0,'/srv/dev/projects/irongate/sim')
import card,isa
best={}
for l in open('joint23.tsv'):
    x=l.rstrip('\n').split('\t')
    if x[0]!='P' or len(x)<18:continue
    n=x[4].split('@')[0]
    if n.replace('vj_ds41_tile_','') not in('q5k_1280','q5k_3072','q5k_4096','q8_5120'):continue
    k=int(x[5])*int(x[6])*int(x[12])
    if k>best.get(n,(0,))[0]:best[n]=(k,x)
for n,(k,x) in sorted(best.items()):
    c=isa.Code('pre25/mod/'+n+'.hsaco');card.compile_code(c);T=[]
    for f in(1,2):
        r=card.launch(c,n,bytes.fromhex(x[17]),(int(x[5]),int(x[6])*f,int(x[12])),(int(x[7]),int(x[13]),int(x[14])),[],lds_extra=int(x[15]),threads=2,dry=True);T.append(r['us'])
    print(n,'T(n) %.0f T(2n) %.0f tail %.0f us per launch'%(T[0],T[1],2*T[0]-T[1]),flush=True)
