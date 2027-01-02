"""Largest traced launch of each dense and shared kernel on the simulator: python3 dense_rest.py joint23.tsv pre25/mod"""
import sys,struct,collections,glob
sys.path.insert(0,'/srv/dev/projects/irongate/sim')
import card,isa
best={}
for l in open(sys.argv[1]):
    x=l.rstrip('\n').split('\t')
    if x[0]!='P' or len(x)<18:continue
    n=x[4].split('@')[0];s=n.replace('vj_ds41_tile_','')
    if s not in('q5k_1280','q5k_2048','q5k_3072','q5k_4096'):continue
    k=(int(x[5])*int(x[6])*int(x[12]));b=best.setdefault(n,[0,None,[]])
    if k>b[0]:b[0]=k;b[1]=x;b[2]=[]
    if k==b[0]:b[2].append((int(x[11])-int(x[10]))/25)
for n,(k,x,us) in sorted(best.items()):
    f=[g for g in glob.glob(sys.argv[2]+'/*.hsaco') if g.endswith('/'+n+'.hsaco')]
    if not f: print(n,'no module');continue
    c=isa.Code(f[0]);card.compile_code(c);ka=bytes.fromhex(x[17])
    r=card.launch(c,n,ka,(int(x[5]),int(x[6]),int(x[12])),(int(x[7]),int(x[13]),int(x[14])),[],lds_extra=int(x[15]),threads=2,dry=True)
    d=card.DEFAULT;nr,nc=struct.unpack_from('<II',ka,24)
    mac=nr*nc*int(x[6])*16*int(x[12]) if 'k_' in n or 'q8' in n else 0
    us.sort();print(n.replace('vj_ds41_tile_',''),'card %.0f us (%d launches), sim %.0f'%(us[len(us)//2],len(us),r['us']),'mac %.3f G card %.2f T/s sim %.2f'%(mac/1e9,mac/us[len(us)//2]/1e6,mac/r['us']/1e6),{k:(round(v,1) if isinstance(v,float) else v) for k,v in r.items() if not hasattr(v,'__len__')},'fma lanes needed per valu lane %.3f'%(mac/64/r.get('valu',r['alu']) if mac else 0),flush=True)
print({k:v for k,v in card.DEFAULT.items()})
