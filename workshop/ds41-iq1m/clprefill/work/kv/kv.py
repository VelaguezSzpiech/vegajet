import sys,glob
sys.path.insert(0,'/srv/dev/projects/irongate/sim')
import card,isa
best={}
for l in open('joint23.tsv'):
    x=l.rstrip('\n').split('\t')
    if x[0]!='P' or len(x)<18:continue
    n=x[4].split('@')[0]
    if n in('vj_ds41_tile_bf16_5120','vj_ds41_tile_q8_5120') and int(x[6])==28 and x[5] in('384','1792'):
        b=best.setdefault(n,[x,[]]);b[1].append((int(x[11])-int(x[10]))/25)
for n,(x,us) in best.items():
    us.sort();print(n,'card K=16 %.0f us'%us[len(us)//2])
    for f,k in[('pre25/mod/'+n+'.hsaco',16)]+[('kv/mod/%s_k%d.hsaco'%(n[13:],k),k) for k in(8,4,2)]:
        if not glob.glob(f):continue
        c=isa.Code(f);card.compile_code(c)
        r=card.launch(c,n,bytes.fromhex(x[17]),(int(x[5]),int(x[6])*16//k,1),(64,1,1),[],lds_extra=int(x[15]),threads=2,dry=True)
        print('   K=%d sim %.0f us, groups %d'%(k,r['us'],r['groups']),flush=True)
