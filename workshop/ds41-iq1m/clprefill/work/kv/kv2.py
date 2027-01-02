"""q5k_4096 with 8 instead of 16 tokens per group on the traced launch"""
import sys
sys.path.insert(0,'/srv/dev/projects/irongate/sim')
import card,isa
n='vj_ds41_tile_q5k_4096'
for l in open('joint23.tsv'):
    x=l.rstrip('\n').split('\t')
    if x[0]=='P' and len(x)>=18 and x[4].split('@')[0]==n: break
print(n,'grid',x[5:8],'card %.0f us'%((int(x[11])-int(x[10]))/25))
for f,k in(('pre25/mod/'+n+'.hsaco',16),('kv/mod/q5k_4096_k8.hsaco',8)):
    c=isa.Code(f);card.compile_code(c)
    r=card.launch(c,n,bytes.fromhex(x[17]),(int(x[5]),int(x[6])*16//k,int(x[7])),(64,1,1),[],lds_extra=int(x[15]),threads=1,dry=True)
    print('   K=%d sim %.0f us, groups %d'%(k,r['us'],r['groups']),flush=True)
