# r16.py   tiles of 8 at 128 / 256 rows: where the time goes, and pairs of them (tiles of 16, kernels v8_t16, bits of today). Model of r128.py. DERIVED
import io,contextlib,json
with contextlib.redirect_stdout(io.StringIO()): exec(open('r128.py').read().split('# robustness')[0])
O16=json.load(open('ops16.json')); E=M.E; KEEP=M.KEEP; ps=sorted({p for p,_ in E}); print('batches',ps)
SETS={128:[(p,) for p in ps],256:[(a,b) for a,b in zip(ps,ps[1:]) if b==a+128]}; print('256 rows from',SETS[256])
def cnt8(hs,keep):      # per expert: tiles of 8; totals of 4, 2, 1. keep: group A of all quarters behind each other, rest group B
    c=sum(hs)
    if not keep: r=c%8; return c//8+(r>4),int(((r>2)&(r<5)).sum()),int((r==2).sum()),int((r==1).sum())
    f=lambda q:np.where((q%8==1)|(q%8==2),q%8,0); w=sum(f(q) for q in hs); a=c-w; r=a%8; return a//8+(r>4),int(((r>0)&(r<5)).sum()),int((w>>1).sum()),int((w&1).sum())
def ops(d,f,T):
    if T==16: o=O16[f'{d}_{f}_16']; return 2*o['valu'],2*o['mac'],2*o.get('lds',0),o['size']
    o=O.get(f'{d}_{f}_{T}') or O[f'up_{f}_{T}']; return o['valu'],o['mac'],o.get('lds',0),o['size']
forms={(q[1],q[2],q[3]) for q in R}
for nm in ('bytes','lines'):
    fk=lambda f:LF[f] if nm=='lines' else 1.
    bb=by*(fl if nm=='lines' else 1)
    def pt(x): A=B*(v+m+l*x[2])*CY*x[0]; M_=256*B*bb*60/(x[1]*842e3); return x[3]+x[4]*sz/1000+x[5]*A+n*(A**8+M_**8)**.125,A,M_
    x=least_squares(lambda x:(pt(x)[0]-y)[tr]/np.sqrt(y[tr]),[1.1,.7,1.4,2,1,.5],bounds=([.5,.3,.3,0,0,0],[3,4,6,40,8,3])).x; t,A,M_=pt(x)
    print('=====',nm,'| parameters',np.round(x,2))
    s8=T==8; o1=(A**8+M_**8)**.125; ev=G/60
    P=dict(products=ev*B*256*8*CY,adds=ev*B*(m-2048)*CY,unpack=ev*B*v*CY,lookup=ev*B*l*x[2]*CY); P['issue losses']=ev*(A-B*(m+v+l*x[2])*CY); P['memory above arithmetic']=ev*(o1-A); P['unfilled rounds']=(n-ev)*o1; P['last wave']=x[5]*A; P['code, fixed']=x[3]+x[4]*sz/1000; P['error']=y-t
    print('tiles of 8: %.0f us a token ='%(y[s8].sum()/u),', '.join('%s %.0f'%(k,(np.asarray(z)[s8]).sum()/u) for k,z in P.items()),'| weight reads alone %.0f'%((ev*M_)[s8].sum()/u))
    def one(d,f,T,g_,mix=None):
        if not g_: return 0.,0.,0.
        b=6 if d=='up' else 2; q=ops(d,f,T); a=b*(q[0]+q[1]+q[2]*x[2])*CY*x[0]; tw=2 if T==16 and f!='iq4xs' and nm=='lines' else 1; mm=256*b*BY[f]*fk(f)*tw*60/(x[1]*842e3); o=(a**8+mm**8)**.125
        return x[3]+x[4]*q[3]/1000+x[5]*a+max(np.ceil(g_/60),1)*o, o, a
    for N in (128,256):
        base=sep=join=0.; best=0.; n8=n16=slots=ch=0; byf=collections.defaultdict(float); nl=0
        for S_ in SETS[N]:
            for (l_,d,f) in forms:
                hs=[h for p in S_ for h in E[p,l_]]; e8,n4,n2,n1=cnt8(hs,l_ in KEEP); per=6 if d=='down' else 2 if len(M.GF[l_,d])==2 else 4
                pairs=int((e8//2).sum()); odd=int((e8%2).sum()); t8=int(e8.sum())
                if d=='down': n8+=t8; n16+=pairs; nl+=1
                w_=1/(N*len(SETS[N])); r_=[one(d,f,q,k*per)[0] for q,k in ((4,n4),(2,n2),(1,n1))]; o8=one(d,f,8,t8*per)
                b_=o8[0]+sum(r_); s_=one(d,f,16,pairs*per)[0]+one(d,f,8,odd*per)[0]+sum(r_)
                # pairs and single tiles of 8 in one launch (code of both, halves as loops)
                if pairs:
                    o16=one(d,f,16,pairs*per); st_=240; load=np.zeros(st_); np.add.at(load,np.arange(pairs*per)%st_,o16[1]); np.add.at(load,(pairs*per+np.arange(odd*per))%st_,o8[1] if odd else 0); U=np.zeros(60); np.add.at(U,np.arange(st_)%60,load); j_=x[3]+x[4]*23+x[5]*o8[2]+U.max()+sum(r_)
                else: j_=b_
                base+=b_*w_; sep+=s_*w_; join+=j_*w_; byf[f]+=(b_-j_)*w_
        print('%d rows: experts %.0f us a token | tiles of 8 a layer %.0f, pairs %.0f (%.0f %% of the tiles of 8) | own launch for pairs saves %.0f, x0.85 = %.0f | pairs and singles in one launch %.0f, x0.85 = %.0f'%(N,base,n8/nl,n16/nl,200*n16/n8,base-sep,.85*(base-sep),base-join,.85*(base-join)),{k:round(z,1) for k,z in byf.items()})
