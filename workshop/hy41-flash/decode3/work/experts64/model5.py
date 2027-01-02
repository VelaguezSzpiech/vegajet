# model5.py   round model fitted on every expert launch of trace64a (3896) AND the ten rows of wide64a (new form); causes switched off one after the other; idea A and pairs of classes.
import numpy as np,json,sys,re,heapq,collections
from scipy.optimize import least_squares
from trace5 import R,E,tiles,GF
O=json.load(open('ops.json')); BY=dict(iq4xs=136,iq3s=110,iq3xxs=98,iq2s=82,iq2xxs=66); CY=4/1725.; CL=(8,4,2,1); F=list(BY)
def cnt(d,f,t): o=O[f'{d}_{f}_{t}'] if f'{d}_{f}_{t}' in O else O[f'up_{f}_{t}']; return o['valu'],o['mac'],o.get('lds',0),o['smem']
# a wave alone on its vector unit: arithmetic A + waiting W; k waves: the unit is busy k*A, a wave never faster than A+W+memory
def par(x): return dict(cu=x[0],cd=x[1],a=x[2],p=x[3],w0=x[4],w1=x[5],bw=x[6],lds=x[7],fm=x[8])
def tm(q,d,f,t,k,un=1.):
    B=6 if d=='up' else 2; v,m,l,s=cnt(d,f,t); A=B*(v*un+m+l*q['lds'])*CY*q['a']; W=B*(q['w0']+q['w1']*t); M=256*B*BY[f]*60*k/(q['bw']*842e3)
    return ((A+W)**q['p']+(k*A)**q['p']+M**q['p'])**(1/q['p'])
def seq(q,d,f,t,g,un=1.):
    st=240 if d=='up' else 360; full,rest=divmod(g,st); h=lambda m:tm(q,d,f,t,max(1.,m/60),un) if m else 0.
    return full*h(st)+h(rest)
def launch(q,d,f,t,g,un=1.): return q['cu' if d=='up' else 'cd']+seq(q,d,f,t,g,un) if g else q['cu' if d=='up' else 'cd']
ROW=[]
for s in open('/srv/dev/projects/hy41-flash/decode3/work/cards/wide64a.log'):
    m=re.match(r'MEASURED layer\s+(\d+) (up|down)\s+(\w+)\s+forwards\s+([\d.]+) ->\s+([\d.]+).*?backwards\s+([\d.]+) ->\s+([\d.]+)',s)
    if m: ROW.append((int(m[1]),m[2],m[3],(float(m[5])+float(m[7]))/2))
PO=[p for p in sorted({k[0] for k in E}) if p<384]
def layer(q,d,l,p,un=1.):
    t=tiles(E[p,l]); fs=GF[l,d]; per=6 if d=='down' else 2 if len(fs)==2 else 4; return sum(launch(q,d,f,c,t[c]*per,un) for f in fs for c in CL)
def fit(rs,rows):
    def res(x):
        q=par(x); return np.array([(launch(q,r[2],r[3],r[4],r[6])-r[7])/np.sqrt(r[7]) for r in rs]+[(np.mean([layer(q,d,l,p) for p in PO])/y-1)*60 for l,d,f,y in rows])
    return par(least_squares(res,[12,8,1.15,3,.3,.1,.8,1.,1.],bounds=([0,0,1,1,0,0,.2,0,.9],[60,60,2,8,8,2,1.5,4,1.1])).x)
if __name__=='__main__':
    tr=[r for r in R if r[1]%3!=2][::4]; q=fit(tr,[]); te=[r for r in R if r[1]%3==2]; e=np.array([launch(q,r[2],r[3],r[4],r[6])/r[7]-1 for r in te]); print('two thirds of the layers fitted, the rest foretold: launch median error %.1f %%, sum %+.1f %%'%(np.median(abs(e))*100,100*(sum(launch(q,r[2],r[3],r[4],r[6]) for r in te)/sum(r[7] for r in te)-1)))
    print('  ten rows of wide64a foretold:',' '.join('%d%s %.2f'%(l,d[0],np.mean([layer(q,d,l,p) for p in PO])/y) for l,d,f,y in ROW))
    q=fit(R[::3],ROW); print({k:round(v,2) for k,v in q.items()}); np.save('q5.npy',np.array(list(q.values())))
    for d in ('up','down'):
        for t in CL: z=[r for r in R if r[2]==d and r[4]==t]; print('  %s T%d measured %.1f model %.1f us a token'%(d,t,sum(r[7] for r in z)/768,sum(launch(q,r[2],r[3],r[4],r[6]) for r in z)/768))
