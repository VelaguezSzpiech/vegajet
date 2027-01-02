# fit6.py   what is the fixed part of a launch? candidates: constant, code size (cold instructions), one block or one wave more (stragglers). Same round model, whole arrays at once. Held out: layers 2,5,8..
import numpy as np,json
from scipy.optimize import least_squares
from trace5 import R
O=json.load(open('ops.json')); BY=dict(iq4xs=136,iq3s=110,iq3xxs=98,iq2s=82,iq2xxs=66); CY=4/1725.
g=lambda r,k:(O.get(f'{r[2]}_{r[3]}_{r[4]}') or O[f'up_{r[3]}_{r[4]}']).get(k,0)
up=np.array([r[2]=='up' for r in R]); B=np.where(up,6,2); v,m,l,sz=[np.array([g(r,k) for r in R],float) for k in ('valu','mac','lds','size')]; T=np.array([r[4] for r in R]); G=np.array([r[6] for r in R]); y=np.array([r[7] for r in R]); lay=np.array([r[1] for r in R]); by=np.array([BY[r[3]] for r in R]); st=np.where(up,240,360)
def model(x,mask):
    a,bw,ld,w1,c0,cs,ct,cb=x; A1=(v+m+l*ld)*CY*a; A=B*A1; W=B*w1*T; Mu=256*B*by*60/(bw*842e3)
    f=lambda k:np.where(k>0,((A+W)**8+(np.maximum(k,1)*A)**8+(np.maximum(k,1)*Mu)**8)**.125,0)
    return c0+cs*sz/1000+ct*A+cb*A1+(G//st)*f(st/60)+f((G%st)/60)
def fit(mask):
    lo=np.zeros(8);hi=np.array([3,3,5,3,60,8,2,10.]);x0=np.array([1.2,.7,1,.1,5,.5,.1,.5]); hi2=np.where(mask,hi,1e-9); lo[:2]=.5; hi2[:2]=3; x0=np.minimum(x0,hi2/2) ; x0[:2]=[1.2,.7]
    tr=lay%3!=2; r=least_squares(lambda x:(model(x,mask)-y)[tr]/np.sqrt(y[tr]),x0,bounds=(lo,hi2)); e=(model(r.x,mask)-y)[~tr]; return r.x,np.sqrt(np.mean(e**2/y[~tr])),np.median(abs(e)/y[~tr])*100,r.x
if __name__=="__main__":
  for name,mask in (('constant only',[1,1,1,1,1,0,0,0]),('code size only',[1,1,1,1,0,1,0,0]),('one wave share only',[1,1,1,1,0,0,1,0]),('one block only',[1,1,1,1,0,0,0,1]),('constant + size',[1,1,1,1,1,1,0,0]),('constant + wave',[1,1,1,1,1,0,1,0]),('size + wave',[1,1,1,1,0,1,1,0]),('all',[1]*8)):
    x,e,med,_=fit(np.array(mask,bool)); print('%-20s held-out error %.3f median %.1f %% | arith x%.2f bytes %.0f GB/s lds %.2f wait %.2f const %.1f us, %.2f us/KB, %.2f waves, %.2f blocks'%(name,e,med,x[0],x[1]*842,*x[2:]))
