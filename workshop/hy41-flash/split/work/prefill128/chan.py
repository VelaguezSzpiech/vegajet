# chan.py   is the time above the simulator explained by the number of L2 channels (256 bytes each, 16) that the 64 lanes of one load or store reach?
import sys; sys.argv=['learn.py']; from learn import *
def ch(stride,n=64): return len({(i*stride//256)%16 for i in range(n)})
ST=lambda m:12288 if m=='rt' else (D[m][1]*17//16+63)//64*64
def parts(r):
    n=r['n']; N=r['N']; G=N//32; old=r['k'] in('today','stored only','no sums'); T=[]
    if n.startswith('router |'): T=[('rt',24),('rd',6),('sg',6),('su',6)]
    elif n.startswith('rd+'): T=[('rt',12),('rd',6),('sg',6),('su',6)] if '512' in n else [('rt',12),('rd',12),('sg',12),('su',12)] if 'lds' in n else [('rt',24),('rd',12),('sg',12),('su',12)]
    elif n.startswith('qa'): T=[('qa',6),('gate',6),('kv',24)] if old else [('qa',6),('gate',6),('kv',12)] if '512' in n else [('qa',12),('gate',12),('kv',12 if 'lds' in n else 24)]
    else: T=[({'o':'out','s':'sd','r':'rt','k':'kv'}[n[0]],r['K'])]
    pm=wm=0
    for m,K in T:
        rows,c=D[m]; mb=rows*N*K*4/1e6; w=rows*G*ST(m)/1e6
        if r['k'] in('today','new'): pm+=mb*(16/ch(K*128) if old else 1)
        if r['k']=='stored only': pm+=0.5*mb*16/ch(K*128)
        wm+=w*(16/ch(ST(m))-1)
    return pm,wm
print('channels reached: weights',{m:ch(ST(m)) for m in D},'| partials today by pieces',{K:ch(K*128) for K in (1,2,4,6,8,11,12,22,24)})
for r in R: r['P'],r['W']=parts(r)
A=np.array([[r['P'],r['W'],1] for r in R]); y=np.array([r['card']-r['sim'] for r in R]); w=1/np.array([r['card'] for r in R]); o=[]
for i in range(len(R)): j=[x for x in range(len(R)) if x!=i]; b=np.linalg.lstsq(A[j]*w[j,None],y[j]*w[j],rcond=None)[0]; o.append(A[i]@b-y[i])
b=np.linalg.lstsq(A*w[:,None],y*w,rcond=None)[0]; print('card = simulator + %.2f x MB partials x 16/channels + %.2f x MB weights x (16/channels - 1) + %.0f'%tuple(b),'| left-out mean error %.0f %%, simulator alone %.0f %%'%(100*np.mean(np.abs(np.array(o))*w),100*np.mean(np.abs(y)*w)))
for r,e in zip(R,A@b): print(f"{r['n']:52} card {r['card']:4.0f} simulator {r['sim']:4.0f} corrected {r['sim']+e:4.0f} ({100*((r['sim']+e)/r['card']-1):+3.0f} %)")
for t in ('today','new','local sums'): s=[(r,e) for r,e in zip(R,A@b) if r['k']==t]; print(t,'mean error corrected %.0f %%'%(100*np.mean([abs((r['sim']+e)/r['card']-1) for r,e in s])))
