"""clprose plan: acceptance x step cost -> tokens/s on the recorded draft of 16 captures. CPU only, exact replay of accepted tokens."""
import numpy as np,sys
z=np.load('cache/all16.npz'); T={}
for k in z.files:
    n,f=k.split('/'); T.setdefault(n,{})[f]=z[k]
PROSE=[f'prose{i}' for i in range(1,7)]; CODE=[f'code{i}' for i in range(1,7)]; THINK=[n for n in T if n.endswith('t')]
def acc(t): # accepted drafts per anchor (chain)
    truth=t['ids'][t['a'][:,None]+np.arange(1,6)]
    return np.cumprod(t['lin_id'][:,:,0]==truth,1).sum(1),truth
A={n:acc(t)[0] for n,t in T.items()}
def fixed(ac,k):
    i=s=0
    while i<len(ac): i+=1+min(k,ac[i]); s+=1
    return i,s
if __name__=='__main__':
    print('tokens per step at fixed depth k (rows k+1), sequential replay')
    for g,G in (('prose',PROSE),('code',CODE),('think',THINK)):
        r=[]
        for k in range(1,6):
            x=[fixed(A[n],k) for n in G]; r.append(sum(a for a,_ in x)/sum(b for _,b in x))
        print(g,[round(v,2) for v in r])
    print('per prose text at depth 5:',{n:round(np.divide(*fixed(A[n],5)),2) for n in PROSE+THINK})
    for g,G in (('prose',PROSE),('code',CODE)):
        ok=np.concatenate([(T[n]['lin_id'][:,:,0]==acc(T[n])[1]) for n in G]); pre=np.concatenate([np.ones((len(ok),1),bool),np.cumprod(ok,1).astype(bool)[:,:-1]],1)
        print(g,'hit rate of draft j given all before right:',[round(float(ok[:,j][pre[:,j]].mean()),3) for j in range(5)],'share of anchors that reach slot j:',[round(float(pre[:,j].mean()),3) for j in range(5)])
        a=np.concatenate([A[n] for n in G]); print('   accepted 0..5 share per anchor',[round(float((a==j).mean()),3) for j in range(6)])
        c=np.concatenate([T[n]['lin_conf'] for n in G]); 
        for j in (0,1,2,4):
            m=pre[:,j]; b=np.clip((c[m,j]*5).astype(int),0,4); print('   slot',j+1,'confidence bins said/hit/share',[(round(float(c[m,j][b==q].mean()),2),round(float(ok[m,j][b==q].mean()),2),round(float((b==q).mean()),2)) for q in range(5) if (b==q).any()])
        # AUC slot 1
        s=c[:,0];y=ok[:,0]; r=s.argsort().argsort(); n1=y.sum();n0=len(y)-n1; print('   AUC slot1 confidence',round(float((r[y].sum()-n1*(n1-1)/2)/(n1*n0)),3))
