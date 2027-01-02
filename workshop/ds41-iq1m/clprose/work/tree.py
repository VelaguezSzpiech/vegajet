"""Second guesses inside six rows: tokens per six-row step on the recorded draft (sequential replay, prose)."""
import numpy as np
from plan import T,PROSE,CODE,A
def truth(t): return t['ids'][t['a'][:,None]+np.arange(1,6)]
def walk(G,f):
    e=s=0
    for n in G:
        t=T[n]; tr=truth(t); i=0
        while i<len(tr): g=1+f(t,i,tr[i]); e+=g; s+=1; i+=g
    return e/s
def depth(paths,tr): return max([0]+[len(p) for p in paths if tuple(tr[:len(p)])==p])
def nodes(t,i):
    c=t['lin_conf'][i]; L=t['lin_id'][i]; e=lambda v,l:float(np.exp(v-l)); N={}
    q=1.;p=()
    for j in range(5): 
        # runner-up at this place: probability left over times its share of the rest
        p1=e(t['lin_val'][i,j,0],t['lin_lse'][i,j]); p2=e(t['lin_val'][i,j,1],t['lin_lse'][i,j]); sh=min(.9,p2/max(1e-6,1-p1))
        N[p+(int(L[j,1]),)]=q*(1-float(c[j]))*sh
        q*=float(c[j]); p+=(int(L[j,0]),); N[p]=q
    b=(int(t['r0_id'][i,1]),); qb=N[b]; d1=(b[0],int(t['br_d1_id'][i,0,0])); qb*=float(t['br_d1_conf'][i,0]); N[d1]=qb
    d2=d1+(int(t['br_d2_id'][i,0,0]),); qb*=float(t['br_d2_conf'][i,0]); N[d2]=qb
    a=(int(L[0,0]),int(L[1,1])); d=a+(int(t['f1_d2_id'][i,0]),); N[d]=N[a]*float(t['f1_d2_conf'][i])
    return N
def tree(k):
    def f(t,i,tr):
        N=nodes(t,i); ch=[]; 
        while len(ch)<k:
            c=[(v,p) for p,v in N.items() if p not in ch and (len(p)==1 or p[:-1] in ch)]
            if not c: break
            ch.append(max(c)[1])
        return depth(ch,tr)
    return f
chain=lambda k:(lambda t,i,tr:min(k,int(A_(t)[i])))
def A_(t): return np.cumprod(t['lin_id'][:,:,0]==truth(t),1).sum(1)
def alt(t,i,tr): L=t['lin_id'][i,:,0]; return depth([tuple(L[:j+1]) for j in range(4)]+[(int(t['r0_id'][i,1]),)],tr)
def best(t,i,tr): return depth(list(nodes(t,i)),tr)
for g,G in (('prose',PROSE),('code',CODE)):
    h2=np.mean(np.concatenate([(T[n]['r0_id'][:,1]==truth(T[n])[:,0]) for n in G])); 
    print(g,'second guess of slot 1 right %.3f'%h2,'| chain-5 %.3f  chain-4 + second first token %.3f  tree chosen by probability %.3f  all 14 nodes (no row limit) %.3f'%(walk(G,chain(5)),walk(G,alt),walk(G,tree(5)),walk(G,best)))
    print('   rows 2..6 chain',[round(walk(G,chain(k)),2) for k in range(1,6)],'tree',[round(walk(G,tree(k)),2) for k in range(1,6)])
