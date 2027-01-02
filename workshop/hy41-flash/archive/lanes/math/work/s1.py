import gg,numpy as np,re,collections
def H(c):
    p=c[c>0]/c.sum();return -(p*np.log2(p)).sum()
G=collections.OrderedDict()
for n,(d,t,o,b) in gg.T.items(): G.setdefault((re.sub(r'blk\.\d+','blk.N',n),t),[]).append(n)
print('Q8: class layers MB/all | H0(q) H(q|col) | mean max2 (2nd largest |q|) | width7 share of blocks | distinct scales, H(scale) | zero rows')
for (k,t),ns in G.items():
    tot=sum(gg.T[n][3] for n in ns)
    if tot<2e6: continue
    if t=='Q8_0':
        c=np.zeros(256);sc=collections.Counter();m2=[];hc=[];w7=0;nb=0;ds=[];hs=[];z=0
        for n in ns[::max(1,len(ns)//5)]:
            R=int(np.prod(gg.T[n][0][1:]));nr=min(R,256);st=max(1,R//4)
            Q=[];S=[]
            for r in range(0,R,st):
                if r+nr//4>R:break
                s,q=gg.q8(n,r,nr//4);Q.append(q);S.append(s)
            q=np.concatenate(Q);s=np.concatenate(S)
            c+=np.bincount(q.view(np.uint8).ravel(),minlength=256)
            a=np.sort(np.abs(q.astype(np.int16)),axis=2);m2.append(a[:,:,-2].mean());w7+=(a[:,:,-2]<64).sum();nb+=s.size
            z+=(a[:,:,-1]==0).sum()
            f=q.reshape(q.shape[0],-1).astype(np.float32);sd=f.std(0)+1e-3;hc.append(np.log2(np.maximum(sd*4.1327,1)).mean())
            u,cn=np.unique(s,return_counts=True);ds.append(len(u));hs.append(H(cn))
        print('%-36s %2d %7.0f | %.3f %.2f | %5.1f | %.4f | %s of %d, %.2f | zero blocks %d'%(k,len(ns),tot/1e6,H(c),np.mean(hc),np.mean(m2),w7/nb,int(np.mean(ds)),s.size,np.mean(hs),z),flush=True)
    elif t in('F32','BF16'):
        n=ns[len(ns)//2];R=int(np.prod(gg.T[n][0][1:]));nr=min(R,256);b=gg.rows(n,R//3 if R>nr*2 else 0,nr)
        if t=='F32':
            v=b.copy().view(np.uint32).ravel();lo=v&0xffff
            print('%-36s %2d %7.0f F32 low16==0: %.4f  low8==0 %.4f low13==0 %.4f'%(k,len(ns),tot/1e6,(lo==0).mean(),((v&255)==0).mean(),((v&0x1fff)==0).mean()),flush=True);h=v>>16
        else: h=b.copy().view(np.uint16).ravel().astype(np.uint32)
        e=(h>>7)&255;cn=np.bincount(e,minlength=256);print('   ',t,k,tot/1e6,'exponent H %.2f, mantissa H %.2f, top'%(H(cn),H(np.bincount(h&127,minlength=128))),[(int(i),round(cn[i]/cn.sum(),6)) for i in np.nonzero(cn)[0][::-1][:20]])
    else: print('%-36s %2d %7.0f %s (active x 16/512)'%(k,len(ns),tot/1e6,t))
