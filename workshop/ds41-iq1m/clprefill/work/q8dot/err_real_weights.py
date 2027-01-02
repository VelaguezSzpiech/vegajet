import numpy as np
W='/srv/dev/projects/ds41-iq1m/dsdense/work/realw/'
def load(f,R,C):
    b=np.fromfile(W+f,np.uint8).reshape(R*(C//256),176)
    d=b[:,0:4].copy().view(np.float16).astype(np.float32); s=b[:,4:16].astype(np.uint32); qh=b[:,16:48]; qs=b[:,48:176]
    # scales: 6 bit packed as in ggml get_scale_min / q5_K: utmp decode
    u=b[:,4:16].copy().view(np.uint32); k1,k2,k3=0x3f3f3f3f,0x0f0f0f0f,0x03030303
    m1=((u[:,2]>>4)&k2)|(((u[:,1]>>6)&k3)<<4); s1=(u[:,1]&k2)|(((u[:,2])&k2)*0)  # placeholder, fixed below
    u0,u1,u2=u[:,0],u[:,1],u[:,2]
    a3=((u2>>4)&k2)|(((u1>>6)&k3)<<4); t=u1&k1; a1=(u2&k2)|(((u0>>6)&k3)<<4); a2=t; a0=u0&k1
    sc=np.stack([a0,a1],1).astype(np.uint32).view(np.uint8).reshape(-1,8); mn=np.stack([a2,a3],1).astype(np.uint32).view(np.uint8).reshape(-1,8)
    q=np.zeros((len(b),256),np.uint8)
    for j in range(8):
        base=qs[:,32*(j//2):32*(j//2)+32]; q[:,32*j:32*j+32]=((base>>(4*(j&1)))&15)|(((qh>>j)&1)<<4)
    S=d[:,0:1]*sc; M=d[:,1:2]*mn
    return q.reshape(R,C//32,32),S.reshape(R,C//32),M.reshape(R,C//32)
g=np.random.default_rng(1)
def x_of(kind,C,n=16):
    x=g.standard_normal((n,C)).astype(np.float32)
    if kind=='heavy': x*=np.exp(g.standard_normal((1,C))*.8).astype(np.float32)
    if kind=='outlier': x[:,g.choice(C,4,False)]*=60
    return x
for f,R,C in(('q_b_r0_raw.bin',12288,1280),('o_a_r2_raw.bin',3072,4096),('o_b_r2_raw.bin',5120,3072)):
    q,S,M=load(f,R,C); 
    w=(S[...,None]*q-M[...,None]); print(f,'weight rms %.4f max %.3f'%(np.sqrt((w**2).mean()),abs(w).max()))
    for kind in('normal','heavy','outlier'):
        x=x_of(kind,C); y=np.einsum('rbi,tbi->tr',w,x.reshape(len(x),-1,32),optimize=True).astype(np.float64)
        out=[]
        for grp in(32,256,C):
            xx=x.reshape(len(x),-1,grp); sc=abs(xx).max(-1,keepdims=True)/127; xq=(np.rint(xx/sc)*sc).reshape(len(x),-1,32)
            y2=np.einsum('rbi,tbi->tr',w,xq,optimize=True); out.append('%g: %.2e'%(grp,np.sqrt(((y2-y)**2).sum()/(y**2).sum())))
        print('  ',kind,'relL2 with one 8-bit scale per N inputs ->',', '.join(out))
