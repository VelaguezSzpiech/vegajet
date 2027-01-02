import sys; sys.argv=['sim.py','score3','w16','0','0','2']; src=open('sim.py').read(); exec(src)
E1=a[1].view('f4').reshape(G,nh,W*64,32); E2=b[1].view('f4').reshape(G,nh,W*64,32); M1=a[2].view('f4').reshape(G,nh,W,2,32); M2=b[2].view('f4').reshape(G,nh,W,2,32)
print('max abs e',np.abs(E1-E2).max()); print('m',M1[0,0,0,0,:20:3],M2[0,0,0,0,:20:3])
q=qh[0,0].astype('f8'); c=np.nan_to_num(cache.reshape(npos,576).astype('f8')); s=c[:32]@q/16; s=np.where(np.arange(32)[:,None]<=np.arange(32)[None],s,-1e30); print('ref',s.max(0)[:20:3])
