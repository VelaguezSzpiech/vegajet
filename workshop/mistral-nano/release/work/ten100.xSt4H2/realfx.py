from routes import *
q=list(parse('route.bin'))
with open('blk10.bin','wb') as f:
 for step,cut in [(49,10),(90,16),(90,20),(118,30),(38,10),(72,20),(113,30)]:
    w,ids,lg,z,zs=q[step]
    cut=min(w,cut);print(step,w,cut,end=' ')
    f.write(struct.pack('I',cut))
    assert np.isfinite(zs[:cut]).all() and np.isfinite(lg[:cut]).all()
    ids[10,:cut].tofile(f);z[:cut].tofile(f);zs[:cut].tofile(f)
    hist=np.bincount(ids[10,:cut].flatten());hist=hist[hist>0]
    print('distinct',len(hist),'items',sum((hist+3)//4),'items8',sum((hist+7)//8))
