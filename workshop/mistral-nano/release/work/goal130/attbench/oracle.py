"""Independently unpack every recorded query, selected key and value on CPU."""
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
for rank in (0,1):
    raw=(root/f'merit/att{rank}.bin').read_bytes()
    h=np.frombuffer(raw,'<u4',44)
    assert tuple(h[:3])==(30,10,250880) and h[43]==6-rank
    nh=int(h[43]); pos=176
    def take(fmt,shape):
        global pos
        view=np.frombuffer(raw,fmt,int(np.prod(shape)),pos).reshape(shape)
        pos+=view.nbytes
        return view
    q=take('u1',(30,nh,264))
    sel=take('<u4',(30,16,128))
    part=take('<f4',(30,16,nh,256))
    stat=take('<f4',(30,16,nh,2))
    n=int(take('<u4',(1,))[0])
    rows=take(np.dtype([('id','<u4'),('kv','u1',400)]),(n,))
    assert pos==len(raw)
    lane=h[3:33]>>20
    physical=sel+lane[:,None,None]*250880
    assert np.array_equal(np.unique(physical),rows['id'])
    assert np.all(sel<=(h[3:33]&((1<<20)-1))[:,None,None])
    idx=np.searchsorted(rows['id'],physical)
    errors=[[],[],[]]
    rel2=[0.,0.]
    for t in range(30):
        kv=rows['kv'][idx[t]]
        k=kv[..., :256].view('i1').astype('f8').reshape(16,128,2,128)
        k*=kv[...,384:392].copy().view('<f4')[...,None]
        query=q[t,:,:256].view('i1').astype('f8').reshape(nh,2,128)
        query*=q[t,:,256:].copy().view('<f4')[...,None]
        val=kv[...,256:384]
        expanded=np.stack([val&15,val>>4],axis=-1).reshape(16,128,2,128).astype('i1')
        v=((expanded^8)-8).astype('f8')
        v*=kv[...,392:].copy().view('<f4')[...,None]
        score=query.reshape(nh,256) @ k.reshape(16,128,256).swapaxes(1,2) / 16
        mx=score.max(axis=-1)
        prob=np.exp(score-mx[...,None])
        partial=prob @ v.reshape(16,128,256)
        for out,expect,bucket in zip((mx,prob.sum(axis=-1),partial),(stat[t,...,0],stat[t,...,1],part[t]),errors):
            assert np.all(np.isfinite(expect)) and np.all(np.isfinite(out))
            bucket.append(np.max(np.abs(out-expect)))
        rel2[0]+=np.square(partial-part[t]).sum()
        rel2[1]+=np.square(partial).sum()
    print('rank',rank,'unique',n,'partials',part.size,'stats',stat.size,'max_abs_errors',*[float(max(v)) for v in errors],'relative_L2',float(np.sqrt(rel2[0]/rel2[1])))

