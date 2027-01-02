#!/usr/bin/env python3
"""Expert adapter for the common, frozen v2 scorer; real eng24 modules and trace8 inputs."""
from meter import (B,D,cache,prefix,card,isa,np,struct,pairs,guargs,ka,ranges,ids_for,zero,measured,normalize)
from pathlib import Path
import hashlib,sys,os,json
sys.path.insert(0,str(Path('../src/tools').resolve()))
import hy41_score_v2 as v2
from hy41_work_score import compare,service
M=B/'draft2/eng24/mod'
SCORER=hashlib.sha256(b''.join(Path(v2.__file__).with_name(k+'.py').read_bytes() for k in ('hy41_work_score','hy41_score_v2'))).hexdigest()[:16]
root=D/'pairs8'/prefix/SCORER
root.mkdir(parents=True,exist_ok=True)

def module(arm,gu,fmt):
    if gu:
        name='vj_hy41_gu_s64_sl_'+fmt
        if arm=='role6':
            name='vj_hy41_gu_s64_sl_role6_'+fmt
            return D/'role6/mod'/(name+'.hsaco'),name,384
        if arm in ('g2','g3','g6'):
            return D/arm/(name+'.hsaco'),name,128*int(arm[1])
        if fmt=='22_18' or arm=='eng19':return M/(name+'.hsaco'),name,128
        alias='_v53' if fmt in ('18','21') else '_v52'
        return M/(name.replace('hy41_',f'hy41{alias}_')+'.hsaco'),name+alias,128
    tag='384' if arm=='downsl384' else ''
    name=f'vj_hy41_down_sl{tag}_{fmt}'
    return M/(name+'.hsaco'),name,256 if tag else 128


def evaluate(l,c,gu,desc,r):
    path,name,wg=desc
    args=guargs[c,l][1] if gu else ka[c,l]
    ids=ids_for(l);assert np.array_equal(ids,r['ids'])
    if gu:
        w,i,u,p,_,s,stride,clamp,_,_,_,_,wt,qa=struct.unpack('<6QIf4I2Q',args)
        rng=np.random.default_rng(l+174);x=rng.standard_normal(1536).astype('f4')*.25;route=rng.uniform(.05,.4,16).astype('f4')
        z=zero(36864);sync=zero(1024)
        mem=[(i,ids.view('u1')),(u,x.view('u1')),(wt,route.view('u1')),(p,zero(393216)),(s,sync),(qa,z)]
    else:
        w,i,_,qa,p,s,out,stride,abi=struct.unpack('<7Q2I',args)
        z=np.full(6144,255,'u1');sync=zero(1536)
        mem=[(i,ids.view('u1')),(qa,r['q'].copy()),(p,zero(196608)),(s,sync),(out,z)]
    typ='gu' if gu else 'down'; data=np.load(cache/f'{prefix}.{l}.{c}.{typ}.npy',mmap_mode='r');assert data.shape==(16,stride)
    mem.extend((w+int(e)*stride,data[j]) for j,e in enumerate(ids))
    expect=r['q' if gu else 'o']
    digest=hashlib.sha256(path.read_bytes()+args+struct.pack('<I',wg)+expect.tobytes())
    for a,b in mem:
        assert any(lo<=a and a+b.nbytes<=lo+size for lo,size in ranges[c])
        digest.update(struct.pack('<Q',a));digest.update(b)
    dst=root/(digest.hexdigest()+'.json')
    if dst.exists():
        rec=json.loads(dst.read_text());assert rec['version']==card.VERSION and rec['name']==name
        return rec
    if os.getenv('CACHE_ONLY'):raise RuntimeError('missing v2 record: '+name)
    code=isa.Code(str(path));assert set(code.kd)=={name}
    f=v2.launch(code,name,args,(98304,1,1),(wg,1,1),mem,threads=1,par={'dram':520.},dry=False)
    assert not card.soft.last[0] and not f.get('warnings') and f['at_once']>=1
    assert not sync.any() and np.array_equal(z,expect),(l,c,name,'bits differ')
    rec=f['v2'];assert rec['version']==card.VERSION
    tmp=dst.with_suffix('.tmp');tmp.write_text(json.dumps(rec,allow_nan=False,default=int));tmp.replace(dst)
    return rec


def score(arm):
    test,_,only=arm.partition('/')
    assert test in ('eng19','eng24','role6','downsl384','g2','g3','g6')
    assert not only or only in ('16','22','22_18','18','21','23')
    base='eng19' if test=='eng19' else 'eng24';target='eng24' if test=='eng19' else test
    assert test!='eng19' or not only
    print('SIMULATED',card.VERSION,SCORER,base,'->',arm,file=sys.stderr,flush=True)
    totals=np.zeros((3,3));changes=0
    for l,g,u,d,k in pairs:
        for c in (1,0,2):
            with np.load(cache/f'{prefix}.{l}.{c}.npz') as r:
                for gu,fmt in [(True,str(g) if g==u else f'{g}_{u}'),(False,str(d))]:
                    before=module(base,gu,fmt);after=module(target if not only or only==fmt else base,gu,fmt)
                    x=evaluate(l,c,gu,before,r);y=x if before==after else evaluate(l,c,gu,after,r)
                    changes+=int(x is not y)
                    a,b=compare([x],[y]);raw=y['times']['stock']
                    totals[c]+=k*np.array([normalize(t,c) for t in (a,b,raw)])
                    print(l,c,fmt,k,x['name'],y['name'],a,b,raw,service(x),service(y),'equal',file=sys.stderr,flush=True)
    if arm!='eng24':assert changes>0
    print('ranks base v2 raw',totals,'max',totals.max(0),'changed',changes,file=sys.stderr)
    if test=='eng19':
        error=abs(max(totals[:,0])/max(measured)-1);gain=max(totals[:,0])-max(totals[:,1])
        print('trace8 calibration',error,'v53 gain',gain,file=sys.stderr)
        if error>.05 or not 8<=gain<=18:raise ValueError('calibration outside CLIMB bounds')
    return max(totals[:,1])

if __name__=='__main__':print('%.3f'%score(sys.argv[1]))
