#!/usr/bin/env python3
"""Synthetic CPU differential model. No HIP runtime or external data."""
import numpy as np

FLAG = 1 << 31
rng = np.random.default_rng(1175)
V16 = np.dtype('V16')


def choose_sk(n, k, m):
    groups = ((m + 31) // 32) * ((n + 31) // 32)
    tiles = (k + 63) // 64
    for s in (8, 6, 4, 3, 2):
        per = (tiles + s - 1) // s
        if groups < 256 and groups*s <= 384 and s*n <= 12288 and per >= 6 and per*(s-1) < tiles:
            return s
    return 1


def spans(k, tag):
    count = tag & ~FLAG
    blocks = k // 32
    per = ((blocks+1)//2 + count-1)//count
    z = [(2*i*per, min(blocks, 2*(i+1)*per)) for i in range(count)]
    assert all(lo < hi for lo, hi in z)
    assert [b for lo, hi in z for b in range(lo, hi)] == list(range(blocks))
    return z


def pack(q, d):
    # Independent reference transpose; pad the final N tile with poison.
    n, k = q.shape
    pad = (-n) % 32
    q = np.pad(q, ((0,pad),(0,0)), constant_values=-128)
    d = np.pad(d, ((0,pad),(0,0)), constant_values=np.nan)
    return (q.reshape(-1,32,k//16,16).transpose(0,2,1,3).flatten(),
            d.reshape(-1,32,k//32).transpose(0,2,1).flatten())


def launches(k, tag):
    # Each row of the address arrays below corresponds to one BK64 issue,
    # including the final BK32 if present. No prefetch across a split.
    return [(b, min(2,hi-b)) for lo,hi in spans(k,tag) for b in range(lo,hi,2)]


def read_w(q, d, n, k, tag):
    packed = bool(tag & FLAG)
    step, ds = (1024,64) if packed else (32,2)
    jobs = launches(k,tag)
    b, cnt = np.array(jobs).T[:,:,None]
    t = np.arange(128)[None,:]
    r, c = t//4, t%4
    s = t[:,:64]
    qw = k if not packed else 16
    dw = k//16 if not packed else 2
    out = np.empty((n,k),np.int8)
    scales = np.empty((n,k//32),np.float16)
    for n0 in range(0,n,32):
        rows = min(32,n-n0)
        qmask = (r < rows) & (c < 2*cnt)
        dmask = (s//2 < rows) & (s%2 < cnt)
        qa = (n0*k + r*qw + c*(step//2) + b*step)[qmask]
        da = (n0*(k//16) + s//2*dw + (s%2)*ds + b*ds)[dmask]
        assert np.all(qa%16 == 0) and np.all(da%2 == 0)
        assert qa.min() >= 0 and qa.max()+16 <= q.size and da.min() >= 0 and da.max()+2 <= d.nbytes
        # Store to logical LDS (stride padding is not read). Even wd lanes
        # alone write the tail; the two columns of the tail are q lanes 0,1.
        qr = np.broadcast_to(r,qmask.shape)[qmask]
        dr = np.broadcast_to(s//2,dmask.shape)[dmask]
        out.view(V16)[n0+qr,(2*b+c)[qmask]] = q.view(V16)[qa//16]
        scales[n0+dr,(b+s%2)[dmask]] = d[da//2]
        assert len(qa)*16 == rows*k and len(da) == rows*k//32
    return out, scales


def read_x(x, xs, m, k, tag):
    # Check all M masks, including the last partial half wave and x_ld > K.
    ld = x.shape[1]
    b,cnt = np.array(launches(k,tag)).T[:,:,None]
    t = np.arange(128)[None,:]
    r,c = t//4,t%4
    mask = (r < m) & (c < 2*cnt)
    a = (r*ld + c*16 + b*32)[mask]
    q = np.zeros((32,k),np.int8)
    q.view(V16)[np.broadcast_to(r,mask.shape)[mask], (2*b+c)[mask]] = x.ravel().view(V16)[a//16]
    xd = np.zeros((32,k//32),np.float32)
    # Wave 1, lanes 0..31: one or two consecutive FP32 scales.
    r = np.arange(64,96)[None,:]-64
    for i in range(2):
        ok = (r < m) & (i < cnt)
        addr = (r*(ld//32)*4 + b*4 + i*4)[ok]
        xd[np.broadcast_to(r,ok.shape)[ok],np.broadcast_to(b+i,ok.shape)[ok]] = xs.ravel()[addr//4]
    assert not np.any(q[m:]) and not np.any(xd[m:])
    assert np.array_equal(q[:m],x[:m,:k]) and np.array_equal(xd[:m],xs[:m,:k//32])
    return q,xd


def product(q,d,x,xd,intervals):
    # Exact signed dot; products and the aligned sum fit binary64 for these
    # dyadic inputs (<= 11+11+20+7 bits). One FP32 rounding per fmaf.
    q = q.reshape(len(q),-1,32).astype(np.int32)
    x = x.reshape(len(x),-1,32).astype(np.int32)
    dots = np.einsum('mbi,nbi->bmn', x, q, optimize=False)
    parts = []
    for lo,hi in intervals:
        a = np.zeros((len(x),len(q)),np.float32)
        for b in range(lo,hi):
            sc = xd[:,b,None] * d[None,:,b].astype(np.float32)
            a = (sc.astype(np.float64)*dots[b]+a).astype(np.float32)
        parts.append(a)
    y = np.zeros_like(parts[0])
    for a in parts:
        y += a
    return np.stack(parts), y


def check_stores(n, m, sk, epi, y_ld):
    # Reconstruct the microtile write grid and all output strides. A split
    # writes dense FP32 planes, never a flagged count or the fused y_ld.
    t = np.arange(128)
    tok = t[:,None,None]//8 + np.array([0,16])[None,:,None]
    col = t[:,None,None]%8 + np.arange(4)[None,None,:]*8
    row, lane = np.broadcast_arrays(tok,col)
    ij = np.sort((row*32 + lane).ravel())
    assert np.array_equal(ij,np.arange(1024))
    assert max(n,m,y_ld)<2**24
    for n0 in {0, (n-1)//32*32}:
        width = min(n-n0,32)
        live = (row<m)&(lane<width)
        i,j = row[live],lane[live]
        if sk>1 or not epi:
            ld = n if sk>1 else y_ld
            off = i*ld+n0+j
            expect = np.arange(m)[:,None]*ld+n0+np.arange(width)
            assert np.array_equal(np.sort(off),expect.ravel())
            if sk>1:
                assert (sk-1)*m*n+off.max() < sk*m*n
        if epi:
            assert y_ld%32==0 and n0+32<=y_ld
            # Both direct and sk_reduce epilogues fill a whole Q8 block.
            qoff = np.arange(m)[:,None]*y_ld+n0+np.arange(0,32,4)
            soff = np.arange(m)*(y_ld//32)+n0//32
            assert qoff.max()+4<=m*y_ld and soff.max()<m*(y_ld//32)
            assert np.array_equal(qoff[:,0],soff*32)


def epilogue(y,epi):
    if not epi:
        return y.tobytes()
    v = np.pad(y, ((0,0),(0,(-y.shape[1])%32)))
    if epi == 1:
        v = (16*np.tanh(np.maximum(v,0)/16))**2
    else:
        v = v.reshape(len(v),-1,8)[:,:,[0,2,4,6,1,3,5,7]].reshape(v.shape)
    v = v.reshape(len(v),-1,32)
    mx = np.max(np.abs(v),axis=-1,keepdims=True)
    inv = np.divide(np.float32(127),mx,out=np.zeros_like(mx),where=mx!=0)
    return np.rint(v*inv).astype(np.int8).tobytes(), (mx*np.float32(1/127)).tobytes()


def test(name, rows, cols, epi=0, forced=None, extra=0):
    n, k = sum(rows),sum(cols)
    sk = forced or choose_sk(n,k,30)
    q = rng.integers(-128,128,(n,k),dtype=np.int8)
    d = (rng.integers(-1024,1025,(n,k//32))/131072).astype(np.float16)
    # Row concatenations must be contiguous N32 tiles. Column concatenations
    # belong inside each N tile, including the 1376 + 256 boundary.
    pq,pd = pack(q,d)
    if len(rows)>1:
        chunks = [pack(q[i:i+h],d[i:i+h]) for i,h in zip(np.cumsum((0,)+rows),rows)]
        for arr, splits in zip((pq,pd),zip(*chunks)):
            assert np.array_equal(arr,np.concatenate(splits))
    if len(cols)>1:
        chunks = [pack(q[:,i:i+h],d[:,i//32:(i+h)//32]) for i,h in zip(np.cumsum((0,)+cols),cols)]
        for arr, splits in zip((pq,pd),zip(*chunks)):
            assert np.array_equal(arr,np.concatenate([a.reshape(n//32,-1) for a in splits],axis=1).ravel())
    x = rng.integers(-128,128,(32,k+32),dtype=np.int8)
    xs = (rng.integers(1,2048,(32,k//32+1))/262144).astype(np.float32)
    # Every byte and half on both paths; arithmetic sample whole tiles at
    # both ends and on each side of every row-concatenation boundary.
    bounds = np.cumsum((0,)+rows)
    sel = np.unique(np.concatenate([np.arange(max(0,(i-1)//32*32),min(n,i+32)) for i in bounds]))
    intervals = spans(k,sk)
    for m in range(5,33):
        check_stores(n,m,sk,epi,((n+31)//32)*32+extra)
    ref, y = product(q[sel],d[sel],x[:,:k],xs[:,:k//32],intervals)
    for tag,w,wd in [(sk|FLAG,pq,pd),(sk,q.ravel(),d.ravel())]:
        got,gd = read_w(w,wd,n,k,tag)
        assert np.array_equal(q,got) and np.array_equal(d.view('u2'),gd.view('u2'))
        for m in range(5,33):
            assert forced or choose_sk(n,k,m) == sk
            xx,dd = read_x(x,xs,m,k,tag)
        # M only predicates X rows and writes. The valid rows are the
        # corresponding prefix of the M=32 product for identical inputs.
        p,z = product(got[sel],gd[sel],xx,dd,spans(k,tag))
        assert p.tobytes()==ref.tobytes()
        for m in range(5,33):
            assert epilogue(z[:m],epi) == epilogue(y[:m],epi)
    print(f'PASS {name:15s} N={n:4} K={k:4} sk={sk} epi={epi} sampled_N={len(sel)}')


if __name__ == '__main__':
    test('GDP qkvo',(1024,3072,1536,512),(3072,))
    test('GDP o',(3072,),(512,))
    for h in (5,6):
        test('DSA qkvik',(h*256,256,256,128),(3072,))
        test('DSA o',(3072,),(h*256,))
    test('index Q',(512,),(3072,))
    test('latent down',(768,),(3072,),2)
    test('latent fp32',(768,),(3072,))
    test('dense up',(4096,),(3072,),1)
    test('dense down',(3072,),(4096,))
    for h in (1344,1376):
        test('shared up',(h,),(3072,),1,extra=256)
        test('down_lat',(3072,),(h,256))
    test('odd K no split',(3072,),(1376,),forced=1)
    test('odd K split',(3072,),(1376,),forced=3)
    test('tail only',(1,),(32,))
    test('partial N',(49,),(96,),2)
    test('split tail only',(63,),(160,),1,3)
    test('direct splitQ8',(768,),(3072,),2,1)
    test('direct crelu2',(1376,),(3072,),1,1,extra=256)
    print('PASS M=5..32, both layouts, all projection families')
