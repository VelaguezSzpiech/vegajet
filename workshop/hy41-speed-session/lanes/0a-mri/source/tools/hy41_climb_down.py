#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Down verification at actual rank-zero list addresses, real weights/routes, seeded split operands."""
import os, struct, subprocess, sys, json
from pathlib import Path
import numpy as np
import hy41_down_sim as sim
import card, isa
root = Path(os.environ['HY_BUILDS'])
out = root/'astra3'
arm = sys.argv[1]
mod = root/'split9/engg/mod'
order = os.environ.get('ROW_ORDER','0123')
assert sorted(order)==list('0123')
suffix = '' if order=='0123' else '-'+order
ref = out/('base'+suffix)
folder = out/(arm+suffix)
folder.mkdir(exist_ok=True)
print(card.version(), arm, flush=True)

def rtz(a):
    h = a.astype('f2')
    return h.view('u2') - (abs(h.astype('f4')) > abs(a)).astype('u2')

def fixture(layer, fmt):
    with (root/f'ffn/rows/down{layer}.bin').open('rb') as f:
        magic, l, bb, n = struct.unpack('<4sIII', f.read(16))
        assert magic == b'ROWS' and layer == l
        names = [struct.unpack('<16sQ', f.read(24)) for i in range(n)]
        data = {s.rstrip(b'\0'):f.read(size) for s,size in names}
    experts = np.frombuffer(data[b'experts'],'u4')
    raw = data[b'raw']
    w = subprocess.check_output([out/'pack',str(fmt)],input=raw)
    assert len(w) == len(raw) == len(experts)*1536*2*bb
    ids = np.frombuffer(data[b'ids'],'u4').reshape(4,16)
    assert np.array_equal(experts[np.searchsorted(experts,ids)],ids)
    rng = np.random.default_rng(layer)
    a = rng.normal(size=(64,32,16)).astype('f4') * np.exp(rng.normal(-2,1.5,(64,1,1))).astype('f4')
    up = np.max(abs(a),axis=2) < .5
    b = np.packbits(up,axis=1,bitorder='little')
    a *= np.where(up,65536.,1.)[:,:,None]
    hi = rtz(a)
    x = np.concatenate([hi,rtz((a-hi.view('f2').astype('f4'))*1024)],axis=2)
    rows = list(map(int,order))
    return (np.frombuffer(w,'u1').copy(), ids[rows], experts,
            x.reshape(4,-1)[rows].view('u1').ravel(), b.reshape(4,-1)[rows].ravel())

def test(layer,fmt,k,fixture):
    w, ids, experts, x, b = fixture
    with (root/f'split9/krow/e{k}.txt').open() as f:
        p = next(p for s in f if (p:=s.split())[2]==str(layer) and 'down_rows' in p[3])
    name = p[3]
    args = bytes.fromhex(p[8]); *addr,stride,step,rows,abi = struct.unpack('<7Q4I',args)
    assert rows == k and len(w)==stride*len(experts) and abi==0x44524f57
    # Keep physical expert offsets of the engine, commit only selected pages.
    weights = np.zeros(512*stride,'u1')
    weights.reshape(512,stride)[experts] = w.reshape(-1,stride)
    lst, counts = sim.dr_list(ids,k)
    done = np.zeros(24,'u4'); y = np.full((k,step),0xffee1234,'u4')
    part = np.zeros(24*64*4*256,'u1')
    mem = list(zip(addr,[weights,lst.view('u1'),x,b,part,done.view('u1'),y.view('u1').ravel()]))
    m = out/arm/(name+'.hsaco')
    if arm=='base': m = mod/m.name
    if arm=='va3t2':
        assert fmt==23
        name+='_va3t2'
        m=out/arm/'mod/vj_hy41_va3t2_down_rows_iq4xs_p.hsaco'
    r = card.launch(isa.Code(str(m)),name,args,(60*1024,1,1),(1024,1,1),mem,dry=False,threads=2,par={'dram':520.})
    assert not card.soft.last[0] and not r.get('warnings')
    assert not done.any() and (y[:,1536:]==0xffee1234).all()
    v = y[:,:1536].view('f4'); assert np.isfinite(v).all() and (v!=0).any()
    file = f'{fmt}_{k}.bin'; v.tofile(folder/file)
    assert (folder/file).read_bytes()==(ref/file).read_bytes(), 'differ'
    print(fmt,k,counts,round(r['us'],3),r['dram_b'],r['l2_b'],'equal',flush=True)
    return r['us']

scores = {} if arm=='base' else json.loads((ref/'us.json').read_text())
for fmt,layer in [(23,24),(21,12),(18,5)]:
    if arm!='base' and str(fmt) not in sys.argv[2:]: continue
    data = fixture(layer,fmt)
    scores[str(fmt)] = [test(layer,fmt,k,data) for k in (2,3,4)]
(folder/'us.json').write_text(json.dumps(scores))
for k in range(3): print('down',k+2,sum(n*scores[f][k] for f,n in [('23',23),('21',11),('18',7)]))
