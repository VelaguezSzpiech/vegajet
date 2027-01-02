# SPDX-License-Identifier: AGPL-3.0-only
"""Literal synthetic fixtures only. Run in an empty private test directory."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from torchspec.offline.dataset import OfflineDataset
from torchspec.vegajet.capture import read_ds41_npz
from export import TEST, LAYERS, load, replay, export, sha, fingerprint, partition

assert not torch.version.cuda and not torch.version.hip and '+cpu' in torch.__version__
print(TEST, 'torch',torch.__version__,torch.__file__)


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('bad fixture admitted')


def fixture(split, tail):
    name = f'q07-{split}-synthetic'
    d = Path(name).absolute()
    d.mkdir(mode=0o700)
    ids = [3,5,7,9,tail]
    (d/'request').write_text(f'{name} 12 3 5 7 9 {tail}\n')
    subprocess.run(['./test_capture',d,name],check=True)
    trace = f'HY41V2 BEGIN case=ask-{name} input={fingerprint(ids)} prompt=5 context=262144 budget=12 kv=8 drafts=0 reused=0 source=miss cache=off reset=0 detail=0\n'
    for i in range(12):
        trace += f'HY41V2 ROW case=ask-{name} at={5+i} id={100+i} r0=3f800000:{100+i} r1=00000000:40320 r2=00000000:80576\n'
    trace += f'HY41V2 END case=ask-{name} count=12 reason=length offered=0 taken=0\n'
    for f in ('capture.log','control.log'):
        (d/f).write_text(trace)
    files = ['request','control.log','capture.log','rows.hq07']
    def pin():
        receipt = dict(kind=TEST,split=split,language='en',arm='stock',context=262144,stop=[112],
                       turn=sha(name.encode()),sha256={k:sha((d/k).read_bytes()) for k in files})
        for k in ('target_manifest','capture_build','control_build','tokenizer','template'):
            receipt[k] = sha((TEST+k).encode())
        r = json.dumps(receipt).encode()
        (d/'receipt.json').write_bytes(r)
        return sha(r)
    digest = pin()
    reject(lambda:load(d,digest))
    reject(lambda:load(d,'0'*64,fixture=True))
    good = trace.replace('reason=length','reason=stop')
    from export import validate_trace
    validate_trace(good,name,ids,list(range(100,112)),12,262144,[111])
    reject(lambda:validate_trace(good,name,ids,list(range(100,112)),12,262144,[110]))
    for a,b in [('r1=00000000','r1=3e000000'),('r2=00000000','r2=7f800000'),('at=7','at=8'),
                ('drafts=0','drafts=1'),('offered=0','offered=1'),('reason=length','reason=cancelled'),
                ('id=105','id=106'),('id=111','id=110'),('reused=0','reused=1')]:
        (d/'capture.log').write_text(trace.replace(a,b))
        reject(lambda:load(d,pin(),fixture=True))
    (d/'capture.log').write_text(trace)
    data = (d/'rows.hq07').read_bytes()
    for bad in [data[:-79496],data[:32]+b'\0\0\xc0\x7f'+data[36:],data[:24]+b'\1'+data[25:]]:
        (d/'rows.hq07').write_bytes(bad)
        reject(lambda:load(d,pin(),fixture=True))
    (d/'rows.hq07').write_bytes(data)
    case = load(d,pin(),fixture=True)
    _,_,p,rows = case
    assert p==5 and len(rows)==16 and rows['token'].tolist()==ids+list(range(100,111))
    for i,row in enumerate(rows):
        for j,l in enumerate((*LAYERS,42)):
            assert (row['dense'][j]==100*i+l).all()
            if j<5:
                assert np.array_equal(row['kv'][j].view('<u2'),1000+l*600+i*17+np.arange(576))
    path = export(case,d/'npz')
    parsed = read_ds41_npz(path)
    assert sorted(parsed.layers)==[*LAYERS,42] and parsed.hidden_size==3072
    print(split,'native reader + rejection checks OK',path.name)
    return case


if sys.argv[1]=='generate':
    manifest = json.loads(Path(sys.argv[2]).read_bytes())
    allowed = partition(manifest)
    assert len(allowed)==6 and not any('heldout' in name for name in allowed)
    first = next(m for m in manifest.values() if m['split']=='train')
    other = next(m for m in manifest.values() if m['split']=='heldout')
    for key in ('repository','source','turn','request'):
        save = other[key]
        other[key] = first[key]
        reject(lambda:partition(manifest))
        other[key] = save
    print('English manifest: heldout exclusion and leakage controls OK')
    cases = [fixture('train',11),fixture('eval',13)]
    reject(lambda:replay([cases[0],cases[0],cases[1]],Path('leaked')))
    for key in ('target_manifest','arm','capture_build','tokenizer','mode'):
        meta = cases[1][0]
        save = meta[key]
        meta[key] = 'different'
        reject(lambda:replay(cases,Path('mixed')))
        meta[key] = save
    replay(cases,Path('replay'))
else:
    for directory in ('dense','replay'):
        ds = OfflineDataset(directory)
        for split,tail in [('train',11),('eval',13)]:
            assert ds.count(split)==1
            row = ds.rows(split)[0]
            assert TEST in row['data_id'] and split in row['data_id']
            s = ds.load(row)
            assert s['input_ids'].tolist()==[3,5,7,9,tail,*range(100,111)]
            hs = s['hidden_states'].numpy()
            for i in range(16):
                assert (s['last_hidden_states'][i]==100*i+42).all()
                for j,l in enumerate(LAYERS):
                    if directory=='dense':
                        assert (hs[i].reshape(5,3072)[j]==100*i+l).all()
                    else:
                        want = 1000+l*600+i*17+np.r_[0:512,512:576:2,513:576:2]
                        assert np.array_equal(hs[i].reshape(5,576)[j].view('<u2'),want)
                        assert s['packed_loss_mask']=='5,11'
            print(directory,split,hs.shape,'all token, tap and final values OK')
