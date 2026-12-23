# SPDX-License-Identifier: AGPL-3.0-only
"""Read just one original 1214 gate tensor and its text bias, per invocation."""
import json
from pathlib import Path
import sys
import struct
import torch
from ram_t1 import route

root,calib = map(Path,sys.argv[1:3])
layer = int(sys.argv[3])
assert 0<=layer<=2
files = json.loads((root/'model.safetensors.index.json').read_text())['weight_map']


def tensor(key):
    name = f'layers.{layer}.ffn.gate.{key}'
    with (root/files[name]).open('rb') as f:
        size, = struct.unpack('<Q',f.read(8))
        d = json.loads(f.read(size))[name]
        start,end = d['data_offsets']
        assert 0<end-start<=384*5120*4
        f.seek(8+size+start)
        typ = {'BF16':torch.bfloat16,'F32':torch.float32}[d['dtype']]
        return torch.frombuffer(bytearray(f.read(end-start)),dtype=typ).view(d['shape']).float()


ref = torch.load(calib/f'b{layer}.pt',map_location='cpu',weights_only=True,mmap=True)
ids,p = route(ref['x'].float(),tensor('weight'),tensor('bias'))
ordered = (ids!=ref['ids']).sum().item()
sets = (ids.sort().values!=ref['ids'].sort().values).any(1).sum().item()
err = (p-ref['p']).abs().amax().item()
print('MEASURED teacher',layer,'rows',len(ids),'ordered differences',ordered,'set differences',sets,'maxAbs weight',err)
assert not sets and not ordered and err<1e-5
