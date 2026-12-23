#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Isolate each FP32 FFN from accumulated KV drift: replay its actual normalized input on CPU."""
import argparse
from pathlib import Path
import time
import torch
from ram_t1 import ffn
from ram_t1_compare import relative
from ram_t1_weights import Weights, require


def verify(store,card,first,layers):
    n = len((card/'ids').read_text().split())
    require(0<n<=16 and 0<=first<40 and 0<layers<=40-first,'bad range')
    def tensor(name):
        data = bytearray((card/name).read_bytes())
        x = torch.frombuffer(data,dtype=torch.float32).view(n,40,5120)
        require(torch.isfinite(x).all(),name)
        return x
    x,y = tensor('ffn.f32'),tensor('delta.f32')
    routes = torch.tensor([list(map(int,r.split())) for r in (card/'trace').read_text().splitlines()]).view(n,40,8)
    require((routes[:,:,0]==torch.arange(n)[:,None]).all() and (routes[:,:,1]==torch.arange(40)).all(),'trace order')
    for layer in range(first,first+layers):
        start = time.monotonic()
        ref,ids,_,_ = ffn(x[:,layer].contiguous(),store,layer)
        require(torch.equal(ids,routes[:,layer,2:]), f'ordered routes L{layer}')
        err = relative(ref,y[:,layer])
        print('MEASURED local FFN L',layer,'max_relL2',float(err.max()),'worst_pos',int(err.argmax()),
              'seconds',round(time.monotonic()-start,3))
        require(err.max()<=1e-4,f'FFN L{layer} outside local FP32 tolerance')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('weights',type=Path)
    p.add_argument('lib',type=Path)
    p.add_argument('card',type=Path)
    p.add_argument('first',type=int)
    p.add_argument('layers',type=int,nargs='?',default=1)
    a = p.parse_args()
    with torch.inference_mode():
        verify(Weights(a.weights,a.lib),a.card,a.first,a.layers)
