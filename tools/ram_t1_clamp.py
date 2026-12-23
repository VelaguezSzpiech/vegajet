#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Diagnose an erroneous lower gate clamp on one captured 1214 FFN input."""
import argparse
from pathlib import Path
import torch
from ram_t1 import route
from ram_t1_weights import Weights, require


def compare(store, card, layer, pos):
    def row(name):
        x = torch.frombuffer(bytearray((card/name).read_bytes()),dtype=torch.float32)
        return x.view(-1,40,5120)[pos,layer]
    x, y = row('ffn.f32'),row('delta.f32')
    stem = f'blk.{layer}.'
    ids,p = route(x[None],store.read(stem+'ffn_gate_inp.weight'),store.read(stem+'exp_probs_b.bias'))
    recorded = list(map(int,(card/'trace').read_text().splitlines()[pos*40+layer].split()))
    require(recorded==[pos,layer]+ids[0].tolist(),'route mismatch')
    both = torch.zeros(2,5120)
    for eid,weight in zip([None]+ids[0].tolist(),[1.]+p[0].tolist()):
        def matrix(part):
            base = stem+'ffn_'+part
            if eid is None:
                return store.read(base+'_shexp.weight')
            rows = 5120 if part=='down' else 2304
            return store.read(base+'_exps.weight',eid*rows,rows)
        g = matrix('gate') @ x
        u = (matrix('up') @ x).clamp(-10,10)
        if g.min() < -10:
            print('MEASURED',layer,pos,'expert',eid,'below',int((g < -10).sum()),'min',float(g.min()))
        a = torch.nn.functional.silu(torch.stack((g.clamp_max(10),g.clamp(-10,10))))*u
        both += weight*(a @ matrix('down').T)
    require(torch.isfinite(both).all() and y.norm()>0,'bad delta')
    err = (both-y).norm(dim=1)/y.norm()
    print('MEASURED',layer,pos,'relL2 official',float(err[0]),'symmetric',float(err[1]))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('weights','lib','card'):
        p.add_argument(name,type=Path)
    p.add_argument('sites',nargs='+',help='L:position')
    args = p.parse_args()
    with torch.inference_mode():
        store = Weights(args.weights,args.lib)
        for site in args.sites:
            compare(store,args.card,*map(int,site.split(':')))
