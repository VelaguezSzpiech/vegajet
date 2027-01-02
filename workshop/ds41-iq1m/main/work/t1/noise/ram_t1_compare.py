#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Export only short public input IDs and Engram gathers. Compare card dumps to the independent CPU oracle."""
import argparse
from pathlib import Path
import struct
import torch
from ram_t1_weights import features, hashes, require


def export(path, root, tokens):
    require(8<=len(tokens)<=16 and all(0<=t<129280 for t in tokens), 'token ids')
    ids = hashes(tokens,Path(__file__).resolve().parents[1]/'tests/data/engram_hash_tables.bin')
    lookups = torch.stack([features(root,ids,l) for l in (1,14)])
    require(torch.isfinite(lookups).all(), 'nonfinite Engram')
    with path.open('xb') as f:
        f.write(struct.pack('<II',0x31415456,len(tokens)))
        f.write(struct.pack('<'+'i'*len(tokens),*tokens))
        f.write(lookups.numpy().tobytes())


def compare(ref, card, threshold):
    def load(l):
        return torch.load(ref/f'l{l:02}.pt',map_location='cpu',weights_only=True)
    meta = load(40)['identity']
    tokens = meta[0]
    actual = [int(x) for x in (card/'ids').read_text().split()]
    n = len(actual)
    require(actual==tokens[:n] and n>0,'wrong inputs')
    trace = [list(map(int,line.split())) for line in (card/'trace').read_text().splitlines()]
    require(len(trace)==n*40 and all(len(row)==8 and row[1]==i%40 for i,row in enumerate(trace)), 'trace order')
    routes = torch.tensor(trace).view(n,40,8)[:,:,2:]
    def floats(name, shape):
        raw = bytearray((card/name).read_bytes())
        val = torch.frombuffer(raw,dtype=torch.float32).view(shape)
        require(torch.isfinite(val).all(), name)
        return val
    hs = floats('hc.f32',(n,40,4,5120)) if (card/'hc.f32').exists() else None
    ffn = floats('ffn.f32',(n,40,5120))
    first = None
    for layer in range(40):
        state = load(layer)
        require(state['identity']==meta,'mixed references')
        want = state['ids'][:n]
        got = routes[:,layer]
        different = (want.sort().values!=got.sort().values).any(1)
        x = state['x'][:n]
        xerr = (ffn[:,layer]-x).norm(dim=1)/x.norm(dim=1).clamp_min(1e-20)
        bad = different|(xerr>threshold)
        if hs is not None:
            h = state['h'][:n].flatten(1)
            rel = (hs[:,layer].flatten(1)-h).norm(dim=1)/h.norm(dim=1).clamp_min(1e-20)
            bad |= rel>threshold
        if bad.any() and first is None:
            first = (layer,int(bad.int().argmax()))
        print('MEASURED L',layer,'max_ffn_input_rel',float(xerr.max()),'max_hc_rel',float(rel.max()) if hs is not None else 'unavailable',
              'different_sets',int(different.sum()),'ordered_diff',int((want!=got).sum()))
    cpu = load(40)['logits'][:n]
    gpu = floats('logits.f32',(n,129280))
    kld = (cpu.double().softmax(1)*(cpu.double().log_softmax(1)-gpu.double().log_softmax(1))).sum(1)
    logits_rel = (cpu-gpu).norm(dim=1)/cpu.norm(dim=1).clamp_min(1e-20)
    print('MEASURED first divergence (layer,pos)',first,'CPU',cpu.argmax(1).tolist(),'card',gpu.argmax(1).tolist(),
          'KLD',kld.tolist(),'logits_rel',logits_rel.tolist())
    require(first is None and (logits_rel<=threshold).all() and torch.equal(cpu.argmax(1),gpu.argmax(1)),
            'T1 comparison divergent')
    print('PASS normalized FFN states, expert sets and top-1; HC streams', 'checked' if hs is not None else 'NOT captured')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('export','compare'))
    p.add_argument('source',type=Path,help='Engram dir for export, CPU checkpoint dir for compare')
    p.add_argument('path',type=Path,help='input binary for export, card output dir for compare')
    p.add_argument('--ids',default='1000,2000,1000,2000,301,302,303,304')
    p.add_argument('--threshold',type=float,default=1e-3)
    args = p.parse_args()
    if args.mode=='export':
        export(args.path,args.source,list(map(int,args.ids.split(','))))
    else:
        compare(args.source,args.path,args.threshold)
