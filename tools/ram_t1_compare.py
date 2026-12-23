#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Export only short public input IDs and Engram gathers. Compare card dumps to the independent CPU oracle."""
import argparse
from pathlib import Path
import struct
import torch
from ram_t1 import TEXT_IDS, route
from ram_t1_weights import Weights, features, hashes, require


def export(path, root, tokens):
    require(8<=len(tokens)<=4096 and all(0<=t<129280 for t in tokens), 'token ids')
    ids = hashes(tokens,Path(__file__).resolve().parents[1]/'tests/data/engram_hash_tables.bin')
    lookups = torch.stack([features(root,ids,l) for l in (1,14)])
    require(torch.isfinite(lookups).all(), 'nonfinite Engram')
    with path.open('xb') as f:
        f.write(struct.pack('<II',0x31415456,len(tokens)))
        f.write(struct.pack('<'+'i'*len(tokens),*tokens))
        f.write(lookups.numpy().tobytes())


def relative(a,b):
    return (a-b).flatten(1).norm(dim=1)/a.flatten(1).norm(dim=1).clamp_min(1e-20)


def kl(a,b):
    x,y = a.double().log_softmax(1),b.double().log_softmax(1)
    return (x.exp()*(x-y)).sum(1)


def diameter(rows,metric,floor):
    # Worst position over *CPU-only* ordered pairs. This is a finite-sample
    # diagnostic, not a confidence interval. Never fit a limit to the card.
    return max([floor]+[float(metric(a,b).max()) for a in rows for b in rows if a is not b])


def compare(ref, card, threshold, noise=(), store=None):
    def load(l,root=ref):
        return torch.load(root/f'l{l:02}.pt',map_location='cpu',weights_only=True)
    meta = load(40)['identity']
    tokens = meta[0]
    require(len(meta)==4 and (not noise or (len(noise)>=3 and store is not None and store.identity==meta[1])),
            'need clean reference, three distinct noise seeds and matching GGUF for local route checks')
    controls = [load(40,d)['identity'] for d in noise]
    require(all(len(m)==6 and m[:5]==meta+('relative-normal-1e-6',) for m in controls)
            and len({m[5] for m in controls})==len(noise), 'wrong or duplicate noise controls')
    def ensemble(layer):
        states = [load(layer,d) for d in [ref,*noise]]
        require([s['identity'] for s in states]==[meta,*controls],'mixed references')
        return states
    actual = [int(x) for x in (card/'ids').read_text().split()]
    n = len(actual)
    require(actual==tokens[:n] and n>0,'wrong inputs')
    trace = [list(map(int,line.split())) for line in (card/'trace').read_text().splitlines()]
    require(len(trace)==n*40 and all(len(row)==8 and row[:2]==[i//40,i%40] and len(set(row[2:]))==6
                                    and min(row[2:])>=0 and max(row[2:])<384 for i,row in enumerate(trace)), 'trace order')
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
        states = ensemble(layer)
        state = states[0]
        want = state['ids'][:n]
        got = routes[:,layer]
        different = (want.sort().values!=got.sort().values).any(1)
        x = state['x'][:n]
        xerr = relative(x,ffn[:,layer])
        xlim = diameter([s['x'][:n] for s in states],relative,threshold)
        if noise:
            # Even after a KV rounding flip the exact observed router input
            # must reproduce the selected experts independently on CPU.
            stem = f'blk.{layer}.'
            local,_ = route(ffn[:,layer],store.read(stem+'ffn_gate_inp.weight'),store.read(stem+'exp_probs_b.bias'))
            require(torch.equal(local,got),f'local route mismatch L{layer}')
        bad = xerr>xlim
        if not noise:
            bad |= different
        if hs is not None:
            rel = relative(state['h'][:n],hs[:,layer])
            hlim = diameter([s['h'][:n] for s in states],relative,threshold)
            bad |= rel>hlim
        if bad.any() and first is None:
            first = (layer,int(bad.int().argmax()))
        print('MEASURED L',layer,'max_ffn_input_rel',float(xerr.max()),'max_hc_rel',float(rel.max()) if hs is not None else 'unavailable',
              'different_sets',int(different.sum()),'ordered_diff',int((want!=got).sum()),'limits',xlim,hlim if hs is not None else '-')
    heads = [s['logits'][:n] for s in ensemble(40)]
    cpu = heads[0]
    gpu = floats('logits.f32',(n,129280))
    kld = kl(cpu,gpu)
    logits_rel = (cpu-gpu).norm(dim=1)/cpu.norm(dim=1).clamp_min(1e-20)
    print('MEASURED first divergence (layer,pos)',first,'CPU',cpu.argmax(1).tolist(),'card',gpu.argmax(1).tolist(),
          'KLD',kld.tolist(),'logits_rel',logits_rel.tolist())
    if noise:
        llim = diameter(heads,relative,threshold)
        klim = diameter(heads,kl,threshold**2)
        top = cpu.argmax(1)
        win = gpu.argmax(1)
        # For a winner change require the CPU margin to fit the spread
        # of this very pair's logit gap at this position, not any other.
        t = torch.arange(n)
        gaps = torch.stack([h[t,top]-h[t,win] for h in heads])
        spread = gaps.amax(0)-gaps.amin(0)
        print('MEASURED CPU diameter logits',llim,'KL',klim,'winner gap',gaps[0].tolist(),'spread',spread.tolist())
        require(first is None and (logits_rel<=llim).all() and (kld<=klim).all() and (gaps[0]<=spread).all(),
                'outside measured CPU noise spread; investigate, not proof of an engine fault')
        print('CONSISTENT with sampled CPU noise; exact local ordered routes; NOT top-1 parity or release certification')
        return
    require(first is None and (logits_rel<=threshold).all() and torch.equal(cpu.argmax(1),gpu.argmax(1)),
            'T1 comparison divergent')
    print('PASS normalized FFN states, expert sets and top-1; HC streams', 'checked' if hs is not None else 'NOT captured')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('export','compare'))
    p.add_argument('source',type=Path,help='Engram dir for export, CPU checkpoint dir for compare')
    p.add_argument('path',type=Path,help='input binary for export, card output dir for compare')
    p.add_argument('--ids',default=TEXT_IDS)
    p.add_argument('--noise',nargs='+',type=Path,help='CPU oracle directories from distinct --noise-seed runs')
    p.add_argument('--gguf',type=Path,dest='ggufs')
    p.add_argument('--lib',type=Path)
    p.add_argument('--threshold',type=float,default=1e-3)
    args = p.parse_args()
    if args.mode=='export':
        export(args.path,args.source,list(map(int,args.ids.split(','))))
    else:
        if args.noise and not (args.ggufs and args.lib):
            p.error('--noise needs --gguf and --lib')
        compare(args.source,args.path,args.threshold,args.noise or (),Weights(args.ggufs,args.lib) if args.noise else None)
