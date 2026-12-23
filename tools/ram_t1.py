#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Text-only 1214 T1 oracle. FP32 activations, trained KV formats, 8..16 IDs.
One process can stop at any layer; only a complete layer is published. No GPU.
For these lengths all causal compressed rows fit top-512, so no index score
can affect the set. No rounding of projection inputs (including wo_a) for T1.
"""
import argparse
import math
import os
from pathlib import Path
import resource
import time
import torch
import torch.nn.functional as F
from ram_t1_weights import Weights, hashes, features, require


# 1214 tokenizer, no special tokens: "The capital of France is the city of"
TEXT_IDS = '671,6102,294,8760,344,270,4593,294'


def rms(x):
    return x * torch.rsqrt(x.square().mean(-1,True)+1e-20)


def rotate(x, angle):
    pairs = torch.view_as_complex(x[..., -64:].contiguous().unflatten(-1,(32,2)))
    phase = torch.polar(torch.ones_like(angle),angle)
    if x.ndim==3:
        phase = phase[:,None]
    return torch.cat((x[...,:-64],torch.view_as_real(pairs*phase).flatten(-2)),-1)


def angles(n, compressed):
    base = 160000 if compressed else 10000
    i = torch.arange(32).float()
    freq = 1/(base**(i/32))
    if compressed:
        def edge(beta):
            return 32*math.log(65536/(2*math.pi*beta))/math.log(base)
        lo, hi = math.floor(edge(32)), math.ceil(edge(1))
        ramp = ((i-lo)/(hi-lo)).clamp(0,1)
        freq = freq*(1-ramp)+freq/16*ramp
    return torch.arange(n)[:,None]*freq


def window(x):
    v = x.reshape(-1,32)
    s = torch.exp2((v.abs().amax(1,True).clamp_min(1e-4)/448).log2().ceil())
    return ((v/s).clamp(-448,448).to(torch.float8_e4m3fn).float()*s).view_as(x)


def compressed(x):
    v = x.reshape(-1,16)
    s = (v.abs().amax(1,True)/6).clamp(2**-9,448).to(torch.float8_e4m3fn).float()
    # E2M1, nearest even including exact midpoints.
    mag = (v/s).abs()
    table = torch.tensor([0.,.5,1.,1.5,2.,3.,4.,6.])
    idx = torch.zeros_like(v,dtype=torch.long)
    for i,edge in enumerate((.25,.75,1.25,1.75,2.5,3.5,5.)):
        idx += (mag>=edge if i%2 else mag>edge)
    return (table[idx].copysign(v)*s).view_as(x)


def mix(h, w, site):
    flat = h.flatten(1)
    stem = 'hc_'+site+'_'
    c = F.linear(flat,w(stem+'fn'))*torch.rsqrt(flat.square().mean(-1,True)+1e-20)
    a,b,d = w(stem+'scale')
    p,q,r = (c*torch.cat((a.expand(4),b.expand(4),d.expand(16)))+w(stem+'base')).split((4,4,16),-1)
    mat = r.view(-1,4,4).softmax(-1)+1e-6
    for k in range(20):
        if k:
            mat = mat/(mat.sum(-1,True)+1e-6)
        mat = mat/(mat.sum(-2,True)+1e-6)
    return p.sigmoid()+1e-6, 2*q.sigmoid().unsqueeze(-1), mat.transpose(1,2)@h


def attention(x, w, layer, latent):
    n = len(x)
    ratio = 0 if layer<2 else 2 if layer<20 else 1
    angle = angles(n,ratio)
    qr = rms(F.linear(x,w('attn_q_a')))*w('attn_q_a_norm')
    q = rotate(F.linear(qr,w('attn_q_b')).view(n,64,512),angle)
    bank = window(rotate(rms(F.linear(x,w('attn_kv')))*w('attn_kv_a_norm'),angle))
    pos = torch.arange(n)
    mask = pos>pos[:,None]
    if ratio:
        groups = n//ratio
        if layer in (2,8,14,20):
            full = x[:groups*ratio]
            v = F.linear(full,w('attn_compressor_kv'))
            if ratio==2:
                g = F.linear(full,w('attn_compressor_gate')).view(groups,2,512)
                v = (v.view_as(g)*g.softmax(1)).sum(1)
            latent = compressed(rotate(rms(v)*w('attn_compressor_norm'),angle[:groups*ratio:ratio]))
        require(latent.shape==(groups,512) and groups<=512, 'compressed source')
        bank = torch.cat((bank,latent))
        mask = torch.cat((mask,(pos[:groups]+1)*ratio>pos[:,None]+1),1)
    score = F.linear(q,bank)/math.sqrt(512)
    sink = w('attn_sinks').view(1,64,1).expand(n,-1,-1)
    p = torch.cat((score.masked_fill(mask[:,None],-torch.inf),sink),-1).softmax(-1)
    context = rotate(p[...,:-1]@bank,-angle).view(n,8,4096)
    grouped = torch.einsum('tgd,grd->tgr',context,w('attn_output_a'))
    return F.linear(grouped.flatten(1),w('attn_output_b')), latent


def route(x, weight, bias):
    score = F.softplus(F.linear(x,weight)).sqrt()
    ranked = score+bias
    ids = ranked.argsort(dim=-1,descending=True,stable=True)[:,:6]
    p = score.gather(1,ids)
    p = p/(p.sum(1,True)+1e-20)*1.5

    return ids,p


def ffn(x, store, layer):
    stem = f'blk.{layer}.'
    ids,p = route(x,store.read(stem+'ffn_gate_inp.weight'),store.read(stem+'exp_probs_b.bias'))

    def expert(a, eid=None):
        def proj(name, inp):
            key = stem+'ffn_'+name
            if eid is None:
                mat = store.read(key+'_shexp.weight')
            else:
                rows = 5120 if name=='down' else 2304
                mat = store.read(key+'_exps.weight',eid*rows,rows)
            return F.linear(inp,mat)
        gate = proj('gate',a).clamp_max(10)
        up = proj('up',a).clamp(-10,10)
        return proj('down',F.silu(gate)*up)

    shared = expert(x)
    parts = torch.empty(len(x),6,5120)
    for eid in ids.unique().tolist():
        tok,slot = (ids==eid).nonzero(as_tuple=True)
        parts[tok,slot] = expert(x[tok],eid)*p[tok,slot,None]
    return shared+parts.sum(1),ids,p,shared


def block(store, layer, h, carry, latent, lookup):
    def w(name):
        return store.read(f'blk.{layer}.{name}.weight')
    if layer in (1,14):
        kv = F.linear(lookup,w('engram_kv')).view(-1,5,5120)
        dot = (rms(h)*w('engram_gate')*rms(kv[:,:4])).sum(-1)/math.sqrt(5120)
        gate = dot.abs().clamp_min(1e-6).sqrt().copysign(dot).sigmoid()
        h = h+gate[...,None]*kv[:,4:]
    nxt,post,res = mix(h,w,'attn')
    x = rms((h*carry[...,None]).sum(1))*w('attn_norm')
    delta,latent = attention(x,w,layer,latent)
    h = res+post*delta[:,None]
    carry,post,res = mix(h,w,'ffn')
    x = rms((h*nxt[...,None]).sum(1))*w('ffn_norm')
    y,ids,p,_ = ffn(x,store,layer)
    return dict(h=res+post*y[:,None],carry=carry,latent=latent,ids=ids,p=p,attn=h,x=x,y=y)


def atomic(path, value):
    tmp = path.with_suffix('.tmp')
    torch.save(value,tmp)
    os.replace(tmp,path)


def compare_calib(store, root, layer):
    require(layer in (0,1,2), 'calibration layers 0..2 only')
    ref = torch.load(root/f'b{layer}.pt',map_location='cpu',weights_only=True,mmap=True)
    sl = slice(1280,1288)
    out,ids,p,shared = ffn(ref['x'][sl].float(),store,layer)
    hits = (ids==ref['ids'][sl]).sum().item()
    def rel(v,key):
        target = ref[key][sl].float()
        return float((v-target).norm()/target.norm())
    print('MEASURED teacher input L',layer,'ordered_ids',hits,'/48 p_rel',rel(p,'p'),
          'shared_rel',rel(shared,'shared'),'ffn_rel',rel(out,'ffn'))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights',type=Path)
    parser.add_argument('lib',type=Path)
    parser.add_argument('engram',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--ids',default=TEXT_IDS)
    parser.add_argument('--noise-seed',type=int,help='numerical control: multiply each layer input by 1 + N(0,1e-6)')
    parser.add_argument('--layers',type=int,default=1,help='steps from last checkpoint; head is step 41')
    parser.add_argument('--calib',type=Path)
    parser.add_argument('--layer',type=int,default=0)
    args = parser.parse_args()
    start = time.monotonic()
    store = Weights(args.weights,args.lib)
    if args.calib:
        return compare_calib(store,args.calib,args.layer)
    tokens = list(map(int,args.ids.split(',')))
    require(8<=len(tokens)<=16 and all(0<=t<129280 for t in tokens), 'token ids')
    root = args.out
    root.mkdir(exist_ok=True)
    ids = hashes(tokens,Path(__file__).resolve().parents[1]/'tests/data/engram_hash_tables.bin')
    identity = (tokens,store.identity,str(args.engram.resolve()),1)
    if args.noise_seed is not None:
        require(0<=args.noise_seed<2**31, 'noise seed')
        identity += ('relative-normal-1e-6',args.noise_seed)
    def file(i):
        return root/f'l{i:02}.pt'
    first = next((i for i in range(41) if not file(i).exists()),41)
    require(not any(file(i).exists() for i in range(first,41)), 'noncontiguous checkpoints')
    if first:
        state = torch.load(file(first-1),map_location='cpu',weights_only=True)
        require(state['identity']==identity, 'different inputs')
    else:
        emb = torch.cat([store.read('token_embd.weight',t,1) for t in tokens])
        state = dict(h=emb[:,None].expand(-1,4,-1).contiguous(),carry=torch.eye(4)[0].expand(len(tokens),4),latent=None)
    for layer in range(first,min(first+args.layers,41)):
        before = time.monotonic()
        h,pre = state['h'],state['carry']
        if args.noise_seed is not None:
            torch.manual_seed(1000*args.noise_seed+layer)
            h = h*(1+1e-6*torch.randn_like(h))
        if layer==40:
            hidden = rms((h*pre[...,None]).sum(1))*store.read('output_norm.weight')
            logits = torch.cat([F.linear(hidden,store.read('output.weight',i,min(4096,129280-i)))
                                for i in range(0,129280,4096)],1)
            state = dict(hidden=hidden,logits=logits)
            print('MEASURED greedy',logits.argmax(-1).tolist())
        else:
            lookup = features(args.engram,ids,layer) if layer in (1,14) else None
            state = block(store,layer,h,pre,state['latent'],lookup)
            if lookup is not None:
                state['lookup'] = lookup
        for k,v in state.items():
            require(v is None or torch.isfinite(v).all(),f'nonfinite {layer} {k}')
        atomic(file(layer),dict(identity=identity,**state))
        elapsed = time.monotonic()-before
        print('MEASURED L',layer,'seconds',round(elapsed,3),'peak_KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if time.monotonic()-start+1.5*elapsed>39:
            break


if __name__=='__main__':
    main()
