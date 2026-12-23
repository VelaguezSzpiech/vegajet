#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU DFly2-B6 reference on exact short 1214 GGUF states, not a speed or acceptance test.

The target anchor is the observed token. Correction inputs are teacher forced.
Only the first proposal per anchor is independent of later target tokens. Even
there, the anchor is not necessarily the greedy token of the previous row.
"""
import argparse
import ctypes as C
import mmap
from pathlib import Path
import resource
import torch
import torch.nn.functional as F
from ram_t1 import angles, rms, rotate, window
from ram_t1_weights import Weights, require


def inputs(store,root,ref,positions):
    final = torch.load(root/'l40.pt',map_location='cpu',weights_only=True)
    meta = final['identity']
    tokens = meta[0]
    require(len(meta)==4 and meta[1]==store.identity and len(tokens)<=16, 'wrong T1 oracle')
    require(positions.ndim==1 and 0<int(positions.min())<=int(positions.max())<len(tokens),'anchor range')
    def state(l):
        s = torch.load(root/f'l{l:02}.pt',map_location='cpu',weights_only=True)
        require(s['identity']==meta,'mixed checkpoints')
        return s
    # Short T1: all causal ratio-one rows in top-512. Recompute the three
    # paired sliding windows from the independent CPU oracle layer inputs.
    n = len(tokens)
    ix = torch.arange(512).expand(n,512)
    picks = ix.masked_fill(ix>torch.arange(n)[:,None],-1)
    cap = dict(glob=state(20)['latent'],win={},cand={})
    for l in ref.KV:
        s = state(l-1)
        def w(name):
            return store.read(f'blk.{l}.{name}.weight')
        x = rms((s['h']*s['carry'][...,None]).sum(1))*w('attn_norm')
        kv = rms(F.linear(x,w('attn_kv')))*w('attn_kv_a_norm')
        cap['win'][l] = window(rotate(kv,angles(n,True)))
        cap['cand'][l] = picks
    emb = torch.cat([store.read('token_embd.weight',t,1) for t in tokens])
    mask = store.read('token_embd.weight',ref.MASK,1)[0]
    prev = (positions[:,None]+torch.tensor([0,0,1,2,3,4])).clamp_max(n-1)
    return cap,emb[positions],mask,final['hidden'][positions-1],emb[prev],final['logits'],torch.tensor(tokens)


def decoder(head,path,q2):
    fn = C.CDLL(str(path.resolve())).test_draft
    fn.argtypes = [C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p,C.c_bool]
    fn.restype = C.c_bool
    def expert(key):
        w,e = head.raw(key+'.weight'),head.raw(key+'.scale')
        dst = torch.empty(w.shape[0],2*w.shape[1])
        require(w.element_size()==e.element_size()==1 and dst.numel()==e.numel()*32 and
                fn(w.data_ptr(),e.data_ptr(),dst.numel(),dst.data_ptr(),q2),key)
        return dst
    return expert


@torch.inference_mode()
def main():
    import dfly2_ref as ref  # read-only w11 reference on PYTHONPATH
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('weights','lib','oracle','head','bridge'):
        p.add_argument(name,type=Path)
    p.add_argument('format',choices=('w11','fp4','q2'))
    p.add_argument('positions',help='comma-separated anchor positions, 1..n-1')
    a = p.parse_args()
    pos = torch.tensor(list(map(int,a.positions.split(','))))
    store = Weights(a.weights,a.lib)
    cap,anchor,mask,hidden,prev,target,ids = inputs(store,a.oracle,ref,pos)
    class Stream(ref.Head):
        def raw(self,key):
            value = super().raw(key)  # W11 copies the requested range
            mm,off,_,_,size = self.t['model.'+key]
            start = off-off%mmap.PAGESIZE
            mm.madvise(mmap.MADV_DONTNEED,start,size+off-start)
            return value
    d = ref.DFly2(Stream(a.head))
    if a.format!='w11':
        d.expert = decoder(d.h,a.bridge,a.format=='q2')
    ctx = [d.context(cap,i,pos) for i in range(3)]
    require(all(torch.equal(v.sum(1),pos*2) for _,v in ctx),'noncausal mask')
    # W11 exposes the selected [anchor*6,3] expert ids after each MoE.
    # Count the actual block union, not the sum of marginal route scores.
    unions = {}
    moe = d.moe
    def record(x,l):
        y = moe(x,l)
        require(l not in unions and tuple(d.routes.shape)==(6*len(pos),3),'B6 routes')
        unions[l] = [row.unique().numel() for row in d.routes.reshape(len(pos),18)]
        return y
    d.moe = record
    H = d.backbone(anchor,mask,hidden,ctx,pos)
    d.moe = moe
    require(sorted(unions)==[0,1,2],'B6 stages')
    for i,t in enumerate(pos.tolist()):
        print('MEASURED teacher-forced',a.format,'anchor',t,'distinct_experts',
              [unions[l][i] for l in range(3)])
    corrected = d.correct(H,prev,ctx[-1],pos)[:,1:]
    # slot j (1..5) predicts token a+j from target logits at a+j-1.
    pred = torch.cat([F.linear(corrected,store.read('output.weight',i,min(4096,129280-i)))
                      for i in range(0,129280,4096)],-1)
    require(torch.isfinite(pred).all(),'nonfinite draft')
    for i,t in enumerate(pos.tolist()):
        count = min(5,len(ids)-t)
        gold = target[t:t+count]
        draft = pred[i,:count]
        best = draft.argmax(-1)
        logp = draft.double().log_softmax(-1)
        overlap = torch.minimum(gold.double().softmax(-1),logp.exp()).sum(1)
        print('MEASURED teacher-forced',a.format,'anchor',t,'greedy_anchor',bool(ids[t]==target[t-1].argmax()),
              'target',gold.argmax(1).tolist(),'draft',best.tolist(),'prob_overlap',overlap.tolist())
    print('MEASURED peak_KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main()
