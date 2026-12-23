"""Short-context DS41 replay. No engine/device discovery on import."""
import json
from pathlib import Path
import time
from types import SimpleNamespace

import healing as h
import fitq_t3
import kd
from healing import torch, require, finite, F, w4, v

import replay as p


def read_bytes(pack, name):
    e = pack.entries[name]
    buf = bytearray(e.size)
    with pack.data.open('rb', buffering=0) as f:
        f.seek(e.offset)
        require(f.readinto(buf) == len(buf), 'short tensor '+name)
    return torch.frombuffer(buf, dtype=torch.uint8)


def q3(raw, shape, device):
    groups = shape[0]*shape[1]//64
    n = 24*groups
    require(shape[1]%64 == 0 and raw.numel() == n+16+4*groups and not raw[n:n+16].any(), 'Q3 g64 guard/size')
    raw = raw.to(device)
    dm = raw[n+16:].view(torch.float16).reshape(groups, 2).float()
    require((dm[:,0] >= 0).all(), 'negative Q3 d')
    codes = w4._ref._codes(raw[:n])
    return finite(((codes.float()-dm[:,1:])*dm[:,:1]).reshape(shape).half())


class StudentStore(p.Store):
    """Read packed bytes, mapping dense backbone slots to source IDs only for native replay."""
    def __init__(self, base, pack, keep, patch, tiny=False, *, fmt='q3', repacked=False):
        super().__init__(base, kd.DEVICE, tiny)
        require(fmt in ('q3', 'fitq_t3'), 'unknown expert format')
        self.pack, self.keep, self.fmt = pack, keep, fmt
        # cap2 previews the overlay. cap3 must read the actual repack, not preview it again.
        self.patch = {} if repacked else patch
        self.expected_gates = patch if repacked else {}

    def load(self, key):
        e = self.pack.entries[key]
        if e.fmt == 1:
            e.check_w4()
            raw = read_bytes(self.pack, key).to(self.device)
            q = raw[:e.qbytes].reshape(e.rows,-1)
            d = raw[e.qbytes:].view(torch.float16).reshape(e.rows,-1).float()
            require((d >= 0).all(), 'negative W4 scale')
            return finite(w4._weight(q,d).half())
        require(e.fmt == 0xffffffff and e.group == e.flags == 0, 'not verbatim '+key)
        gate = '.ffn.gate.' in key
        if gate:
            ids = self.keep[int(key.split('.')[1])]
            require(e.rows == len(ids), 'gate slice')
        if key in self.patch:
            x = self.patch[key]
            if x.dtype == p.FP8:
                x = v.dequant(x, self.patch[key[:-6]+'scale'])
            if gate:
                x = x[ids]
        else:
            _, _, _, shape, dtype = self.meta[key]
            if gate:
                shape = (len(ids), *shape[1:])
            x = read_bytes(self.pack, key).view(p.DT[dtype]).reshape(shape)
            if gate:
                expected = self.expected_gates.get(key)
                rows = expected[ids] if expected is not None else self.raw(key, torch.tensor(ids))
                require(x.dtype == rows.dtype and torch.equal(x, rows), 'wrong packed router order '+key)
            if x.dtype == p.FP8:
                sk = key[:-6]+'scale'
                se = self.pack.entries[sk]
                require(se.fmt == 0xffffffff and not se.flags, 'bad scale '+sk)
                s = read_bytes(self.pack, sk).view(p.UE).reshape(self.meta[sk][3])
                require(not (s.view(torch.uint8)==255).any(), 'bad UE8M0')
                return p.decode8(x, s, self.device)
        wide = x.ndim == 1 or key.endswith(('engram.q_weight','engram.k_weight'))
        return finite(x.float() if wide else x.half()).to(self.device)


def check_expert(entry, shape, fmt, *, draft=False):
    if fmt == 'fitq_t3' and not draft:
        fitq_t3.check(entry, shape)
    else:
        require(fmt == 'q3' and (entry.fmt,entry.group,entry.flags) == (5,64,3 if draft else 2)
                and (entry.rows,entry.cols) == shape and min(shape)>0 and shape[1] % 64 == 0
                and entry.size == shape[0]*shape[1]//64*28+16, 'not Q3 g64')


def draft_bank(pack):
    # FITQ only replaces backbone experts. The immutable 44E/stage draft is Q3 g64,
    # indexed by source ID. Use the same frozen bytes for rollout, training and reload.
    def load(key, device):
        entry = pack.entries[key]
        shape = (entry.rows, entry.cols)
        check_expert(entry, shape, 'q3', draft=True)
        return q3(read_bytes(pack, key), shape, device)
    return load


class StudentLayer(p.Layer):
    def read_expert(self, e):
        result = []
        d, m = self.c.hidden_size, self.c.moe_intermediate_size
        for j, shape in enumerate(((m,d),(d,m),(m,d)),1):
            key = self.prefix+f'ffn.experts.{e}.w{j}.weight'
            entry = self.store.pack.entries[key]
            check_expert(entry, shape, self.store.fmt)
            result.append((read_bytes(self.store.pack, key), shape))
        return result

    def weights(self, e, *, raw):
        if self.store.fmt == 'fitq_t3':
            return [finite(fitq_t3.decode(x, shape, self.device).half()) for x, shape in raw]
        return [q3(x,shape,self.device) for x,shape in raw]

    def replay(self, states, collect):
        b = self.prepare(states)
        total = torch.zeros_like(b.x, dtype=torch.float32)
        experts = torch.empty((*b.ids.shape,b.x.size(1)), dtype=torch.half) if collect else None
        for slots, weights in self.expert_batches(b.ids):
            for ix in slots.split(512):
                rows = ix // p.TOP
                mid = p.hidden(b.x[rows].to(self.device), weights)
                output = finite(p.project(mid.half(), weights[1])).cpu()
                if collect:
                    experts.flatten(0,1)[ix] = output
                total[rows] += output.float()*b.p.flatten()[ix,None]
            del weights
        sizes = [len(s.x) for s in states]
        for s, y in zip(states, (total+b.shared).split(sizes), strict=True):
            pre, post, res = self.mixes(s.x.to(self.device), 'ffn')
            s.x = finite((res+post[...,None]*y.half().to(self.device)[:,None]).half()).cpu()
            s.pre = pre.cpu()
        if collect:
            source_ids = torch.tensor(self.store.keep[self.i])[b.ids]
            return list(zip(source_ids.split(sizes), experts.split(sizes), strict=True))


def restore(path, identity):
    z = torch.load(path, map_location='cpu', weights_only=True)
    require(z['identity'] == identity, 'stale capture checkpoint '+str(path))
    return z


@torch.no_grad()
def stream(store, seqs, job, identity, role, start=None):
    """Atomic layer cursor; only compact rolling hidden states plus native replay slices persist."""
    job.mkdir(exist_ok=True)
    cursor = job/'state.pt'
    student = isinstance(store, StudentStore)
    taps, parts = [], {}
    if cursor.exists():
        z = restore(cursor, identity)
        begin, taps, parts = z['next'], z['taps'], z['parts']
        states = [SimpleNamespace(**s) for s in z['states']]
    elif start:
        states = [SimpleNamespace(x=r['hidden'], pre=r['pre_mix'], latent=None) for r in start]
        begin = 20  # source of the new cross-layer KV bank
    else:
        states, begin = p.initial(store, seqs), 0
    hashes = p.engram_hashes(store.base, store.c, seqs) if begin <= 14 else []
    for i in range(begin, store.c.num_hidden_layers):
        t = time.monotonic()
        if role == 'cap2' and i in (37,38,39):
            taps.append([s.x.float().mean(1) for s in states])
        if role == 'cap1' and i == 20:
            taps = [dict(hidden=s.x,pre_mix=s.pre) for s in states]
        if student:
            layer = StudentLayer(store, i, hashes, False)
            data = layer.replay(states, role=='cap1' and i>=20)
            if data is not None:
                path = job/f'replay{i}.pt'
                kd.save_pt(path, dict(identity=identity, data=data))
                parts[path.name] = h.sha(path)
                del data
        else:
            layer = p.Layer(store, i, hashes, False)
            layer.evaluate(layer.prepare(states), states, collect=False)
        del layer
        kd.save_pt(cursor, dict(identity=identity, next=i+1, states=[vars(s) for s in states], taps=taps, parts=parts))
        print(role, 'student' if student else 'teacher', f'L{i:02}', round(time.monotonic()-t,3), kd.peak(), flush=True)
    if role == 'cap1' and student:
        require(len(parts)==20, 'missing replay layers')
        for r, s in zip(taps, states, strict=True):
            r['ids'] = torch.empty(20,len(s.x),p.TOP,dtype=torch.long)
            r['experts'] = torch.empty(20,len(s.x),p.TOP,store.c.hidden_size,dtype=torch.half)
        for j in range(20):
            path = job/f'replay{20+j}.pt'
            require(h.sha(path)==parts[path.name], 'changed replay part')
            for r,(ids,ex) in zip(taps, restore(path,identity)['data'], strict=True):
                r['ids'][j], r['experts'][j] = ids, ex
        return taps
    norm = store.load('norm.weight')
    hidden = [v.rms(p.collapse(s.x,s.pre).to(store.device), norm, store.c.rms_norm_eps) for s in states]
    if student and role == 'cap3':
        return [dict(hidden=x.cpu()) for x in hidden]
    head = store.load('head.weight')
    if student:
        require(role=='cap2' and len(taps)==3, 'missing DSpark taps')
        return [dict(h_L37_39=torch.stack([a[j] for a in taps],1),
                     seed_id=finite(F.linear(x[-1:],head)).argmax().cpu()) for j,x in enumerate(hidden)]
    out = []
    for x in hidden:
        chunks = []
        for chunk in (x[-5:] if role=='cap2' else x).split(16):
            # torch.mm(out_dtype=...) is not portable across ROCm 6.3 builds.
            logits = F.linear(chunk, head).float()
            chunks.append(kd.sparse(finite(logits)))
        out.append({key:torch.cat([c[key] for c in chunks]) for key in chunks[0]})
    return out


@torch.no_grad()
def generate(role, base, pack, masks, keep, records, parent, job, dest, identity, previous, patch, *, fmt='q3'):
    seqs = [torch.tensor(r['token_ids']) for r in records]
    store = StudentStore(base,pack,masks,patch,fmt=fmt,repacked=role=='cap3')
    start = previous if role=='cap2' else None
    features = stream(store,seqs,job/'student',identity,role,start)
    del store
    if role == 'cap2':
        model = h.Draft(base,keep,folded=True,packed_expert=draft_bank(pack) if fmt=='fitq_t3' else None)
        for r in features:
            logits,_ = h.draft_forward(model,r)
            r['prefix_ids'] = torch.cat((r['seed_id'].view(1), finite(logits[:-1]).argmax(1).cpu()))
        h.Draft.expert_weight.cache_clear()
        h.ds.DSpark.expert_weight.cache_clear()
        del model
        seqs = [torch.cat((s,r['prefix_ids'])) for s,r in zip(seqs,features,strict=True)]
    if role == 'cap3':
        teachers = [{k:r[k] for k in ('target_logits','top_ids','mass256')} for r in previous]
    else:
        teachers = stream(p.Store(base,kd.DEVICE),seqs,job/'teacher',identity,role)
    for j,(meta,s,r,t) in enumerate(zip(records,seqs,features,teachers,strict=True)):
        if role=='cap2':
            ids, mask = s[-5:], torch.ones(5,dtype=torch.bool)
        else:
            ids, mask = s, torch.tensor(meta['assistant_mask'])
            r['token_ids'] = ids
        r.update(t, teacher_ids=ids.clone(), assistant_mask=mask)
        folder = dest/meta['split']
        folder.mkdir(exist_ok=True)
        h.save_file({k:x.contiguous() for k,x in r.items()}, folder/f'{j:04}.safetensors',
                    metadata=dict(task_id=meta['task_id'], parent_sha256=parent, identity=identity))
