"""DS41 teacher replay primitives used by capture and the tiny CPU fixtures."""
import time
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import struct
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, Regex, normalizers
from sympy import nextprime

INDEX = 'model.safetensors.index.json'
FP8, UE = torch.float8_e4m3fn, torch.float8_e8m0fnu
DT = dict(F8_E4M3=FP8, F8_E8M0=UE, I8=torch.int8, F32=torch.float32, BF16=torch.bfloat16)
N, TOP, UNIFORM = 384, 6, 136


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def finite(t):
    require(torch.isfinite(t).all().item(), 'nonfinite tensor or FP16 overflow')
    return t


def atomic(path, obj):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=1, allow_nan=False) + '\n')
    temp.replace(path)


def validate_config(cfg, tiny):
    c = SimpleNamespace(**cfg['text_config'])
    q = cfg['quantization_config']
    require(q['quant_method'] == 'fp8' and q['expert_dtype'] == 'fp4' and q['scale_fmt'] == 'ue8m0'
            and q['weight_block_size'] == [32, 32] and c.scoring_func == 'sqrtsoftplus'
            and c.norm_topk_prob and c.hidden_act == 'silu' and c.n_shared_experts == c.num_key_value_heads == 1
            and (c.n_routed_experts, c.num_experts_per_tok, c.hc_mult) == (N, TOP, 4)
            and (c.routed_scaling_factor, c.swiglu_limit, c.rms_norm_eps, c.compress_rope_theta) == (1.5, 10., 1e-20, 160000)
            and c.rope_theta == 10000 and c.rope_scaling['factor'] == 16
            and c.rope_scaling['original_max_position_embeddings'] == 65536 and getattr(c, 'gate_temp', 1.) == 1.
            and c.candidate_topk_blocks*c.candidate_block_size >= c.index_topk == 512, 'unsupported quant/router/config')
    if tiny:
        require(c.num_hidden_layers in (2, 4) and (c.hidden_size, c.moe_intermediate_size) == (64, 64), 'test fixture only')
    else:
        require((c.num_hidden_layers, c.hidden_size, c.moe_intermediate_size, c.vocab_size) == (40, 5120, 2304, 129280)
                and (c.num_attention_heads, c.head_dim, c.qk_rope_head_dim, c.q_lora_rank, c.o_lora_rank, c.o_groups)
                == (64, 512, 64, 1280, 1024, 8) and c.compress_ratios[:40] == [0, 0]+[2]*18+[1]*20
                and c.kv_source_layer_ids == [2, 8, 14, 20] and c.engram_layer_ids == [1, 14]
                and c.engram_compressed_vocab_size == 99092 and c.sliding_window == 128, 'expected DS41 1214')
    return c


def schema(c, i):
    d, m, h, a, k = c.hidden_size, c.moe_intermediate_size, c.hc_mult, c.num_attention_heads, c.head_dim
    r, g, o = c.q_lora_rank, c.o_groups, c.o_lora_rank
    shapes = {'attn.wq_a.weight': (r, d), 'attn.wq_b.weight': (a*k, r), 'attn.wkv.weight': (k, d),
              'attn.q_norm.weight': (r,), 'attn.kv_norm.weight': (k,), 'attn.wo_a.weight': (g*o, a*k//g),
              'attn.wo_b.weight': (d, g*o), 'attn.attn_sink': (a,), 'ffn.gate.weight': (N, d),
              'ffn.gate.bias': (N,), 'attn_norm.weight': (d,), 'ffn_norm.weight': (d,)}
    for j in (1, 2, 3):
        shapes[f'ffn.shared_experts.w{j}.weight'] = (d, m) if j == 2 else (m, d)
    for part in ('attn', 'ffn'):
        shapes.update({f'hc_{part}_fn': ((h+2)*h, h*d), f'hc_{part}_scale': (3,), f'hc_{part}_base': ((h+2)*h,)})
    if i in c.kv_source_layer_ids:
        shapes['attn.compressor.wkv.weight'] = (k, d)
        shapes['attn.compressor.norm.weight'] = (k,)
        if c.compress_ratios[i] > 1:
            shapes['attn.compressor.wgate.weight'] = (k, d)
    if i in c.engram_layer_ids:
        shapes['engram.q_weight'] = shapes['engram.k_weight'] = (h, d)
        shapes['engram.wkv.weight'] = ((1+h)*d, c.engram_head_dim*c.engram_n_heads*(c.engram_max_ngram_size-1))
    return shapes


def storage(name):
    if name.startswith('hc_') or name in ('ffn.gate.bias', 'attn.attn_sink'):
        return 'F32'
    if 'norm' in name or name.startswith(('ffn.gate.', 'attn.compressor.', 'engram.q_', 'engram.k_')):
        return 'BF16'
    return 'F8_E4M3'


class Store:
    def __init__(self, base, device, tiny=False):
        self.base, self.device = base, device
        self.c = validate_config(json.loads((base/'config.json').read_text()), tiny)
        index = json.loads((base/INDEX).read_text())['weight_map']
        self.meta, self.reads = {}, set()
        names = set(index.values())
        require(tiny or len(names) == 48, 'missing 1214 shards')
        for name in sorted(names):
            require(Path(name).name == name and name.endswith('.safetensors'), 'bad shard name')
            path = base/name
            with path.open('rb') as f:
                size, = struct.unpack('<Q', f.read(8))
                require(0 < size < 100_000_000, 'bad header size')
                header = json.loads(f.read(size))
            end = path.stat().st_size - size - 8
            ranges = []
            for key, entry in header.items():
                if key == '__metadata__':
                    continue
                lo, hi = entry['data_offsets']
                require(index.get(key) == name and 0 <= lo < hi <= end, key+' offset/index')
                ranges.append((lo, hi))
                self.meta[key] = (path, 8+size+lo, hi-lo, tuple(entry['shape']), entry['dtype'])
            cursor = 0
            for lo, hi in sorted(ranges):
                require(lo == cursor, name+' payload overlap/gap')
                cursor = hi
            require(cursor == end, name+' trailing bytes')
        require(self.meta.keys() == index.keys(), 'incomplete index')
        self.preflight()
        mag = [0., .5, 1., 1.5, 2., 3., 4., 6.]
        self.lut = torch.tensor(mag + [-v for v in mag], device=device)

    def preflight(self):
        def check(key, shape, dtype):
            size = math.prod(shape)*DT[dtype].itemsize
            require(self.meta[key][2:] == (size, shape, dtype), key+' shape/dtype/size')
        c = self.c
        d, m = c.hidden_size, c.moe_intermediate_size
        check('embed.weight', (c.vocab_size, d), 'BF16')
        for i in range(c.num_hidden_layers):
            p = f'layers.{i}.'
            for key, shape in schema(c, i).items():
                code = storage(key)
                check(p+key, shape, code)
                if code == 'F8_E4M3':
                    check(p+key[:-6]+'scale', (shape[0]//32, shape[1]//32), 'F8_E8M0')
            if i in c.engram_layer_ids:
                n = c.engram_num_embeddings[c.engram_layer_ids.index(i)]
                check(p+'engram.embed.weight', (n, c.engram_head_dim), 'F8_E4M3')
                check(p+'engram.embed.scale', (n, c.engram_head_dim//32), 'F8_E8M0')
            for e in range(N):
                for j, (a, b) in enumerate(((m, d), (d, m), (m, d)), 1):
                    name = p+f'ffn.experts.{e}.w{j}.'
                    check(name+'weight', (a, b//2), 'I8')
                    check(name+'scale', (a, b//32), 'F8_E8M0')

    def raw(self, key, rows=None):
        require(key not in self.reads, 'repeated source tensor: '+key)
        self.reads.add(key)
        path, pos, _, shape, code = self.meta[key]
        dtype = DT[code]
        raw = np.memmap(path, mode='r', offset=pos, shape=(*shape, dtype.itemsize), dtype=np.uint8)
        data = raw.copy() if rows is None else raw[rows.numpy()]
        return torch.from_numpy(data).view(dtype).squeeze(-1)

    def pair(self, key, rows=None):
        w, s = self.raw(key+'weight', rows), self.raw(key+'scale', rows)
        require(s.dtype == UE and not (s.view(torch.uint8) == 255).any(), key+' invalid UE8M0')
        return w, s

    def load(self, key):
        if self.meta[key][-1] == 'F8_E4M3':
            return decode8(*self.pair(key[:-6]), self.device)
        t = self.raw(key)
        wide = t.ndim == 1 or key.endswith(('engram.q_weight', 'engram.k_weight'))
        return finite(t.float() if wide else t.half()).to(self.device)

    def decode4(self, pair):
        w, s = pair
        b = w.view(torch.uint8).to(self.device)
        code = torch.stack((b & 15, b >> 4), -1).flatten(1)
        scale = torch.exp2(s.view(torch.uint8).to(self.device).float()-127)
        return (self.lut[code.long()].view(*s.shape, 32)*scale[..., None]).flatten(1)


def decode8(w, s, device):
    # Float8 conversion stays on the host. Use the same block layout for generated overlays.
    a, b = w.shape
    scale = torch.exp2(s.view(torch.uint8).to(device).float()-127)
    z = w.half().to(device).view(a//32, 32, b//32, 32)
    return finite((z*scale[:, None, :, None]).reshape(a, b).half())


def engram_hashes(base, c, seqs):
    """Text-only Engram prefill, with fresh left padding per independent window."""
    if not c.engram_layer_ids:
        return []
    tok = Tokenizer.from_file(str(base/'tokenizer.json'))
    norm = normalizers.Sequence([normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(),
        normalizers.Lowercase(), normalizers.Replace(Regex(r'[ \t\r\n]+'), ' '),
        normalizers.Replace(Regex('^ $'), '\ue000'), normalizers.Strip(), normalizers.Replace('\ue000', ' ')])
    vocab, lookup = {}, []
    for j in range(tok.get_vocab_size()):
        text = tok.decode([j], skip_special_tokens=False)
        key = tok.id_to_token(j) if '\ufffd' in text else (norm.normalize_str(text) or text)
        lookup.append(vocab.setdefault(key, len(vocab)))
    require(len(vocab) == c.engram_compressed_vocab_size, 'tokenizer/Engram mismatch')
    lookup = torch.tensor(lookup)
    pad = int(lookup[c.engram_pad_token_id])
    bound = np.iinfo(np.int64).max // len(vocab) // 2
    result, prime = [], c.engram_vocab_size-1
    for i, size in zip(c.engram_layer_ids, c.engram_num_embeddings, strict=True):
        n = c.engram_max_ngram_size
        mult = np.random.default_rng(10007*i).integers(0, bound, size=n, dtype=np.int64)*2+1
        moduli = []
        for _ in range((n-1)*c.engram_n_heads):
            prime = int(nextprime(prime))
            moduli.append(prime)
        require(sum(moduli) == size, 'bad Engram table size')
        offsets = torch.tensor([0]+moduli[:-1]).cumsum(0)
        mods = torch.tensor(moduli).view(n-1, -1)
        layer = []
        for seq in seqs:
            x = lookup[seq]
            h, cols = x*int(mult[0]), []
            for shift in range(1, n):
                prev = F.pad(x, (shift, 0), value=pad)[:len(x)]
                h = h ^ (prev*int(mult[shift]))
                cols.append(h[:, None] % mods[shift-1])
            layer.append(torch.cat(cols, 1)+offsets)
        result.append(layer)
    return result


def act(x, compressed=False):
    """FP8 activation emulation (compressed KV uses E2M1 with E4M3 scales)."""
    def e4(z):
        step = torch.exp2(z.abs().clamp_min(2**-6).log2().floor()-3)
        return ((z/step).round()*step).clamp(-448, 448)
    z = x.float().unflatten(-1, (-1, 16 if compressed else 32))
    peak = z.abs().amax(-1, True)
    if compressed:
        scale = e4(peak.clamp_min(6*2**-9)/6)
        a = (z/scale).abs()
        step = torch.where(a < 2, .5, torch.where(a < 4, 1., 2.))
        q = ((a/step).round()*step).clamp_max(6).copysign(z)
    else:
        scale = torch.exp2((peak.clamp_min(1e-4)/448).log2().ceil())
        q = e4(z/scale)
    return (q*scale).flatten(-2).half()


def project(x, w):
    require(x.dtype == torch.float16 and w.dtype in (torch.float16, torch.float32), 'projection precision')
    return F.linear(x, w.half())


def rotate(x, angle):
    n = angle.shape[-1]*2
    a, b = x[..., -n:].float().unflatten(-1, (-1, 2)).unbind(-1)
    if x.ndim == 3:
        angle = angle[:, None, :]
    cs, sn = angle.cos(), angle.sin()
    tail = torch.stack((a*cs-b*sn, a*sn+b*cs), -1).flatten(-2)
    return torch.cat((x[..., :-n], tail.half()), -1)


def frequencies(c, compressed):
    n = c.qk_rope_head_dim
    j = torch.arange(n//2).float()
    if not compressed:
        return c.rope_theta**(-2*j/n)
    base, y = c.compress_rope_theta, c.rope_scaling
    def cutoff(beta):
        return n*math.log(y['original_max_position_embeddings']/(2*math.pi*beta))/(2*math.log(base))
    lo = max(0, math.floor(cutoff(y['beta_fast'])))
    hi = min(n-1, math.ceil(cutoff(y['beta_slow'])))
    ramp = ((j-lo)/max(hi-lo, 1e-3)).clamp(0, 1)
    return base**(-2*j/n)*(1-ramp+ramp/y['factor'])


def route(y, gate, bias, keep=None):
    score = F.softplus(finite(project(y, gate)).float()).sqrt()
    rank = score+bias
    if keep is None:
        ids = rank.topk(TOP).indices
    else:
        cols = torch.tensor(keep, device=y.device)
        ids = cols[rank[:, cols].topk(TOP).indices]
    p = score.gather(1, ids)
    return ids, p/(p.sum(1, True)+1e-20)*1.5


def hidden(x, weights):
    gate = project(x, weights[0]).float().clamp(max=10.)
    up = project(x, weights[2]).float().clamp(-10., 10.)
    return F.silu(gate)*up


def collapse(x, pre):
    return (x.float()*pre[..., None]).sum(1).half()


class Layer:
    def __init__(self, store, i, hashes, cache):
        self.store, self.c, self.i, self.device = store, store.c, i, store.device
        self.prefix = f'layers.{i}.'
        self.bank = {} if cache else None
        self.base = {k: store.load(self.prefix+k) for k in schema(self.c, i)}
        self.r = self.c.compress_ratios[i]
        self.freq = frequencies(self.c, self.r).to(self.device)
        self.lookup = None
        if i in self.c.engram_layer_ids:
            hs = hashes[self.c.engram_layer_ids.index(i)]
            rows, inv = torch.cat(hs).unique(return_inverse=True)
            w, s = store.pair(self.prefix+'engram.embed.', rows)
            table = torch.empty_like(w, dtype=torch.half)
            for z, e, dest in zip(w.split(16384), s.split(16384), table.split(16384)):
                scale = torch.exp2(e.view(torch.uint8).float()-127)
                dest.copy_(finite((z.float().view(*e.shape, 32)*scale[..., None]).flatten(1).half()))
            self.lookup = table, inv.split(list(map(len, hs)))

    def read_expert(self, e):
        return [self.store.pair(self.prefix+f'ffn.experts.{e}.w{j}.') for j in (1, 2, 3)]

    def weights(self, e, master=False, raw=None):
        if self.bank is not None and e in self.bank:
            raw = self.bank[e]
        else:
            if raw is None:
                raw = self.read_expert(e)
            if self.bank is not None:
                self.bank[e] = raw
        if master:
            return [finite(self.store.decode4(p)) for p in raw]
        return [finite(self.store.decode4(p).half()) for p in raw]

    def linear(self, name, x):
        key = name+'.weight'
        return project(act(x) if storage(key) == 'F8_E4M3' else x, self.base[key])

    def norm(self, name, x):
        y = x.float()
        return (y*torch.rsqrt(y.square().mean(-1, True)+self.c.rms_norm_eps)*self.base[name+'.weight']).half()

    def mixes(self, x, part):
        h, eps = self.c.hc_mult, self.c.hc_eps
        key = 'hc_'+part+'_'
        y = x.flatten(1)
        z = project(y, self.base[key+'fn']).float()*torch.rsqrt(y.float().square().mean(-1, True)+self.c.rms_norm_eps)
        scales = self.base[key+'scale']
        split = [h, h, h*h]
        z = torch.cat([v*scales[j] for j, v in enumerate(z.split(split, -1))], -1)
        pre, post, comb = (z+self.base[key+'base']).split(split, -1)
        comb = comb.view(-1, h, h).softmax(-1)+eps
        for j in range(self.c.hc_sinkhorn_iters):
            if j:
                comb = comb/(comb.sum(-1, True)+eps)
            comb = comb/(comb.sum(-2, True)+eps)
        # Four-way FP32 residual reduction, not a low-precision matrix multiply.
        residual = sum(comb[:, j, :, None]*x[:, j, None, :].float() for j in range(h))
        return pre.sigmoid()+eps, 2*post.sigmoid(), residual

    def engram(self, x, j):
        table, ids = self.lookup
        inp = table[ids[j]].flatten(1).to(self.device)
        kv = self.linear('engram.wkv', inp).float()
        key, v = kv.split([x.size(1)*x.size(2), x.size(2)], -1)
        h, key = x.float(), key.view_as(x)
        eps = self.c.rms_norm_eps
        r = (h.square().mean(-1)+eps).rsqrt()*(key.square().mean(-1)+eps).rsqrt()
        dot = (h*(self.base['engram.q_weight']*self.base['engram.k_weight'])*key).sum(-1)*r*x.size(-1)**-.5
        gate = dot.abs().clamp_min(1e-6).sqrt().copysign(dot).sigmoid()
        return (h+gate[..., None]*v[:, None]).half()

    def attention(self, x, latent):
        c, t, r = self.c, len(x), self.r
        pos = torch.arange(t, device=self.device)
        angle = pos[:, None]*self.freq
        q = self.linear('attn.wq_b', self.norm('attn.q_norm', self.linear('attn.wq_a', x)))
        q = rotate(q.view(t, c.num_attention_heads, c.head_dim), angle)
        bank = act(rotate(self.norm('attn.kv_norm', self.linear('attn.wkv', x)), angle))
        age = pos[:, None]-pos[None, :]
        mask = (age < 0) | (age >= c.sliding_window)
        if r:
            n = t//r
            if self.i in c.kv_source_layer_ids:
                latent = self.linear('attn.compressor.wkv', x[:n*r])
                if r > 1:
                    gate = self.linear('attn.compressor.wgate', x[:n*r]).float().view(n, r, c.head_dim)
                    latent = (latent.float().view_as(gate)*gate.softmax(1)).sum(1).half()
                if n:
                    latent = act(rotate(self.norm('attn.compressor.norm', latent), angle[:n*r:r]), True)
            require(latent is not None and latent.shape == (n, c.head_dim), 'KV source mismatch')
            # At <=512 positions every completed compressed group is eligible.
            mask = torch.cat((mask, (pos[:n]+1)*r > pos[:, None]+1), 1)
            bank = torch.cat((bank, latent))
        scores = project(q.flatten(0, 1), bank).view(t, c.num_attention_heads, -1).float()
        scores = (scores*c.head_dim**-.5).masked_fill(mask[:, None], -torch.inf)
        sink = self.base['attn.attn_sink'][None, :, None].expand(t, -1, 1)
        prob = torch.cat((scores, sink), -1).softmax(-1)[..., :-1]
        out = (prob.half().flatten(0, 1) @ bank).view_as(q)
        out = act(rotate(out, -angle).view(t, c.o_groups, -1))
        w = self.base['attn.wo_a.weight'].view(c.o_groups, c.o_lora_rank, -1)
        out = torch.bmm(out.transpose(0, 1), w.transpose(1, 2)).transpose(0, 1)
        return self.linear('attn.wo_b', out.flatten(1)), latent

    def prepare(self, states):
        batch = []
        shared = [self.base[f'ffn.shared_experts.w{j}.weight'] for j in (1, 2, 3)]
        for j, s in enumerate(states):
            x = s.x.to(self.device)
            if self.lookup is not None:
                x = self.engram(x, j)
            nxt, post, res = self.mixes(x, 'attn')
            latent = None if s.latent is None else s.latent.to(self.device)
            a, kv = self.attention(self.norm('attn_norm', collapse(x, s.pre.to(self.device))), latent)
            s.latent = None if kv is None else kv.cpu()
            x = (res+post[..., None]*a[:, None]).half()
            s.x = x.cpu()
            y = finite(self.norm('ffn_norm', collapse(x, nxt)))
            ids, p = route(y, self.base['ffn.gate.weight'], self.base['ffn.gate.bias'])
            v = project(act(hidden(act(y), shared).half()), shared[1])
            batch.append((y.cpu(), ids.cpu(), p.cpu(), v.cpu()))
        self.lookup = None
        x, ids, p, shared = map(torch.cat, zip(*batch))
        return SimpleNamespace(x=x, ids=ids, p=finite(p), shared=shared)

    def expert_batches(self, ids):
        # Only the worker reads host tensors. Preserve sorted expert and tile order.
        active = [(e, ix) for e, ix in enumerate(grouped(ids)) if len(ix)]
        self.read_wait = 0.
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self.read_expert, active[0][0])
            for j, (e, slots) in enumerate(active):
                t = time.monotonic()
                raw = future.result()
                self.read_wait += time.monotonic()-t
                if j+1 < len(active):
                    future = pool.submit(self.read_expert, active[j+1][0])
                yield slots, self.weights(e, raw=raw)

    def evaluate(self, b, states, *, collect=True):
        if collect:
            b.norms = torch.empty_like(b.p)
        b.target = torch.zeros_like(b.x, dtype=torch.float32)
        for slots, w in self.expert_batches(b.ids):
            for idx in slots.split(512):
                rows = idx//TOP
                p = b.p.flatten()[idx].to(self.device)
                h = hidden(act(b.x[rows].to(self.device)), w)
                # Nonlinear activation quantization: unweighted REAP and weighted teacher differ.
                if collect:
                    u = project(act(h.half()), w[1])
                    b.norms.view(-1)[idx] = torch.linalg.vector_norm(u.float(), dim=1).cpu()
                v = project(act((h*p[:, None]).half()), w[1])
                b.target[rows] += v.float().cpu()
            del w
        finite(b.target.add_(b.shared))
        for s, y in zip(states, b.target.split([len(s.x) for s in states])):
            pre, post, res = self.mixes(s.x.to(self.device), 'ffn')
            s.x = finite((res+post[..., None]*y.half().to(self.device)[:, None]).half()).cpu()
            s.pre = pre.cpu()


def grouped(ids):
    flat = ids.flatten()
    return flat.argsort(stable=True).split(flat.bincount(minlength=N).tolist())


def initial(store, seqs):
    rows, inv = torch.cat(seqs).unique(return_inverse=True)
    emb = finite(store.raw('embed.weight', rows).half())
    states = []
    for idx in inv.split(list(map(len, seqs))):
        pre = torch.zeros(len(idx), store.c.hc_mult)
        pre[:, 0] = 1
        states.append(SimpleNamespace(x=emb[idx, None].repeat(1, store.c.hc_mult, 1), pre=pre, latent=None))
    return states
