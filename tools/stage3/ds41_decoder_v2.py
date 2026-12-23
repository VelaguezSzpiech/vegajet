"""DS4.1-1214 text prefill suffix. One independent prefix per batch, no padding.
Frozen routing decisions and unweighted per-expert outputs come from student replay.
"""
import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from safetensors import safe_open

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'mri'))
from vj_paths import SOURCE as DEFAULT
INDEX = 'model.safetensors.index.json'
FP8, UE = torch.float8_e4m3fn, torch.float8_e8m0fnu
HEAD_ROWS = 2048
LAYERS = range(20, 40)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def finite(t):
    require(torch.isfinite(t).all().item(), 'nonfinite tensor or conversion overflow')
    return t


def blocks(x):
    m, n = x.shape
    require(not (m % 32 or n % 32), 'need complete 32x32 blocks')
    return x.reshape(m//32, 32, n//32, 32)


def dequant(q, s):
    b = blocks(q)
    require(q.dtype == FP8 and s.dtype == UE and s.shape == b.shape[::2], 'bad FP8 pair')
    e = s.view(torch.uint8)
    require(not (e == 255).any(), 'invalid UE8M0 exponent')
    scale = torch.exp2(e.float() - 127)
    return finite((b.float() * scale[:, None, :, None]).reshape(q.shape))


def normalized(x):
    b = blocks(x.float())
    peak = b.abs().amax((1, 3))
    # 448 == .875 * 2**9. Avoid log2 rounding just above a scale boundary.
    mant, power = torch.frexp(peak)
    exp = (power - 9 + (mant > .875).int()).clamp(-127, 127)
    exp = torch.where(peak == 0, 0, exp)
    scale = torch.exp2(exp.float())[:, None, :, None]
    return (b / scale).clamp(-448, 448), scale, exp


def requant(x):
    q, _, exp = normalized(finite(x))
    return q.reshape(x.shape).to(FP8), (exp + 127).byte().view(UE)


class _Round(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, fp8):
        if not fp8:
            return x.bfloat16().float()  # storage conversion only
        # No GPU float8 instructions required. E4M3FN has 3 fraction bits,
        # min normal 2^-6, subnormal spacing 2^-9; ties to even.
        z, scale, _ = normalized(x)
        _, e = torch.frexp(z)
        step = torch.exp2((e - 4).clamp_min(-9).float())
        return ((z / step).round() * step * scale).reshape_as(x)

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def ste_fp8_block32(x):
    return _Round.apply(x, True)


def ste_bf16(x):
    return _Round.apply(x, False)


@dataclass(frozen=True)
class Policy:
    rank: int = 16
    alpha: float = 32.
    head_rank: int = 0
    head_delta: bool = False
    gate_bias: bool = False

    def __post_init__(self):
        require(type(self.rank) is int and self.rank in (16, 32) and
                type(self.head_rank) is int and self.head_rank in (0, 16, 32) and
                type(self.head_delta) is bool and type(self.gate_bias) is bool and
                type(self.alpha) in (float,int) and math.isfinite(self.alpha) and self.alpha > 0
                and not (self.head_rank and self.head_delta), 'invalid adapter policy')

    def outputs(self):
        p = {'norm.weight': 'D'}
        if self.head_rank or self.head_delta:
            p['head.weight'] = 'AB' if self.head_rank else 'D'
        return p

    def metadata(self):
        return {'format': 'ds41-ste-v2', 'policy': json.dumps(vars(self), sort_keys=True)}


def factor_shapes(shape, kinds, rank):
    return {'D': shape} if kinds == 'D' else {'A': (rank, shape[1]), 'B': (shape[0], rank)}


def fold(w, alpha, *, A=None, B=None, D=None):
    # Master update and serialization use the same FP32 expression. Never
    # autocast the fold to a lower precision than the master parameters.
    with torch.autocast(w.device.type, enabled=False):
        return w.float() + (D if D is not None else (alpha / A.size(0)) * (B @ A))


class Adapters(nn.Module):
    def __init__(self, policy, selected, base, device):
        super().__init__()
        self.policy, self.selected = policy, selected
        self.params = nn.ParameterDict()
        for name, kinds in selected.items():
            rank = policy.head_rank if name == 'head.weight' else policy.rank
            for kind, size in factor_shapes(base[name].shape, kinds, rank).items():
                p = nn.Parameter(torch.zeros(size, device=device, dtype=torch.float32))
                if kind == 'A':
                    nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                self.params[self.tag(name, kind)] = p

    @staticmethod
    def tag(name, kind):
        return name.replace('.', '_')+'_'+kind

    def export(self, prefix=''):
        return {prefix+name+'.'+k: self.params[self.tag(name,k)].detach().cpu()
                for name, kinds in self.selected.items() for k in kinds}

    def effective(self, base, name, rows=slice(None)):
        w = base[name][rows]
        if name not in self.selected:
            return w
        factors = {k: self.params[self.tag(name,k)][slice(None) if k == 'A' else rows]
                   for k in self.selected[name]}
        x = fold(w, self.policy.alpha, **factors)
        if name in ('ffn.gate.bias', 'attn.attn_sink'):
            return x
        if 'A' in factors and name != 'head.weight':
            return ste_fp8_block32(x).to(w.dtype)
        return ste_bf16(x)


class Source:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.index = json.loads((self.path / INDEX).read_text())['weight_map']
        for f in set(self.index.values()):
            require(Path(f).name == f and f.endswith('.safetensors'), 'unsafe shard name')
        config = json.loads((self.path / 'config.json').read_text())
        q = config['quantization_config']
        c = self.c = SimpleNamespace(**config['text_config'])
        require(q['weight_block_size'] == [32, 32] and q['scale_fmt'] == 'ue8m0'
                and q['quant_method'] == 'fp8' and c.num_hidden_layers == 40
                and c.compress_ratios[20:40] == [1]*20 and c.kv_source_layer_ids[-1] == 20
                and not set(c.engram_layer_ids).intersection(LAYERS)
                and c.num_key_value_heads == c.n_shared_experts == 1
                and c.scoring_func == 'sqrtsoftplus' and c.norm_topk_prob
                and c.num_experts_per_tok > 1 and c.hidden_act == 'silu'
                and c.candidate_topk_blocks*c.candidate_block_size >= c.index_topk
                and c.head_dim >= c.qk_rope_head_dim > 0 and not c.qk_rope_head_dim % 2
                and not c.num_attention_heads % c.o_groups, 'unsupported DS41 config')

    def raw(self, key):
        with safe_open(self.path/self.index[key], framework='pt', device='cpu') as f:
            return f.get_tensor(key)

    def weight(self, key, expected=None):
        t = self.raw(key)
        require(expected is None or t.dtype == expected, 'storage mismatch: '+key)
        if t.dtype == FP8:
            return dequant(t, self.raw(key.removesuffix('weight')+'scale'))
        require(t.dtype in (torch.float32, torch.bfloat16), 'unexpected storage: '+key)
        return t


def targets(i, policy):
    # B5: leave both L20 KV paths frozen, including the window KV norm.
    lora = ['attn.wq_a', 'attn.wo_b'] + ['ffn.shared_experts.w'+str(j) for j in (1, 2, 3)]
    delta = ['attn_norm', 'ffn_norm', 'attn.q_norm', 'ffn.gate']
    if i != 20:
        lora.append('attn.wkv')
        delta.append('attn.kv_norm')
    out = {n+'.weight': ('AB' if n in lora else 'D') for n in lora+delta}
    out['attn.attn_sink'] = 'D'
    if policy.gate_bias:
        out['ffn.gate.bias'] = 'D'
    return out


def schema(c, i):
    d, h, k, g = c.hidden_size, c.hc_mult, c.head_dim, c.o_groups
    a, r, o = c.num_attention_heads, c.q_lora_rank, c.o_lora_rank
    m, z = c.moe_intermediate_size, (2+h)*h
    shapes = {'attn.wq_a': (r, d), 'attn.wq_b': (a*k, r), 'attn.wkv': (k, d),
              'attn.q_norm': (r,), 'attn.kv_norm': (k,), 'attn.wo_a': (g*o, a*k//g),
              'attn.wo_b': (d, g*o), 'ffn.shared_experts.w1': (m, d),
              'ffn.shared_experts.w3': (m, d), 'ffn.shared_experts.w2': (d, m),
              'ffn.gate': (c.n_routed_experts, d), 'attn_norm': (d,), 'ffn_norm': (d,)}
    if i == 20:
        shapes.update({'attn.compressor.wkv': (k, d), 'attn.compressor.norm': (k,)})
    out = {n+'.weight': s for n, s in shapes.items()}
    out['attn.attn_sink'] = (a,)
    for sub in ('attn', 'ffn'):
        out.update({f'hc_{sub}_fn': (z, h*d), f'hc_{sub}_scale': (3,), f'hc_{sub}_base': (z,)})
    return out


def frequencies(c):
    n, base, y = c.qk_rope_head_dim, c.compress_rope_theta, c.rope_scaling
    def cutoff(beta):
        return n*math.log(y['original_max_position_embeddings']/(2*math.pi*beta))/(2*math.log(base))
    lo = max(0, math.floor(cutoff(y['beta_fast'])))
    hi = min(n-1, math.ceil(cutoff(y['beta_slow'])))
    j = torch.arange(n//2).float()
    ramp = ((j-lo)/max(hi-lo, 1e-3)).clamp(0, 1)
    return base**(-2*j/n)*(1-ramp+ramp/y['factor'])


def rotate(x, angle):
    n = angle.shape[-1]*2
    a, b = x[..., -n:].float().unflatten(-1, (-1, 2)).unbind(-1)
    if x.ndim == 3:
        angle = angle[:, None, :]
    cs, sn = angle.cos(), angle.sin()
    tail = torch.stack((a*cs-b*sn, a*sn+b*cs), -1).flatten(-2)
    return torch.cat((x[..., :-n], tail.to(x.dtype)), -1)


def rms(x, w, eps):
    y = x.float()
    return (y*torch.rsqrt(y.square().mean(-1, keepdim=True)+eps)*w.float()).to(x.dtype)


def collapse(x, pre):
    return (x.float()*pre[..., None]).sum(1).to(x.dtype)


class Block(nn.Module):
    def __init__(self, source, i, device, dtype, policy):
        super().__init__()
        self.c, self.i = source.c, i
        self.prefix = f'layers.{i}.'
        self.base = {}
        selected = targets(i, policy) if policy else {}
        shapes = schema(self.c, i)
        if 'ffn.gate.bias' in selected:
            shapes['ffn.gate.bias'] = (self.c.n_routed_experts,)
        for name, shape in shapes.items():
            key = self.prefix+name
            expected = None
            if name in selected:
                expected = FP8 if selected[name] == 'AB' else torch.bfloat16
                if name in ('ffn.gate.bias', 'attn.attn_sink'):
                    expected = torch.float32
            w = source.weight(key, expected)
            require(w.shape == shape, key+' shape')
            precision = torch.float32 if w.ndim == 1 or name.startswith('hc_') or name == 'ffn.gate.weight' else dtype
            converted = finite(w.to(dtype=precision))
            if selected.get(name) == 'AB':
                require(torch.equal(w, converted.float()), 'lossy frozen FP8 base: '+key)
            self.base[name] = converted.to(device)
        self.adapters = Adapters(policy, selected, self.base, device)

    def weight(self, name):
        return self.adapters.effective(self.base, name+'.weight')

    def proj(self, name, x):
        return F.linear(x, self.weight(name))

    def norm(self, name, x):
        return rms(x, self.weight(name), self.c.rms_norm_eps)

    def mixes(self, x, sub):
        h, eps = self.c.hc_mult, self.c.hc_eps
        key = 'hc_'+sub+'_'
        with torch.autocast(x.device.type, enabled=False):
            y = x.flatten(1).float()
            z = F.linear(y, self.base[key+'fn'])*torch.rsqrt(y.square().mean(-1, True)+self.c.rms_norm_eps)
            scales = self.base[key+'scale']
            z = torch.cat([part*scales[j] for j, part in enumerate(z.split([h,h,h*h], -1))], -1)
            pre, post, comb = (z+self.base[key+'base']).split([h,h,h*h], -1)
            comb = comb.view(-1, h, h).softmax(-1)+eps
            for j in range(self.c.hc_sinkhorn_iters):
                if j:
                    comb = comb/(comb.sum(-1, True)+eps)
                comb = comb/(comb.sum(-2, True)+eps)
            residual = torch.bmm(comb.transpose(1, 2), x.float())
            return pre.sigmoid()+eps, 2*post.sigmoid(), residual

    def attention(self, x, latent, angle, mask):
        c, t = self.c, len(x)
        q = self.proj('attn.wq_b', self.norm('attn.q_norm', self.proj('attn.wq_a', x)))
        q = rotate(q.view(t, c.num_attention_heads, c.head_dim), angle)
        kv = rotate(self.norm('attn.kv_norm', self.proj('attn.wkv', x)), angle)
        if self.i == 20:
            latent = rotate(self.norm('attn.compressor.norm', self.proj('attn.compressor.wkv', x)), angle)
        bank = torch.cat((kv, latent))
        # Flatten heads into the row dimension; do not replicate the KV bank per head.
        scores = F.linear(q.flatten(0, 1), bank).view(t, c.num_attention_heads, 2*t).float()
        scores = (scores * c.head_dim**-0.5).masked_fill(mask[:, None], -torch.inf)
        sink = self.adapters.effective(self.base, 'attn.attn_sink')[None, :, None].expand(t, -1, 1)
        prob = torch.cat((scores, sink), -1).softmax(-1)[..., :-1]
        out = (prob.to(x.dtype).flatten(0, 1) @ bank).view_as(q)
        out = rotate(out, -angle).reshape(t, c.o_groups, -1)
        w = self.weight('attn.wo_a').view(c.o_groups, c.o_lora_rank, -1)
        out = torch.einsum('tgd,grd->tgr', out, w)
        return self.proj('attn.wo_b', out.flatten(1)), latent

    def ffn(self, x, ids, experts):
        l = self.c.swiglu_limit
        gate = self.proj('ffn.shared_experts.w1', x).float().clamp(max=l)
        up = self.proj('ffn.shared_experts.w3', x).float().clamp(-l, l)
        shared = self.proj('ffn.shared_experts.w2', (F.silu(gate)*up).to(x.dtype))
        with torch.autocast(x.device.type, enabled=False):
            scores = F.softplus(F.linear(x.float(), self.weight('ffn.gate'))).clamp_min(1e-30).sqrt()
            p = scores.gather(1, ids)
            p = p*self.c.routed_scaling_factor/(p.sum(-1, True)+1e-20)
            if 'ffn.gate.bias' in self.base and torch.is_grad_enabled():
                # Text correction bias changes selection ONLY. Never add it to
                # replay mixture weights. Opt-in soft selection surrogate for
                # the bias alone; unseen expert outputs cannot be recovered.
                bias = self.adapters.effective(self.base, 'ffn.gate.bias')
                soft = (scores.detach()+bias).softmax(-1).gather(1, ids)
                p = p + (soft-soft.detach()) * self.c.routed_scaling_factor
            routed = (experts.float()*p[..., None]).sum(1)
        return (shared.float()+routed).to(x.dtype)

    def forward(self, x, pre, latent, angle, mask, ids, experts):
        for sub in ('attn', 'ffn'):
            nxt, post, residual = self.mixes(x, sub)
            y = self.norm(sub+'_norm', collapse(x, pre))
            if sub == 'attn':
                y, latent = self.attention(y, latent, angle, mask)
            else:
                y = self.ffn(y, ids, experts)
            x = (residual + post[..., None]*y[:, None]).to(x.dtype)
            pre = nxt
        return x, pre, latent


class Decoder(nn.Module):
    """Construct directly on the destination device; only adapters are state_dict parameters."""
    def __init__(self, path=DEFAULT, device='cpu', adapters=True, policy=Policy()):
        super().__init__()
        src = Source(path)
        self.c = c = src.c
        self.device = torch.device(device)
        self.dtype, self.policy = torch.float16, policy
        self.layers = nn.ModuleList(Block(src, i, self.device, self.dtype, policy if adapters else None) for i in LAYERS)
        # Preserve BF16 storage until folding; only feed FP16 to head GEMMs.
        self.base = {k: src.raw(k).to(device) for k in ('norm.weight', 'head.weight')}
        require(self.base['norm.weight'].shape == (c.hidden_size,) and
                self.base['head.weight'].shape == (c.vocab_size, c.hidden_size) and
                all(w.dtype == torch.bfloat16 for w in self.base.values()), 'head shape/dtype')
        self.output = Adapters(policy, policy.outputs() if adapters else {}, self.base, device)
        self.freq = frequencies(c).to(device)

    def export(self):
        out = self.output.export()
        for layer in self.layers:
            out.update(layer.adapters.export(layer.prefix))
        return out

    def hidden(self, capture):
        c = self.c
        x, pre, ids, experts = [capture[k].detach() for k in ('hidden', 'pre_mix', 'ids', 'experts')]
        t, d, h, k = len(x), c.hidden_size, c.hc_mult, c.num_experts_per_tok
        require(0 < t <= min(512, c.index_topk) and x.shape == (t,h,d) and pre.shape == (t,h), 'L19 boundary')
        require(ids.shape == (20,t,k) and ids.dtype in (torch.int32, torch.int64)
                and experts.shape == (20,t,k,d) and ids.min() >= 0 and ids.max() < c.n_routed_experts
                and ids.sort().values.diff().ne(0).all(), 'invalid student expert replay')
        x = x.to(self.device, self.dtype)
        pre = pre.to(self.device, torch.float32)
        ids = ids.to(self.device, torch.long)
        experts = experts.to(self.device, self.dtype)
        pos = torch.arange(t, device=self.device)
        angle = pos[:, None]*self.freq
        age = pos[:, None] - pos[None, :]
        mask = torch.cat(((age < 0) | (age >= c.sliding_window), age < 0), 1)
        latent = None
        for j, layer in enumerate(self.layers):
            args = (x, pre, latent, angle, mask, ids[j], experts[j])
            if self.training and torch.is_grad_enabled():
                x, pre, latent = checkpoint(layer, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                x, pre, latent = layer(*args)
        norm = self.output.effective(self.base, 'norm.weight')
        return rms(collapse(x, pre), norm, c.rms_norm_eps)

    def head_chunk(self, x, start):
        w = self.output.effective(self.base, 'head.weight', slice(start,start+HEAD_ROWS))
        return F.linear(x, w.half())

    def forward(self, capture):
        x = self.hidden(capture)
        parts = []
        for start in range(0, self.c.vocab_size, HEAD_ROWS):
            if self.training and torch.is_grad_enabled():
                part = checkpoint(self.head_chunk, x, start, use_reentrant=False, preserve_rng_state=False)
            else:
                part = self.head_chunk(x, start)
            parts.append(part)
        return torch.cat(parts, -1).float()

    @torch.no_grad()
    def preview(self, capture):
        return self(capture)
