#!/usr/bin/env python3
"""Healing core. Production entry point is run_stage3b_gpu.sh."""
import argparse
from collections import Counter
from functools import lru_cache
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'mri'))
from vj_paths import STAGE3 as ROOT
sys.dont_write_bytecode = True
os.environ['TMPDIR'] = str(ROOT)

import torch
import kd
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.overrides import TorchFunctionMode
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import ds41_decoder_v2 as v
from ds41_decoder_v2 import require, finite
import merge_kllora_v2 as merge
import train_dspark_kd as ds
import merge_dspark as mtp
import w4_scale_kd as w4

# Only allow pack writes inside the active Stage 3 workspace.
import pack_provenance as lineage
lineage.LANE = ROOT
Pack = lineage.Pack
HEAD = 'head.weight'
SHARED = tuple(f'layers.39.ffn.shared_experts.w{i}.weight' for i in (1, 2, 3))
STAGES = ('native', 'draft', 'scales')
PACK_FILES = ('pack.idx', 'pack-0000.vjdata', 'pack_lineage.json')


def local(path):
    p = Path(path).resolve()
    require(ROOT in p.parents, 'inputs and outputs must be inside the Stage 3 workspace')
    return p


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def tensor_sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()


def publish(path, obj):
    data = json.dumps(obj, indent=2, allow_nan=False, sort_keys=True)+'\n'
    with path.open('x') as f:
        f.write(data)
    return sha(path)


def files(root, names):
    out = {}
    for name in sorted(names):
        path = root/name
        require(path.is_file() and not path.is_symlink() and local(path).parent == root, 'unsafe '+name)
        out[name] = sha(path)
    return out


def base_id(base):
    src = v.Source(local(base))
    for name in set(src.index.values()):
        with safe_open(local(base/name), framework='pt', device='cpu') as f:
            require(set(f.keys()) == {k for k, s in src.index.items() if s == name}, 'index/header mismatch')
    return digest(files(base, {*src.index.values(), v.INDEX, 'config.json'}))


class Projections(TorchFunctionMode):
    """The reference HC and router use FP32 linear/bmm. Cast their GEMMs too.
    FP32 master B@A folds, reductions, softmax, and stableKL stay FP32.
    """
    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func in (F.linear, torch.bmm) and args[0].dtype == torch.float32:
            require(len(args) == 2 and args[1].dtype == torch.float32 and not kwargs, 'unexpected projection')
            return func(args[0].half(), args[1].half()).float()
        return func(*args, **(kwargs or {}))


class Audit(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.count = Counter()
        self.devices = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func._schema.name.split('::')[-1] in {
                'mm', 'mv', 'bmm', 'addmm', 'baddbmm', 'addmv', 'matmul', 'linear', '_scaled_mm',
                'addbmm', 'dot', 'vdot', 'addr', '_addmm_activation', 'addmm_', 'baddbmm_'}:
            for x in (*args, *(kwargs or {}).values()):
                if isinstance(x, torch.Tensor):
                    require(x.device.type in ('cpu', kd.DEVICE.type) and x.dtype in (torch.float16, torch.float32),
                            'forbidden GEMM operand: '+str(x.dtype))
            self.count[str(args[0].dtype)] += 1
            self.devices[str(args[0].device)+':'+str(args[0].dtype)] += 1
        return func(*args, **(kwargs or {}))


# Positive allowlist, not the stock v2 selector (which includes W4 targets).
NATIVE = {'attn.wo_a.weight': 'AB', 'ffn.gate.weight': 'D', 'attn.attn_sink': 'D',
          **{n+'.weight': 'D' for n in ('attn_norm', 'ffn_norm', 'attn.q_norm', 'attn.kv_norm')},
          **{f'hc_{s}_{n}': 'D' for s in ('attn', 'ffn') for n in ('fn', 'scale', 'base')}}


class NativeAdapters(v.Adapters):
    def effective(self, base, name, rows=slice(None)):
        if name not in self.selected:
            return base[name][rows]
        factors = {k: self.params[self.tag(name, k)] for k in self.selected[name]}
        x = v.fold(base[name], self.policy.alpha, **factors)
        rounded = v.ste_fp8_block32(x) if name in self.fp8 else v.ste_bf16(x)
        return rounded.to(base[name].dtype)[rows]


class HCView(dict):
    """Block.mixes reads HC directly from base rather than through Block.weight."""
    def __init__(self, base, adapters):
        super().__init__(base)
        self.raw, self.adapters = base, adapters

    def __getitem__(self, name):
        if name.startswith('hc_'):
            return self.adapters.effective(self.raw, name)
        return super().__getitem__(name)


def native_model(base):
    policy = v.Policy(rank=32, alpha=64)
    model = v.Decoder(base, device=kd.DEVICE, adapters=False, policy=policy)
    src = v.Source(base)
    keys = {}
    for block in model.layers:
        selected, fp8 = {}, set()
        for name, kind in NATIVE.items():
            key = block.prefix+name
            raw = src.raw(key)
            if raw.dtype == torch.float32 and (name.startswith('hc_') or name == 'attn.attn_sink'):
                continue  # never silently change native F32 storage
            require(raw.dtype in (v.FP8, torch.bfloat16), 'forbidden native dtype '+key)
            if raw.dtype == v.FP8:
                fp8.add(name)
            require(torch.equal(src.weight(key).float().to(kd.DEVICE), block.base[name].float()), 'lossy native base '+key)
            keys[key] = selected[name] = kind
        block.adapters = NativeAdapters(policy, selected, block.base, kd.DEVICE)
        block.adapters.fp8 = fp8
        block.base = HCView(block.base, block.adapters)
    return model, keys


@torch.no_grad()
def sparse_fold(model, keys, base, path):
    """Fold directly from FP32 masters; output only replacements, not adapter keys."""
    src = v.Source(base)
    state = model.export() if isinstance(model, v.Decoder) else model.ad.export()
    require(set(state) == {n+'.'+k for n, kinds in keys.items() for k in kinds}, 'adapter scope')
    patch = {}
    for name, kinds in keys.items():
        raw = src.raw(name)
        w = src.weight(name)
        factors = {k: finite(state[name+'.'+k]) for k in kinds}
        # Match DSpark's row tiling and the preview's GEMM backend at rounding boundaries.
        parts = []
        tile = len(w) if isinstance(model, v.Decoder) else 512
        for row in range(0, len(w), tile):
            sl = slice(row, row+tile)
            fs = {k: (t if k == 'A' else t[sl]).to(kd.DEVICE) for k,t in factors.items()}
            parts.append(v.fold(w[sl].to(kd.DEVICE), model.policy.alpha, **fs).cpu())
        x = finite(torch.cat(parts))
        if raw.dtype == v.FP8:
            require(name.endswith('.weight'), 'FP8 without weight/scale ABI')
            scale = name[:-6]+'scale'
            patch[name], patch[scale] = v.requant(x)
            require(src.raw(scale).shape == patch[scale].shape, 'scale shape')
        else:
            require(raw.dtype == torch.bfloat16, 'not FP8/BF16: '+name)
            patch[name] = finite(x.bfloat16())
        require(patch[name].shape == raw.shape, 'shape changed')
    hashes = {k: tensor_sha(t) for k, t in patch.items()}
    save_file(patch, path)
    disk = load_file(path, device='cpu')
    require(set(disk) == set(patch) and all(t.dtype == patch[k].dtype and t.shape == patch[k].shape
            and tensor_sha(t) == hashes[k] for k, t in disk.items()), 'overlay byte mismatch')
    return hashes


@contextmanager
def view(base, patches, tmp):
    """Private read-through index for CPU reload; never pass this view to the packer."""
    with tempfile.TemporaryDirectory(dir=tmp) as d:
        root = Path(d)
        index = v.Source(base).index.copy()
        for shard in set(index.values()):
            (root/shard).symlink_to(base/shard)
        seen = set()
        for patch in patches:
            with safe_open(patch, framework='pt', device='cpu') as f:
                names = set(f.keys())
            require(names <= index.keys() and not seen.intersection(names), 'unknown/duplicate overlay')
            seen |= names
            (root/patch.name).symlink_to(patch)
            index.update(dict.fromkeys(names, patch.name))
        (root/'config.json').symlink_to(base/'config.json')
        publish(root/v.INDEX, {'weight_map': index})
        yield root


def aligned(s, record):
    ids = record['prefix_ids']
    matches = ids[1:] == s[:-1].argmax(-1)
    return torch.cat((matches.new_ones(1), matches)).long().cumprod(0).bool()


def captures(path, stage, parent, vocab, prior):
    """Metadata binds captures to the exact previous stage, not just model shape."""
    sets, tasks, examples, hashes = {}, {}, {}, {}
    for split in ('train', 'heldout'):
        sets[split] = []
        tasks[split], examples[split] = set(), set()
        for p in sorted((path/split).glob('*.safetensors')):
            require(not p.is_symlink() and local(p).parent.parent == path, 'unsafe capture')
            with safe_open(p, framework='pt', device='cpu') as f:
                meta = f.metadata() or {}
                require(meta.get('parent_sha256') == parent and meta.get('task_id','').strip(), 'stale capture/task')
                task = meta['task_id']
            r = load_file(p, device='cpu')
            t, mask = finite(r['target_logits']), r['assistant_mask']
            require(t.dtype == torch.float32 and t.ndim == 2 and len(t) and
                    mask.shape == (len(t),) and mask.dtype == torch.bool, 'raw logits/assistant mask')
            draft = stage == 'draft'
            ids = r['prefix_ids' if draft else 'token_ids']
            require(ids.shape == (len(t),) and ids.dtype == r['teacher_ids'].dtype == torch.long
                    and torch.equal(ids, r['teacher_ids']) and ids.min() >= 0 and ids.max() < vocab,
                    'misaligned token IDs')
            if draft:
                seed = r['seed_id']
                require(len(t) == 5 and seed.dtype == torch.long and not seed.ndim and seed == ids[0], 'seed')
                key = digest([tensor_sha(r['h_L37_39']), seed.item()])
            else:
                key = tensor_sha(ids)
                features = r['ffn_x'] if stage == 'scales' and 'ffn_x' in r else r['hidden']
                examples[split].add(tensor_sha(features.float()))
            r['mask'] = mask & kd.mask(r, vocab, w4)
            require(r['mask'].any(), 'empty high-mass assistant bucket')
            sets[split].append(r)
            tasks[split].add(task)
            examples[split].add(key)
            hashes[str(p.relative_to(path))] = sha(p)
        require(sets[split], 'empty '+split)
        tasks[split].update(prior.get(split, []))
    require(tasks['train'].isdisjoint(tasks['heldout']) and examples['train'].isdisjoint(examples['heldout']),
            'train/heldout leakage')
    return sets, {k: sorted(s) for k, s in tasks.items()}, hashes


def draft_forward(model, r):
    return model(r['h_L37_39'], r['seed_id'].item())


def train(model, records, draft):
    params = list(model.parameters())
    require(params and all(p.dtype == torch.float32 and p.device == kd.DEVICE for p in params), 'masters')
    steps = 30 if draft else 20
    opt = torch.optim.AdamW(params, lr=1e-4 if draft else 5e-5, weight_decay=0., foreach=False)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for i in range(kd.resume(params, opt, schedule), steps):
        r = kd.move(records[i % len(records)])
        opt.zero_grad(set_to_none=True)
        mask, t = r['mask'], r['target_logits']
        if draft:
            s, conf = draft_forward(model, r)
            mask = mask & aligned(s, r)
        else:
            s = model(r)
        require(mask.any(), 'empty aligned training mask')
        terms = kd.kl(finite(s), r)
        if draft:
            # DSpark objective, applying both the mass and on-policy masks to all terms.
            y = r['top_ids'][:, :1] if 'top_ids' in r else t.argmax(-1, keepdim=True)
            tv = .5*(kd.buckets(s, r).softmax(-1)-t.softmax(-1)).abs().sum(-1)
            margin = (.25+s.scatter(1, y, -torch.inf).amax(-1)-s.gather(1, y).flatten()).relu()
            hit = (s.argmax(-1) == y.flatten()).float()
            terms = terms+.3*tv+.1*margin+.02*F.binary_cross_entropy_with_logits(conf, hit, reduction='none')
        # Tensor.backward pops TorchFunctionMode during checkpoint recomputation.
        scale = 128. if kd.DEVICE.type == 'cuda' else 1.
        torch.autograd.backward(finite(terms[mask].mean()) * scale)
        require(all(p.grad is not None for p in params), 'disconnected adapter')
        if scale != 1.:
            for p in params:
                p.grad.div_(scale)
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        if not draft:
            schedule.step()
        kd.checkpoint(i+1, params, opt, schedule)


@torch.no_grad()
def evaluate(records, forward, draft=False):
    values, outputs = [], []
    for r in records:
        r = kd.move(r)
        out = forward(r)
        if draft:
            s, conf = out
            outputs.append(tensor_sha(finite(conf)))
            require(not (r['mask'] & ~aligned(s, r)).any(), 'heldout rollout branch diverged; recapture')
        else:
            s = out
        outputs.append(tensor_sha(finite(s)))
        per = kd.kl(s, r)
        values.append(finite(per)[r['mask']])
    rows = torch.cat(values)
    return dict(kl=rows.mean().item(), positions=len(rows), logits_sha256=digest(outputs))


def gate(before, active, disk):
    require(before['positions'] == active['positions'] > 0 and 0 <= active['kl'] < before['kl'],
            f'heldout KL did not drop: {before} -> {active}')
    require(active == disk, 'serialization rebound/logit mismatch')
    return dict(before=before, active=active, reload=disk, rebound=disk['kl']-active['kl'])


class Draft(ds.DSpark):
    """Keep the selected 31 masters and their base weights on-device, not just fixed projections."""
    @lru_cache(maxsize=144)
    def expert_weight(self, k):
        if self.packed_expert is not None:
            return self.packed_expert(k+'.weight', self.dev)
        if self.dev.type == 'cpu':
            return super().expert_weight(k)
        q, s = self.src.raw(k+'.weight'), self.src.raw(k+'.scale')
        require(q.dtype == torch.int8 and s.dtype == v.UE and q.ndim == 2 and q.size(1)%16 == 0
                and s.shape == (len(q), q.size(1)//16) and not (s.view(torch.uint8)==255).any(), 'MTP FP4 ABI')
        b = q.view(torch.uint8).to(self.dev)
        codes = torch.stack((b&15, b>>4),-1).view(*s.shape,32)
        scale = torch.exp2(s.view(torch.uint8).to(self.dev).float()-127)
        return finite((self.lut[codes.long()]*scale[..., None]).flatten(1).half())

    def __init__(self, base, keep, folded=False, *, packed_expert=None):
        super().__init__(base, keep, device=kd.DEVICE, folded=folded)
        self.packed_expert = packed_expert
        self.lut = torch.tensor([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6],device=kd.DEVICE)
        self.base = {k: t.to(kd.DEVICE) for k,t in self.base.items()}
        if self.ad is not None:
            self.ad.to(kd.DEVICE)


class Head(w4.FrozenW4):
    def forward(self, x):
        require(x.device == self.d.device == self.qs_u8.device and self.d.dtype == torch.float32
                and x.ndim == 2 and x.size(1) == self.d.size(1)*32, 'W4 device/geometry')
        return w4._Linear.apply(x.half(), self.qs_u8, self.d, self.tile)


def prepack(stage, base, run, tmp, sets, keep, fixture, *, packed_expert=None):
    draft = stage == 'draft'
    patches = []
    if draft:
        patches.append(run/'native.safetensors')
        keys = mtp.selected(v.Policy())
        require(len(keys) == 31, 'DSpark scope')
        # DSpark reads only MTP, embed and head; hidden states come from the healed replay.
        model = Draft(base, keep, packed_expert=packed_expert)
        require(set(model.base) == set(keys), 'draft keys')
    else:
        model, keys = native_model(base)
    size = sum(p.numel() for p in model.parameters())
    require(not draft or fixture or size == 2475280, 'not the 1214 rank-16 DSpark')

    def score(m):
        return evaluate(sets['heldout'], (lambda r: draft_forward(m, r)) if draft else m, draft)

    before = score(model)
    train(model, sets['train'], draft)
    active = score(model)
    patch = tmp/(stage+'.safetensors')
    planes = sparse_fold(model, keys, base, patch)
    del model
    Draft.expert_weight.cache_clear()
    ds.DSpark.expert_weight.cache_clear()
    with view(base, patches+[patch], tmp) as folded:
        reloaded = (Draft(folded, keep, folded=True, packed_expert=packed_expert) if draft
                    else v.Decoder(folded, device=kd.DEVICE, adapters=False))
        metrics = gate(before, active, score(reloaded))
    Draft.expert_weight.cache_clear()
    ds.DSpark.expert_weight.cache_clear()
    return dict(metrics=metrics, keys=sorted(keys), masters=size, planes=planes, patch_sha256=sha(patch))


PACK_FORMAT = {'q3': 'VJIDX001-w4g32-no-fwht',
               'fitq_t3': 'VJIDX001-fitq-t3-signed128-6248-w4g32-no-global-fwht'}


def receipt(packdir, parent, fmt='q3'):
    """Schema for the trusted pack producer's receipt; not minted by the KD stage."""
    return dict(parent_sha256=parent, format=PACK_FORMAT[fmt], files=files(packdir, PACK_FILES))


def packed_logits(layers, r, norm):
    if norm is None:
        x = r['hidden']
    else:
        # Exact last FFN tail, with frozen captured routing contribution and HC factors.
        # Never fit KL to an intermediate feature vector.
        x = r['ffn_x']
        w1, w2, w3 = (layers[k] for k in SHARED)
        mid = F.silu(w1(x).clamp_max(10))*w3(x).clamp(-10, 10)
        y = (w2(mid)+r['routed'].float()).half()
        streams = (r['residual'].float()+r['post'].float()[..., None]*y[:, None]).half()
        x = v.rms(v.collapse(streams, r['pre'].float()), norm, 1e-20)
    return layers[HEAD](x)


def immutable(pack, keys):
    spans = []
    for key in keys:
        e = pack.entries[key]
        e.check_w4()
        spans.append((None, None, e.offset+e.qbytes, e.size-e.qbytes))
    size = pack.data.stat().st_size
    return merge.stream(pack.data, merge.ranges(size, spans)).hex()


def postpack(src, dest, sets, shared, forbidden, base):
    src.verify()
    src.require_refit_allowed()
    # The packer may itself convert MTP wo_b/shared to W4. They are never
    # scale-trained here. Only stage 1 requires *native* decoder storage.
    require(not any(k.startswith('layers.') and src.entries[k].fmt == 1 and src.entries[k].group == 32
                    for k in forbidden & src.entries.keys()), 'W4 overlaps native decoder targets')
    keys = [HEAD]+(list(SHARED) if shared else [])
    require(not forbidden.intersection(keys), 'overlapping targets')
    model = v.Source(base)
    c = model.c
    d, m, h = c.hidden_size, c.moe_intermediate_size, c.hc_mult
    shapes = dict(zip([HEAD, *SHARED], [(c.vocab_size, d), (m, d), (d, m), (m, d)]))
    for key in keys:
        e = src.entries[key]
        e.check_w4()
        require((e.rows, e.cols) == shapes[key], 'pack dimensions '+key)
    norm = model.raw('norm.weight').float() if shared else None
    features = {'ffn_x': (d,), 'routed': (d,), 'residual': (h,d), 'post': (h,), 'pre': (h,)} if shared else {'hidden': (d,)}
    for records in sets.values():
        for r in records:
            for k, shape in features.items():
                require(finite(r[k]).shape == (len(r['mask']), *shape) and
                        r[k].dtype in (torch.float16, torch.float32), 'invalid packed capture '+k)
    dest.mkdir()
    for f in PACK_FILES:
        shutil.copyfile(src.root/f, dest/f)
    pack = Pack(dest)
    frozen = immutable(src, keys)
    layers = {k: w4.FrozenW4.from_pack(pack, k).requires_grad_(False) for k in keys}
    q = {k: layer.q_hash for k, layer in layers.items()}

    def score():
        return evaluate(sets['heldout'], lambda r: packed_logits(layers, r, norm))

    batch = {k: torch.cat([r[k] for r in sets['train']]) for k in [*features, 'target_logits', 'assistant_mask']}
    before = score()
    for k, layer in layers.items():
        layer.requires_grad_(True)
        w4.fit_scale_kd(layer, lambda _: packed_logits(layers, batch, norm), batch['target_logits'],
                        steps=40, lr=2e-5, mass_mask=True, token_mask=batch['assistant_mask'], chunk_size=16)
        layer.requires_grad_(False)
        require(lineage.digest(layer.planes()[1]) != layer.d_hash, 'unchanged trained plane '+k)
    active = score()
    for layer in layers.values():
        layer.writeback(pack)
    pack = Pack(dest)
    pack.verify()
    require(pack.idx_hash == src.idx_hash and immutable(pack, keys) == frozen, 'unapproved pack byte change')
    layers = {k: w4.FrozenW4.from_pack(pack, k) for k in keys}
    require(q == {k: layer.q_hash for k, layer in layers.items()}, 'frozen code hash mismatch')
    metrics = gate(before, active, score())
    return dict(metrics=metrics, keys=keys, masters={k: layer.d.numel() for k, layer in layers.items()},
                codes_sha256=q, immutable_sha256=frozen, files=files(dest, PACK_FILES))


def verify(run, count=3, *, source=None):
    """Revalidate the complete predecessor chain before accepting any transition."""
    run = local(run)
    prev = None
    for stage in STAGES[:count]:
        marker = run/(stage+'.json')
        require(not marker.is_symlink(), 'unsafe marker')
        state = json.loads(marker.read_text())
        if prev is None:
            if source is None:
                base = local(state['base'])
                prev = base_id(base)
            else:
                require(state['base'] == str(source[0]) and not state['fixture'], 'wrong production base')
                prev = source[1]
        require(state['stage'] == stage and state['parent_sha256'] == prev, 'stale stage')
        m = state['metrics']
        require(m == gate(m['before'], m['active'], m['reload']), 'invalid stage metrics')
        if stage == 'native':
            native = state
            require(files(run, ['native.safetensors'])['native.safetensors'] == state['patch_sha256'], 'native SHA')
            allowed = {f'layers.{i}.{n}' for i in v.LAYERS for n in NATIVE}
            require(set(state['keys']) <= allowed and all(f'layers.{i}.attn.wo_a.weight' in state['keys']
                    for i in v.LAYERS), 'invalid native scope')
        elif stage == 'draft':
            overlay = run/'overlay'
            require(not overlay.is_symlink() and {p.name for p in overlay.iterdir()} ==
                    {'native.safetensors', 'draft.safetensors'} and files(overlay, ['native.safetensors','draft.safetensors'])
                    == {'native.safetensors': native['patch_sha256'], 'draft.safetensors': state['patch_sha256']},
                    'overlay SHA/scope')
            require(set(state['keys']) == set(mtp.selected(v.Policy())), 'invalid draft scope')
            require(not set(native['planes']).intersection(state['planes']), 'overlapping replacements')
        else:
            dest = run/'pack'
            require(not dest.is_symlink() and files(dest, PACK_FILES) == state['files'], 'protected pack SHA')
            require(state['keys'] in ([HEAD], [HEAD, *SHARED]), 'invalid KD scope')
            pack = Pack(dest)
            pack.verify()
            for key in state['keys']:
                try:
                    pack.require_refit_allowed(names=[key])
                except PermissionError as exc:
                    require(str(exc) == 'refit would erase KD: '+key, 'cannot check refit lock')
                    continue
                raise ValueError('missing KD refit lock: '+key)
        prev = sha(marker)
    return state, prev, native


def advance(stage, run, cap, *, base=None, fixture=False, keep=None, pack=None, shared=False):
    i = STAGES.index(stage)
    run, cap = local(run), local(cap)
    if i == 0:
        base = local(base)
        require(not run.is_relative_to(base) and not run.is_relative_to(cap), 'write outside inputs')
        parent, prior = base_id(base), {}
        run.mkdir(exist_ok=False)
    else:
        prior, parent, native = verify(run, i)
        base, fixture = local(native['base']), native['fixture']
    require(not any((run/(s+'.json')).exists() for s in STAGES[i:]), 'stage already sealed')
    c = v.Source(base).c
    require(fixture or (c.vocab_size, c.hidden_size) == (129280, 5120), 'wrong 1214 head geometry')
    require(c.routed_scaling_factor == 1.5 and c.swiglu_limit == 10 and c.rms_norm_eps == 1e-20 and
            c.rope_scaling['factor'] == 16 and c.rope_scaling['original_max_position_embeddings'] == 65536
            and c.compress_rope_theta == 160000, 'unsupported decoder constants')
    capture_parent = parent
    if stage == 'scales':
        pack = local(pack)
        proof = pack/'pack_receipt.json'
        require(not proof.is_symlink() and json.loads(proof.read_text()) == receipt(pack, parent), 'stale pack receipt')
        capture_parent = sha(proof)
    sets, tasks, hashes = captures(cap, stage, capture_parent, c.vocab_size, prior.get('tasks', {}))
    torch.default_generator.manual_seed(1214)
    audit = Audit()
    with tempfile.TemporaryDirectory(dir=run) as d, audit, Projections():
        tmp = Path(d)
        if stage == 'scales':
            forbidden = set(native['keys']) | set(prior['keys'])
            result = postpack(Pack(pack), tmp/'pack', sets, shared, forbidden, base)
            require(sha(proof) == capture_parent and json.loads(proof.read_text()) == receipt(pack, parent),
                    'pack changed during KD')
            result['receipt_sha256'] = capture_parent
        else:
            if stage == 'draft':
                keep = json.loads(local(keep).read_text())
            result = prepack(stage, base, run, tmp, sets, keep, fixture)
        require(audit.count['torch.float16'] > 0, 'no FP16 projections')
        require(all(sha(local(cap/name)) == value for name, value in hashes.items()), 'capture changed during fit')
        require((base_id(base) if not i else verify(run, i)[1]) == parent, 'parent changed during fit')
        if stage == 'native':
            result.update(base=str(base), fixture=fixture)
            (tmp/'native.safetensors').rename(run/'native.safetensors')
        elif stage == 'draft':
            result['keep'] = keep
            overlay = tmp/'overlay'
            overlay.mkdir()
            shutil.copyfile(run/'native.safetensors', overlay/'native.safetensors')
            require(sha(overlay/'native.safetensors') == native['patch_sha256'], 'native copy mismatch')
            (tmp/'draft.safetensors').rename(overlay/'draft.safetensors')
            overlay.rename(run/'overlay')
        else:
            (tmp/'pack').rename(run/'pack')
        result.update(stage=stage, parent_sha256=parent, tasks=tasks, captures=hashes, gemms=dict(audit.count))
        marker = publish(run/(stage+'.json'), result)
    print(json.dumps(dict(stage=stage, sha256=marker, gemms=result['gemms'], metrics=result['metrics'])))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='stage', required=True)
    for stage in (*STAGES, 'verify', 'check-refit', 'base-id'):
        p = subs.add_parser(stage)
        p.add_argument('run' if stage != 'base-id' else 'base', type=Path)
        if stage in STAGES:
            p.add_argument('cap', type=Path)
            p.add_argument('--'+dict(native='base', draft='keep', scales='pack')[stage], type=Path, required=True)
        if stage == 'native':
            p.add_argument('--fixture', action='store_true', help='allow reduced synthetic dimensions')
        if stage == 'scales':
            p.add_argument('--shared', action='store_true', help='also KD L39 shared FFN through the final logit tail')
    a = parser.parse_args()
    if a.stage == 'base-id':
        print(base_id(local(a.base)))
    elif a.stage in STAGES:
        advance(**vars(a))
    else:
        verify(a.run)
        if a.stage == 'check-refit':
            Pack(local(a.run)/'pack').require_refit_allowed()
        print('PASS')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, FloatingPointError) as exc:
        raise SystemExit(f'REJECT: {exc}') from exc
