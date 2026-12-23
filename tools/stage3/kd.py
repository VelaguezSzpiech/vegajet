"""Sparse teacher ABI, stable bucket KL, and restartable optimizer steps."""
import hashlib
import os
from pathlib import Path
import torch

DEVICE = torch.device('cpu')
CHECKPOINT = None
GIB = 1 << 30


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def configure(device):
    global DEVICE
    DEVICE = torch.device(device)
    if device == 'cpu':
        return
    need(device == 'cuda:0' and os.getenv('VJ_ALLOW_GPU') == '1' and
         os.getenv('ROCR_VISIBLE_DEVICES') == '1', 'requires coordinator one-card lease')
    need((torch.version.hip or '').startswith('6.3') and torch.cuda.device_count() == 1, 'ROCm 6.3, one card required')
    torch.cuda.set_device(0)
    prop = torch.cuda.get_device_properties(0)
    need(prop.gcnArchName.split(':')[0] == 'gfx906', 'MI50 gfx906 required')
    free, total = torch.cuda.mem_get_info(0)
    need(free >= 15*GIB and total-free < 2*GIB, 'need idle GPU')
    torch.cuda.set_per_process_memory_fraction(min(16*GIB, free-2*GIB)/total, 0)
    torch.cuda.reset_peak_memory_stats(0)
    torch.cuda.manual_seed(1214)


def peak():
    if DEVICE.type == 'cpu':
        return {}
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info(0)
    reserved = torch.cuda.max_memory_reserved(0)
    need(reserved <= 16*GIB and total-free < 20*GIB, 'VRAM guard')
    return dict(peak_reserved=reserved, sampled_used=total-free)


def save_pt(path, obj):
    tmp = path.with_suffix('.partial')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def resume(params, opt, schedule=None):
    if not CHECKPOINT or not CHECKPOINT[0].exists():
        return 0
    path, key = CHECKPOINT
    z = torch.load(path, map_location='cpu', weights_only=True)
    need(z['key'] == key, 'stale optimizer checkpoint')
    with torch.no_grad():
        for p, q in zip(params, z['params'], strict=True):
            need(q.dtype == p.dtype == torch.float32 and q.shape == p.shape, 'master mismatch')
            p.copy_(q)
    opt.load_state_dict(z['opt'])
    if schedule:
        schedule.load_state_dict(z['schedule'])
    print('resuming after step', z['step'], flush=True)
    return z['step']


def checkpoint(step, params, opt, schedule=None):
    if CHECKPOINT and step % 5 == 0:
        path, key = CHECKPOINT
        stats = peak()
        save_pt(path, dict(key=key, step=step, params=[p.detach() for p in params],
                           opt=opt.state_dict(), schedule=schedule.state_dict() if schedule else None))
        print('committed step', step, stats, flush=True)


@torch.no_grad()
def sparse(t):
    need(t.ndim == 2 and t.size(1) > 64 and t.dtype == torch.float32 and torch.isfinite(t).all(), 'teacher logits')
    val, ix = t.topk(min(256, t.size(1)), dim=-1)
    mass = (val - t.logsumexp(-1, keepdim=True)).exp().sum(-1).clamp_max(1.)
    ids = ix[:, :64].contiguous()
    tail = t.scatter(1, ids, -torch.inf).logsumexp(-1, keepdim=True)
    return dict(top_ids=ids.cpu(), target_logits=torch.cat([val[:, :64], tail], 1).cpu(), mass256=mass.cpu())


def mask(r, vocab, w4):
    t = r['target_logits']
    if 'top_ids' not in r:
        need(t.shape == (len(t), vocab), 'dense teacher shape')
        return w4.teacher_mass_mask(t, 16)
    i, m = r['top_ids'], r['mass256']
    need(t.shape == (len(t), 65) and i.shape == (len(t),64) and i.dtype == torch.long and
         0 <= i.min() and i.max() < vocab and i.sort().values.diff().ne(0).all() and
         (t[:,:64].diff() <= 0).all() and m.dtype == torch.float32 and m.shape == (len(t),) and
         ((m >= 0) & (m <= 1)).all() and (m+1e-5 >= t.softmax(-1)[:,:64].sum(-1)).all(), 'invalid sparse teacher')
    return m > .995


def move(r):
    return {k: x.to(DEVICE) for k,x in r.items()}


def buckets(s, r):
    if 'top_ids' not in r:
        return s.float()
    out = []
    for z, i in zip(s.float().split(16), r['top_ids'].split(16), strict=True):
        tail = z.scatter(1, i, -torch.inf).logsumexp(-1, keepdim=True)
        out.append(torch.cat([z.gather(1,i), tail], 1))
    return torch.cat(out)


def kl(s, r):
    from stablekl_scale_kd import stablekl_logits_kl
    return stablekl_logits_kl(buckets(s, r), r['target_logits'], chunk_size=16, reduction='none')


def fit_scale(layer, batch):
    params = [layer.d]
    need(layer.d.dtype == torch.float32 and layer.d.device == DEVICE, 'W4 FP32 master')
    opt = torch.optim.AdamW(params, lr=2e-5, weight_decay=0., foreach=False, fused=False)
    for step in range(resume(params, opt), 40):
        opt.zero_grad(set_to_none=True)
        loss = kl(layer(batch['hidden']), batch).mean()
        need(torch.isfinite(loss), 'nonfinite W4 loss')
        torch.autograd.backward(loss*128.)
        need(layer.d.grad is not None and torch.isfinite(layer.d.grad).all(), 'W4 gradient')
        layer.d.grad.div_(128.)
        opt.step()
        with torch.no_grad():
            layer.d.clamp_(min=0.)
            need(torch.isfinite(layer.d.half()).all(), 'W4 scale overflow')
        checkpoint(step+1, params, opt)
