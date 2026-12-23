"""Frozen planar W4 g32 KD. CPU only; inputs are in the packed basis."""
import importlib.util
import math
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

from pack_provenance import Pack, digest, role

# Reuse the vetted, cancellation-safe FP32 logit objective and STE verbatim.
_source = Path(__file__).resolve().with_name('stablekl_scale_kd.py')
_spec = importlib.util.spec_from_file_location('stablekl_reference', _source)
_ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ref)
stablekl_logits_kl = _ref.stablekl_logits_kl


def _codes(qs):
    n = torch.stack((qs & 15, qs >> 4), dim=-1).view(len(qs), -1, 32)
    return (n ^ 8).to(torch.int8) - 8


def _check(d):
    if not torch.isfinite(d).all() or (d < 0).any():
        raise ValueError('invalid FP16 scale')


def _weight(qs, d):
    return (_codes(qs).float() * _ref._RoundHalf.apply(d)[..., None]).flatten(1)


class _Linear(torch.autograd.Function):
    """Re-decode by row tile in backward; never retain a dense head matrix."""
    @staticmethod
    def forward(ctx, x, qs, d, tile):
        ctx.save_for_backward(x, qs, d)
        ctx.tile = tile
        return torch.cat([F.linear(x, _weight(q, s).half())
                          for q, s in zip(qs.split(tile), d.split(tile))], dim=1).float()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, qs, d = ctx.saved_tensors
        dx = torch.zeros_like(x, dtype=torch.float32) if ctx.needs_input_grad[0] else None
        dd = torch.empty_like(d)
        for start in range(0, len(d), ctx.tile):
            sl = slice(start, start+ctx.tile)
            g = dy[:, sl].half()
            q = _codes(qs[sl]).float()
            dw = (g.T @ x).float().view_as(q)
            dd[sl] = (dw * q).sum(-1)  # identity derivative through FP16 rounding
            if dx is not None:
                w = (q * d[sl].half().float()[..., None]).flatten(1).half()
                dx.add_(g @ w)
        return dx, None, dd, None


class FrozenW4(nn.Module):
    def __init__(self, qs_u8: bytes, d_f16: bytes, rows, cols, tile=512):
        super().__init__()
        groups = rows*cols//32
        if (sys.byteorder != 'little' or rows <= 0 or cols <= 0 or cols % 32 or tile < 1
                or len(qs_u8) != 16*groups or len(d_f16) != 2*groups):
            raise ValueError('need little-endian planar W4 g32, 18 bytes/group')
        self.tile = tile
        self.source = None
        self.q_hash = digest(qs_u8)
        self.d_hash = digest(d_f16)
        q = torch.frombuffer(bytearray(qs_u8), dtype=torch.uint8).view(rows, -1)
        for part in q.split(tile):
            if ((part & 15) == 8).any() or ((part >> 4) == 8).any():
                raise ValueError('unexpected -8 outside symmetric W4')
        self.register_buffer('qs_u8', q)
        d = torch.frombuffer(bytearray(d_f16), dtype=torch.float16).view(rows, -1)
        _check(d)
        self.d = nn.Parameter(d.float())

    @classmethod
    def from_pack(cls, pack, name, first=0, rows=None, tile=512):
        role(name)
        e = pack.entries[name]
        q, d = pack.read_rows(name, first, rows)
        obj = cls(q, d, e.rows-first if rows is None else rows, e.cols, tile)
        if len(obj.d) == e.rows:
            obj.source = (pack.idx_hash, name)
        return obj

    def effective_weight(self):
        """FP32 C++ decoder oracle for small slices, no FWHT."""
        return _weight(self.qs_u8, self.d)

    def forward(self, x):
        if (x.device.type != 'cpu' or self.d.device.type != 'cpu' or self.d.dtype != torch.float32
                or x.size(-1) != self.d.size(1)*32):
            raise ValueError('need CPU inputs [...,K] and FP32 master scales')
        y = _Linear.apply(x.reshape(-1, x.size(-1)).half(), self.qs_u8, self.d, self.tile)
        return y.view(*x.shape[:-1], len(self.d))

    @torch.no_grad()
    def planes(self):
        q = self.qs_u8.numpy().tobytes()
        if digest(q) != self.q_hash:
            raise ValueError('frozen code plane modified')
        d = self.d.half()
        _check(d)
        return q, d.numpy().tobytes()

    def payload(self):
        return b''.join(self.planes())

    def writeback(self, pack: Pack):
        if not self.source or pack.idx_hash != self.source[0]:
            raise ValueError('writeback requires a full tensor and matching working index')
        pack.commit(self.source[1], *self.planes(), before_sha256=self.d_hash)


@torch.no_grad()
def teacher_mass_mask(teacher, chunk_size=256):
    rows = teacher.flatten(0, -2)
    k = min(256, rows.size(-1))
    keep = []
    for t in rows.split(chunk_size):
        lp = t.float().log_softmax(-1)
        keep.append(lp.topk(k, dim=-1).values.exp().sum(-1) > .995)
    return torch.cat(keep).view(teacher.shape[:-1])


def fit_scale_kd(layer, forward_logits, teacher, *, steps=40, lr=1e-5, chunk_size=256,
                 mass_mask=False, token_mask=None, loss_scale=128.):
    """Run frozen downstream callback(layer) on aligned captures, no dropout.
    Only d receives gradients. token_mask can exclude template/prompt positions.
    """
    if (teacher.device.type != 'cpu' or steps < 1 or chunk_size < 1 or not 0 < lr < math.inf
            or not 0 < loss_scale < math.inf or not torch.isfinite(teacher).all()):
        raise ValueError('invalid target or hyperparameters')
    teacher = teacher.detach()
    keep = torch.ones(teacher.shape[:-1], dtype=torch.bool)
    if token_mask is not None:
        if token_mask.shape != keep.shape or token_mask.dtype != torch.bool:
            raise ValueError('expected boolean token mask matching logits prefix')
        keep &= token_mask
    if mass_mask:
        keep &= teacher_mass_mask(teacher, chunk_size)
    if not keep.any():
        raise ValueError('no eligible teacher positions')
    opt = torch.optim.AdamW([layer.d], lr=lr, weight_decay=0., foreach=False, fused=False)
    history = []
    for step in range(steps+1):
        opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(step < steps):
            student = forward_logits(layer).float()
            per_token = stablekl_logits_kl(student, teacher, chunk_size, reduction='none')
            loss = per_token[keep].mean()
        history.append(loss.item())
        if not math.isfinite(history[-1]):
            raise FloatingPointError('nonfinite KL')
        if step == steps:
            break
        (loss*loss_scale).backward(inputs=[layer.d])
        if layer.d.grad is None or not torch.isfinite(layer.d.grad).all():
            raise FloatingPointError('missing or nonfinite scale gradient')
        layer.d.grad.div_(loss_scale)
        opt.step()
        with torch.no_grad():
            layer.d.clamp_(min=0.)
            _check(layer.d.half())
    return history
