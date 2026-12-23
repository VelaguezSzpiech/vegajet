"""FP32 logit KL and scale-only KD for a planar VJ_Q3_DOT8 g64 matrix.

No device discovery. Inputs determine placement. Keep logits in FP32 where
possible; the linear uses FP16 operands and trainable masters stay FP32.
"""
from pathlib import Path
import math
import sys

import torch
from torch import nn
from torch.nn import functional as F


def _chunk(student, teacher, grad):
    s, t = student.float(), teacher.float()
    lp = F.log_softmax(t, dim=-1)
    lq = F.log_softmax(s, dim=-1)
    p, q = lp.exp(), lq.exp()
    # r=log(q/p). For close distributions never subtract two rounded log
    # probabilities. Center raw deltas at teacher mode, then compute log Z
    # relative to teacher Z with log1p(E_p[expm1(delta)]).
    delta = s - t
    delta = delta - delta.gather(-1, t.argmax(-1, keepdim=True))
    # A large delta on a negligible tail must not force cancellation on the
    # entire row. Evaluate the positive tail as exp(lp+delta)-p, even where
    # p underflows. Any capped term makes u > .5 and selects the LSE path.
    u = torch.where(delta > .5, (lp + delta).clamp_max(8).exp() - p,
                    p * delta.clamp_max(.5).expm1()).sum(-1, keepdim=True)
    r = torch.where(u.abs() <= .5, delta - u.clamp(-.5, .5).log1p(), lq - lp)
    del delta, lp, lq
    if grad:
        # Analytic student derivative q-p. Use the larger mass and avoid
        # subtracting nearly equal probabilities. No teacher gradient.
        return torch.where(r <= 0, p, q) * (-torch.expm1(-r.abs())).copysign(r)
    # KL = sum p * (expm1(r) - r) because sum(q-p)=0. Equivalently
    # x-log1p(x) for x=q/p-1. Near zero, factor r^2 to keep tiny terms.
    a = r.clamp(-.05, .05)
    series = a.square() * (.5 + a*(1/6 + a*(1/24 + a*(1/120 + a/720))))
    direct = torch.expm1(r.clamp_max(.5)) - r
    small = p * torch.where(r.abs() < .05, series, direct)
    # q*(1-(1+r)*exp(-r)) for the positive tail: no inf * 0 even
    # if teacher probability underflows to zero and the student wins.
    v = r.clamp_min(.5)
    large = q * (1 - (1+v)*torch.exp(-v))
    return torch.where(r > .5, large, small).sum(-1)


class _RawLogitKL(torch.autograd.Function):
    """Recompute intermediates in backward so only one token chunk is live."""
    @staticmethod
    def forward(ctx, student, teacher, chunk):
        ctx.save_for_backward(student, teacher)
        ctx.chunk = chunk
        rows = [_chunk(s, t, False) for s, t in zip(student.split(chunk), teacher.split(chunk))]
        return torch.cat(rows)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        student, teacher = ctx.saved_tensors
        dst = torch.empty_like(student)
        for i in range(0, len(student), ctx.chunk):
            sl = slice(i, i + ctx.chunk)
            grad = _chunk(student[sl], teacher[sl], True)
            dst[sl].copy_(grad * grad_output[sl, None])
        return dst, None, None


def stablekl_logits_kl(student_logits, teacher_logits, chunk_size=256, reduction='mean'):
    """KL(teacher || student), raw finite logits [..., V]. Mean is per token.

    Teacher is detached. For FP16 inputs PyTorch returns FP16 gradients to
    the leaf, so pass FP32 logits or scale the loss to avoid leaf underflow.
    """
    s, t = student_logits, teacher_logits
    if (s.ndim < 2 or not s.numel() or s.shape != t.shape or s.device != t.device
            or not s.is_floating_point() or not t.is_floating_point()
            or not isinstance(chunk_size, int) or chunk_size < 1
            or reduction not in ('mean', 'none', 'sum')):
        raise ValueError('need matching nonempty logits [...,V], positive chunk and mean/sum/none')
    rows = _RawLogitKL.apply(s.reshape(-1, s.size(-1)), t.detach().reshape(-1, t.size(-1)), chunk_size)
    if reduction == 'none':
        return rows.view(s.shape[:-1])
    return rows.mean() if reduction == 'mean' else rows.sum()


def kd_loss(student, teacher, *, mtp_student=None, mtp_teacher=None, beta=0., chunk_size=256):
    """Optional MTP term; caller aligns draft positions and targets before calling."""
    if not math.isfinite(beta) or beta < 0 or (beta and (mtp_student is None or mtp_teacher is None)):
        raise ValueError('nonnegative beta; provide both aligned MTP logits when enabled')
    main = stablekl_logits_kl(student, teacher, chunk_size)
    if not beta:
        return main
    return main + beta * stablekl_logits_kl(mtp_student, mtp_teacher, chunk_size)


class _RoundHalf(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.half().float()

    @staticmethod
    def backward(ctx, grad):
        return grad


def _codes(qs):
    """Decode 12-byte tiles (lo16, lo16, interleaved high plane), no guard."""
    tile = qs.reshape(-1, 12)
    k = torch.arange(32, device=qs.device)
    high_bit = 4*((k % 16)//2) + 2*(k//16) + k%2
    lo = (tile[:, k//4] >> (2*(k%4)).byte()) & 3
    hi = (tile[:, 8 + high_bit//8] >> (high_bit%8).byte()) & 1
    return (lo | (hi << 2)).reshape(-1, 64)


def _check_dm(dm):
    if not torch.isfinite(dm).all() or (dm[..., 0] <= 0).any():
        raise ValueError('unrepresentable Q3 metadata: need finite FP16 d>0 and finite m')


class FrozenCodeScaleKD(nn.Module):
    """One un-swizzled group-64 matrix, in the stored basis (no implicit FWHT).

    qs_u8: contiguous code plane in logical order, 24 bytes/group, optionally
    followed by the tensor's 16 zero guard bytes. dm_f16: [out,K/64,2].
    A flattened metadata plane [groups,2] is accepted with out_features.
    """
    def __init__(self, qs_u8, dm_f16, *, out_features=None):
        super().__init__()
        qs, dm = torch.as_tensor(qs_u8), torch.as_tensor(dm_f16)
        if (qs.dtype != torch.uint8 or dm.dtype != torch.float16 or dm.device != qs.device
                or not dm.numel() or dm.ndim not in (2,3) or dm.shape[-1] != 2):
            raise ValueError('expected uint8 codes and FP16 (d,m) pairs on one device')
        if dm.ndim == 2:
            if not out_features or out_features < 1 or len(dm) % out_features:
                raise ValueError('specify aligned out_features for flat pairs')
            dm = dm.reshape(out_features, -1, 2)
        if out_features is not None and out_features != len(dm):
            raise ValueError('wrong output dimension')
        _check_dm(dm)
        self.out_features, groups, _ = dm.shape
        self.in_features = groups * 64
        n = self.out_features * groups * 24
        qs = qs.detach().flatten().clone()
        if len(qs) not in (n, n+16) or qs[n:].any():
            raise ValueError('wrong Q3 length or nonzero guard')
        self.register_buffer('qs_u8', qs)
        # Nonpersistent decode cache; never optimize, recompute or repack code assignments.
        self.register_buffer('_q', _codes(qs[:n]).view(self.out_features, groups, 64), persistent=False)
        self.d = nn.Parameter(dm[...,0].detach().float().clone())
        self.m = nn.Parameter(dm[...,1].detach().float().clone())
        self.register_load_state_dict_post_hook(self._refresh_codes)

    @staticmethod
    def _refresh_codes(module, incompatible_keys):
        n = module.d.numel()*24
        if module.qs_u8[n:].any():
            raise ValueError('nonzero Q3 guard in checkpoint')
        module._q = _codes(module.qs_u8[:n]).view(*module.d.shape, 64)

    def effective_weight(self):
        if self.d.dtype != torch.float32 or self.m.dtype != torch.float32:
            raise TypeError('do not cast FP32 masters; use .to(device) only')
        d, m = _RoundHalf.apply(self.d), _RoundHalf.apply(self.m)
        return (d[...,None] * (self._q.float() - m[...,None])).flatten(1)

    def forward(self, x):
        return F.linear(x.half(), self.effective_weight().half()).float()

    @torch.no_grad()
    def packed(self):
        dm = torch.stack((self.d, self.m), dim=-1).half()
        _check_dm(dm)
        return self.qs_u8.clone(), dm

    @torch.no_grad()
    def payload(self):
        """Return one native tensor image (qs, 16 zero bytes, FP16 pairs)."""
        if sys.byteorder != 'little':
            raise RuntimeError('VJ payload requires little endian')
        qs, dm = self.packed()
        n = dm.numel()//2 * 24
        if qs[n:].any() or not torch.equal(_codes(qs[:n]).view_as(self._q), self._q):
            raise ValueError('frozen code plane was modified')
        return qs[:n].cpu().numpy().tobytes() + bytes(16) + dm.cpu().numpy().tobytes()

    def save(self, path):
        # Standalone slice, never overwrite a pack or its integrity metadata.
        data = self.payload()
        with Path(path).open('xb') as f:
            f.write(data)

    @classmethod
    def from_payload(cls, data, rows, cols):
        if (sys.byteorder != 'little' or rows <= 0 or cols <= 0 or cols % 64
                or len(data) != rows*(cols//64)*28 + 16):
            raise ValueError('expected a little-endian planar Q3 g64 tensor with guard')
        n = rows * (cols//64) * 24 + 16
        buf = torch.frombuffer(bytearray(data), dtype=torch.uint8)
        return cls(buf[:n], buf[n:].view(torch.float16).reshape(rows, cols//64, 2))


def fit_scale_kd(layer, forward_logits, teacher, *, steps=50, lr_d=1e-4, lr_m=1e-2,
                 beta=0., mtp_teacher=None, chunk_size=256, loss_scale=128.):
    """Optimize d,m only on a fixed calibration batch. Return initial..final losses.

    forward_logits(layer) runs the frozen downstream path, returning main raw
    logits, or (main, draft) when beta>0. Freeze other modules and disable dropout.
    For streaming batches reuse the optimizer and kd_loss in your training loop.
    """
    if (not isinstance(steps, int) or steps < 1 or not math.isfinite(loss_scale) or loss_scale <= 0):
        raise ValueError('need positive steps and loss_scale')
    params = [layer.d, layer.m]
    optimizer = torch.optim.AdamW([{'params':[layer.d], 'lr':lr_d}, {'params':[layer.m], 'lr':lr_m}],
                                  weight_decay=0., foreach=False, fused=False)
    history = []
    for step in range(steps+1):
        optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(step < steps):
            result = forward_logits(layer)
            if beta:
                if not isinstance(result, tuple) or len(result) != 2:
                    raise ValueError('MTP requires (main, draft)')
                main, draft = result
            else:
                main, draft = result, None
            loss = kd_loss(main, teacher, mtp_student=draft, mtp_teacher=mtp_teacher,
                           beta=beta, chunk_size=chunk_size)
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError('nonfinite loss')
        history.append(value)
        if step == steps:
            break
        (loss * loss_scale).backward(inputs=params)
        for param in params:
            if param.grad is None or not torch.isfinite(param.grad).all():
                raise FloatingPointError('disconnected or nonfinite scale gradient')
            param.grad.div_(loss_scale)
        optimizer.step()
        with torch.no_grad():
            # Keep d positive. Overflow of either half is an error, never saturate.
            layer.d.clamp_(min=2**-24)
            _check_dm(torch.stack(params, dim=-1).half())
    return history
