"""VJIDX001 signed, two-sided H128 FITQ t3/32. Eager PyTorch, no custom kernels."""
from functools import lru_cache
import struct
import sys

import numpy as np
import torch

FMT = 0x4651000C
SIGNED128 = 0x10080
UNIT = 0.02089974470436573
UNIT_BITS, = struct.unpack('<I', struct.pack('<f', UNIT))
K = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED)


def size(rows, cols):
    if not all(0 < n <= 5120 and n % 128 == 0 for n in (rows, cols)):
        raise ValueError('invalid signed FITQ H128 geometry')
    return rows * cols // 256 * 96 + 2 * rows


def check(entry, shape):
    if ((entry.fmt, entry.group, entry.disk, entry.flags) != (FMT, SIGNED128, UNIT_BITS, 2)
            or (entry.rows, entry.cols) != shape or entry.size != size(*shape)):
        raise ValueError('invalid FITQ t3 signed H128 record')


@lru_cache(maxsize=8)
def _signs(seed, n, device):
    # Legacy RandomState scalar seeding is std::mt19937, unlike default_rng or SeedSequence.
    words = np.random.RandomState(seed).randint(0, 1 << 32, n // 32, dtype=np.uint32)
    bits = np.unpackbits(words.view(np.uint8), bitorder='little')
    return torch.from_numpy(1.0 - 2.0 * bits).to(device)


@lru_cache(maxsize=4)
def _ring(device):
    end = 12 * torch.arange(1, 65)
    j = (end - 1) // 32
    # Signed representatives keep the 32x32 product in int64; only the low word matters.
    k = torch.tensor([v if v < 2**31 else v - 2**32 for v in K] * 16)
    return tuple(x.to(device) for x in (j, (j - 1) % 24, (-end) & 31, k))


def _unpack(raw, rows, cols):
    j, prev, shift, k = _ring(raw.device)
    words = raw.view(torch.int32).reshape(-1, 24).long() & 0xffffffff
    # A state is a sliding 32-bit window ending at each 12-bit digit, including the seam.
    state = ((words[:, j] >> shift) | (words[:, prev] << (32 - shift))) & 0xffffffff
    product = (state * k) & 0xffffffff
    mixed = (product + (product & 0x87878787) * 17).int()
    tiles = mixed.contiguous().view(torch.uint8).reshape(rows // 16, cols // 16, 16, 16)
    return tiles.transpose(1, 2).reshape(rows, cols)


def _h128(x, axis):
    # Each butterfly reads both operands before either write. No GEMM/reassociation.
    for h in (1, 2, 4, 8, 16, 32, 64):
        u, v = x.unflatten(axis, (-1, 2, h)).unbind(axis + 1)
        x = torch.stack((u + v, u - v), dim=axis + 1).view_as(x)
    return x


@torch.no_grad()
def decode(raw, shape, device='cpu'):
    """Return the FP32 syav::decode result; round to FP16 only at the projection boundary."""
    rows, cols = shape
    if (sys.byteorder != 'little' or raw.dtype != torch.uint8 or raw.ndim != 1 or
            raw.numel() != size(rows, cols) or not raw.is_contiguous()):
        raise ValueError('invalid FITQ byte image')
    end = raw.numel() - 2 * rows
    scale = raw[end:].view(torch.float16).float()
    if not (torch.isfinite(scale) & (scale != 0)).all():
        raise ValueError('bad FITQ row scale')
    q = _unpack(raw[:end].to(device), rows, cols)
    # Match weight()'s two distinct float roundings BEFORE double inverse butterflies.
    x = ((q.float() - 32347 / 256) * UNIT) * scale.to(device)[:, None]
    y = _h128(_h128(x.double(), 1), 0)
    y.mul_(1 / 128).mul_(_signs(1215, rows, y.device)[:, None]).mul_(_signs(1214, cols, y.device))
    return y.float()
