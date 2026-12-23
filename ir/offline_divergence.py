# SPDX-License-Identifier: AGPL-3.0-only
"""Bounded, opt-in comparison of already captured synthetic/offline byte samples.

Keys are (token position, layer, rank, opcode sequence index), in execution
order; opcode is an occurrence index, not an opcode enum. For multiple outputs,
append the explicit nonnegative output index; a single implicit output retains
the original four-part key. Implicit and explicit outputs cannot coexist for
the same operation. Both captures must enumerate the same outputs in order;
without an external manifest, an output omitted from both cannot be detected.
Each byte's mask selects meaningful bits; absent mask means all bits meaningful.
Bit numbering is LSB-first within a byte. This module performs no capture or file I/O.
"""
from dataclasses import dataclass

MAX_SAMPLES = 4096
MAX_BYTES = 16 * 1024 * 1024

@dataclass(frozen=True)
class Sample:
    token: int
    layer: int
    rank: int
    op: int
    data: bytes
    mask: bytes | None = None
    output: int | None = None

    @property
    def key(self):
        base = (self.token, self.layer, self.rank, self.op)
        return base if self.output is None else base + (self.output,)

@dataclass(frozen=True)
class Result:
    status: str
    key: tuple | None = None
    byte: int | None = None
    bit: int | None = None
    detail: str = ''

def compare(reference, device, *, enabled=False):
    if not enabled:
        return Result('disabled')
    if reference is None or device is None:
        raise ValueError('missing samples')
    if len(reference) > MAX_SAMPLES or len(device) > MAX_SAMPLES:
        raise ValueError('sample limit exceeded')
    for samples in (reference, device):
        total = 0
        seen = set()
        modes = {}
        for sample in samples:
            if not isinstance(sample, Sample) or any(type(x) is not int or x < 0 for x in sample.key):
                raise ValueError('invalid sample key')
            base = sample.key[:4]
            explicit = sample.output is not None
            if base in modes and modes[base] != explicit:
                raise ValueError('ambiguous output identity')
            modes[base] = explicit
            if sample.key in seen:
                raise ValueError('duplicate sample key')
            seen.add(sample.key)
            if type(sample.data) is not bytes or (sample.mask is not None and type(sample.mask) is not bytes):
                raise ValueError('data and mask must be bytes')
            if not sample.data or (sample.mask is not None and len(sample.mask) != len(sample.data)):
                raise ValueError('empty data or invalid mask length')
            total += len(sample.data) + (len(sample.mask) if sample.mask is not None else 0)
            if total > MAX_BYTES:
                raise ValueError('byte limit exceeded')
    # Alignment must be established for the entire sequence before reporting a
    # data mismatch, otherwise a missing earlier boundary could be overlooked.
    if len(reference) != len(device):
        return Result('misaligned', detail='sample count differs')
    if not reference:
        return Result('misaligned', detail='no samples')
    for a, b in zip(reference, device):
        if a.key != b.key or len(a.data) != len(b.data):
            return Result('misaligned', key=a.key, detail='key/order or extent differs')
    for a, b in zip(reference, device):
        for i, (x, y) in enumerate(zip(a.data, b.data)):
            am = a.mask[i] if a.mask is not None else 255
            bm = b.mask[i] if b.mask is not None else 255
            diff = am ^ bm
            kind = 'mask'
            if not diff:
                diff = (x ^ y) & am
                kind = 'data'
            if diff:
                return Result('different', a.key, i, (diff & -diff).bit_length() - 1, kind)
    return Result('equal')
