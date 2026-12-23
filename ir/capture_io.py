# SPDX-License-Identifier: AGPL-3.0-only
"""Bounded VJCAP v1 reader. Callers must provide an independent ordered manifest.

Manifest entries are (step, layer, rank, op_index, output, opcode, dtype,
byte_extent); the extent is the expected one-dimensional output shape in bytes.
"""
import os
import stat
import struct
try:
    from .offline_divergence import Sample, Result, compare, MAX_BYTES, MAX_SAMPLES
except ImportError:
    from offline_divergence import Sample, Result, compare, MAX_BYTES, MAX_SAMPLES

_MAGIC = b'VJCAP\0\0\1'
_HEADER = struct.Struct('<8sIIQ')
_RECORD = struct.Struct('<8IQ')
_MAX_FILE = _HEADER.size + MAX_SAMPLES * _RECORD.size + MAX_BYTES
# Output contracts for ArResRmsQ8, ActMulQ8 and QuantizeF32 with dequantized output.
_CONTRACT = {1: (0, 1, 0), 9: (1, 0), 16: (1, 0, 0)}

def _read(f, n):
    value = f.read(n)
    if len(value) != n:
        raise ValueError('truncated capture')
    return value

def load(path):
    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > _MAX_FILE:
            raise ValueError('invalid file size or type')
        with os.fdopen(fd, 'rb') as f:
            fd = -1
            magic, version, count, payload = _HEADER.unpack(_read(f, _HEADER.size))
            if magic != _MAGIC or version != 1 or count > MAX_SAMPLES or payload > MAX_BYTES:
                raise ValueError('invalid header')
            samples, metadata, total = [], [], 0
            for _ in range(count):
                step, layer, rank, index, output, opcode, dtype, flags, n = _RECORD.unpack(_read(f, _RECORD.size))
                if opcode not in _CONTRACT or output >= len(_CONTRACT[opcode]) or dtype != _CONTRACT[opcode][output]:
                    raise ValueError('invalid opcode or dtype')
                if flags & ~1 or not n or (dtype == 0 and n % 4):
                    raise ValueError('invalid record')
                size = n * (2 if flags & 1 else 1)
                total += size
                if total > MAX_BYTES or total > payload:
                    raise ValueError('payload limit')
                data = _read(f, n)
                mask = _read(f, n) if flags & 1 else None
                samples.append(Sample(step, layer, rank, index, data, mask, output))
                metadata.append((step, layer, rank, index, output, opcode, dtype, n))
            if total != payload or f.read(1):
                raise ValueError('payload size or trailing bytes')
            return samples, metadata
    finally:
        if fd >= 0:
            os.close(fd)

def load_pair(a, b, expected):
    if expected is None:
        raise ValueError('expected manifest required')
    expected = list(expected)
    if not expected or len(expected) > MAX_SAMPLES or len(set(expected)) != len(expected):
        raise ValueError('invalid manifest')
    left, lm = load(a)
    right, rm = load(b)
    for got in (lm, rm):
        if got != expected:
            return Result('misaligned', detail='manifest')
    return compare(left, right, enabled=True)
