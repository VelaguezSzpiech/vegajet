# SPDX-License-Identifier: AGPL-3.0-only
"""Differential test: compiled GGML C vs gguf-py's separate NumPy decoders."""
import hashlib
import re
import struct
import subprocess
import sys

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def samples(name, size, seed):
    rng = np.random.default_rng(seed)
    if name == 'BF16':
        floats = np.linspace(-7, 7, 96, dtype='<f4')
        return (floats.view('<u4') >> 16).astype('<u2').view('u1').reshape(-1, 2)
    x = rng.integers(0, 256, (96 if name == 'Q8_0' else 24, size), dtype=np.uint8)
    for i, pattern in enumerate([0, 255, 0x55, 0xaa]):
        x[i].fill(pattern)
    if name == 'IQ2_XS':
        # Cover the full 9-bit grid and all parity-sign indices in 16 blocks.
        for i in range(512):
            struct.pack_into('<H', x[4+i//32], 2+2*(i%32), i | ((i % 128) << 9))
    d = {'Q2_K': size-4, 'Q3_K': size-2}.get(name, 0)
    for i, block in enumerate(x):
        scale = (0.5, 1, -0.75, 2**-24, 0, 0.03125, 0.333, -1.375)[i % 8]
        if name == 'IQ2_XS' and 4 <= i < 20 and not scale:
            scale = 0.125
        struct.pack_into('<e', block, d, scale)
        if name in ('Q2_K', 'Q4_K', 'Q5_K'):
            struct.pack_into('<e', block, d+2, (i+1)/128)
    return x


def scalar(name, blocks, llama):
    """Independent per-element arithmetic for the priority three (only grid data shared)."""
    if name == 'IQ2_XS':
        common = (llama/'ggml/src/ggml-common.h').read_text()
        section = common.split('iq2xs_grid, 512)', 1)[1].split('GGML_TABLE_END()', 1)[0]
        grid = [int(x, 16).to_bytes(8, 'little') for x in re.findall(r'0x[0-9a-fA-F]+', section)]
        require(len(grid) == 512, 'IQ2_XS grid length')
    for row in blocks:
        raw = bytes(row)
        d = struct.unpack_from('<e', raw)[0]
        if name == 'Q1_0':
            mask = int.from_bytes(raw[2:], 'little')
            for i in range(128):
                yield d if mask & (1 << i) else -d
        elif name == 'IQ2_XS':
            for i in range(256):
                word = struct.unpack_from('<H', raw, 2+2*(i//8))[0]
                signs = word >> 9
                negative = (signs >> (i%8)) & 1 if i%8 != 7 else signs.bit_count() % 2
                magnitude = grid[word & 511][i%8]
                scale = (raw[66+i//32] >> (4*((i//16)%2))) & 15
                yield (-1 if negative else 1) * magnitude * d * (2*scale+1) / 8
        elif name == 'Q4_K':
            dm = struct.unpack_from('<e', raw, 2)[0]
            s = raw[4:16]
            for i in range(256):
                group, lane = divmod(i, 32)
                j = group % 4
                scale = s[j] & 63 if group < 4 else (s[8+j] & 15) + 16*(s[j] >> 6)
                minimum = s[4+j] & 63 if group < 4 else (s[8+j] >> 4) + 16*(s[4+j] >> 6)
                q = (raw[16+32*(group//2)+lane] >> (4*(group%2))) & 15
                yield d*scale*q - dm*minimum


def compare(llama, traits, names):
    sys.path.insert(0, str(llama/'gguf-py'))
    from gguf import quants as ref
    require(sys.byteorder == 'little', 'requires little endian GGML')
    require((llama/'gguf-py/gguf/quants.py').samefile(ref.__file__), 'wrong reference module')
    results = {}
    for name in sorted(names - {'F32'}):
        code, width, size, _ = traits[name]
        qt = ref.GGMLQuantizationType[name]
        require((int(qt), *ref.GGML_QUANT_SIZES[qt]) == (code, width, size), name+' ABI mismatch')
        args = ['./decode', name, str(code), str(width), str(size)]
        blocks = samples(name, size, 1229+code)
        blob = blocks.tobytes()
        for bad, payload, rc in [(args, blob[:-1], 4), (args, b'', 4),
                                 (args[:2]+['999']+args[3:], blob, 3),
                                 (args[:-1]+[str(size+1)], blob, 3)]:
            test = subprocess.run(bad, input=payload, stdout=subprocess.PIPE)
            require(test.returncode == rc and not test.stdout, f'{name}: reject {bad}, {len(payload)} bytes')
        def decode(data):
            return np.frombuffer(subprocess.check_output(args, input=data), dtype='<f4')
        got = decode(blob)
        want = ref.dequantize(blocks, qt).ravel()
        require(got.size == want.size == len(blocks)*width and np.isfinite(got).all(), name+' invalid output')
        diff = np.flatnonzero(got != want)
        if diff.size:
            i = int(diff[0])
            raise ValueError(f'{name} block {i//width} lane {i%width}: C={got[i]} numpy={want[i]}')
        third = name in ('IQ2_XS', 'Q1_0', 'Q4_K')
        if third:
            own = np.fromiter(scalar(name, blocks, llama), dtype='<f4')
            require(np.array_equal(own, got), name+' independent scalar mismatch')
        if name in ('IQ4_NL', 'Q8_0'):
            row_bytes = 54 if name == 'IQ4_NL' else 3264
            native = b''.join(subprocess.check_output(['./layout', name], input=blob[i:i+row_bytes])
                              for i in range(0, len(blob), row_bytes))
            require(native == got.tobytes(), name+' native host row mismatch')
            for stride in ((96, 192, 53) if name == 'IQ4_NL' else (6144, 3263)):
                require(subprocess.run(['./layout', name], input=bytes(stride)).returncode == 4,
                        f'{name} accepted wrong row stride {stride}')
        # A payload error with valid length must be visible to the comparison.
        damaged = bytearray(blob)
        if name in ('Q4_K', 'Q5_K'):
            damaged[16] ^= 0x80  # zero subscale masks this code change
            require(np.array_equal(decode(damaged), want), name+' zero scale ignored')
            damaged[size+16] ^= 0x80  # all-one subscales in block 1
        else:
            damaged[2] ^= 0x80
        require(np.any(decode(damaged) != want), name+' mutation missed')
        results[name] = dict(id=code, elements=width, bytes=size, blocks=len(blocks), scalar_checked=third,
                             values=got.size, max_abs=float(np.max(np.abs(got-want))),
                             bit_differences=int(np.count_nonzero(got.view('u4') != want.view('u4'))),
                             input_sha256=hashlib.sha256(blob).hexdigest(),
                             output_sha256=hashlib.sha256(got.tobytes()).hexdigest(), negatives=5)
    return results
