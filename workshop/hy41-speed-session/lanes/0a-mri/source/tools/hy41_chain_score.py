#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Score a module overlay on the four adjacent one-row attention launches.

First run 'base' with the position-100 launch dump and the @trips @t2qk
@query module directory. This saves the exact inputs at each boundary, using
real Q8 matrices but generated history and incoming activations. Then put
replacement modules under ROOT/VARIANT and score VARIANT. Equality of every
buffer at each modified boundary lets us reuse the other launch measurements.
Keep ROOT private: the snapshots contain weights. Do not run with python -O.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np
import gguf_slice

MODULES = ('trips2', 'lin_query', 'trips', 'q8s_attn')
LAYERS = {0: 12, 2: 30}


def matrix(file, header, tensor, rows, cols, first, columns=False):
    """GGUF Q8_0 row or column shard -> q8s_pack_native record order."""
    assert tensor.ggml_type == 8 and rows % 64 == cols % 64 == 0
    offset = 0 if columns else first * cols // 32 * 34
    size = rows * tensor.dims[0] // 32 * 34
    assert offset + size <= tensor.nbytes
    with file.open('rb') as f:
        f.seek(header.data_offset + tensor.offset + offset)
        blocks = np.fromfile(f, 'u1', size).reshape(rows, -1, 34)
    if columns:
        blocks = blocks[:, first // 32:(first + cols) // 32]
    shape = (rows // 64, cols // 64)
    records = blocks.reshape(shape[0], 64, shape[1], 2, 34).transpose(0, 2, 1, 3, 4)
    packed = np.empty((*shape, 4352), 'u1')
    packed[:, :, :256] = records[..., :2].reshape(*shape, 256)
    q = records[..., 2:].reshape(*shape, 64, 4, 16)
    packed[:, :, 256:] = q.transpose(0, 1, 3, 2, 4).reshape(*shape, 4096)
    return packed.ravel()


def lists(dump):
    allocations = {r: [] for r in range(3)}
    cases = {(r, l): [] for r in range(3) for l in LAYERS}
    for line in dump.read_text().splitlines():
        p = line.split()
        rank, layer = map(int, p[1:3])
        if p[0] == 'MEM':
            allocations[rank].append((layer, int(p[3])))
        elif layer in LAYERS and (p[4] in ('q_b+k_b+norm', 'values', 'out') or p[4].startswith('attend+gate')):
            cases[rank, layer].append(p)
    for (rank, layer), rows in cases.items():
        assert len(rows) == 4 and [p[4].split('+')[0] for p in rows] == ['q_b', 'attend', 'values', 'out']
        args = [bytes.fromhex(p[8]) for p in rows]
        spans = []
        for ka in args:
            words = struct.unpack_from('<%dQ' % (len(ka) // 8), ka)
            spans.append([(a, n) for a, n in allocations[rank] if any(a <= x < a + n for x in words)])
        yield rank, layer, rows, args, spans


def view(memory, ka, offset):
    address, = struct.unpack_from('<Q', ka, offset)
    for base, array in memory.items():
        if base <= address < base + array.size:
            return array[address - base:]
    raise ValueError(f'no allocation for {address:#x}')


def inputs(model, header, rank, layer, args, spans):
    rng = np.random.default_rng(rank * 10 + layer)
    memory = {}
    for a, n in sorted(set().union(*spans)):
        y = np.zeros((n + 4095) & ~4095, 'u1')
        if n < 2_000_000:
            y.view('f4')[:] = rng.standard_normal(len(y) // 4, dtype=np.float32) * .05
        memory[a] = y
    tensors = {t.name: t for t in header.tensors}
    nh, = struct.unpack_from('<I', args[1], 56)
    widths = (11, 11, 10) if layer == 0 else (22, 21, 21)
    assert nh == widths[rank] and struct.unpack_from('<I', args[0], 92)[0] == 100
    first = sum(widths[:rank])
    prefix = f'blk.{layer}.attn_'
    for i, off, name, rows, cols, start in (
        (0, 0, 'q_b', nh * 256, 1024, first * 256),
        (0, 8, 'k_b', nh * 512, 192, first * 512),
        (1, 96, 'gate', nh * 256, 3072, first * 256),
        (2, 8, 'v_b', nh * 256, 512, first * 256),
        (3, 0, 'output', 3072, nh * 256, first * 256),
    ):
        tensor = tensors[prefix + name + '.weight']
        w = matrix(model, header, tensor, rows, cols, start, name == 'output')
        view(memory, args[i], off)[:len(w)] = w
    view(memory, args[0], 16)[4096:4160].view('f4')[:] = 64.
    view(memory, args[1], 48)[:64] = 0
    kv = view(memory, args[1], 8)[:128 * 576 * 2].view('f2')
    kv[:] = np.random.default_rng(layer).normal(0, .1, len(kv))
    sinks = tensors[prefix + 'sinks.weight']
    pos = header.data_offset + sinks.offset + first * 4
    view(memory, args[1], 16)[:nh * 4] = np.fromfile(model, 'u1', nh * 4, offset=pos)
    return memory


def digest(memory):
    h = hashlib.sha256()
    for a in sorted(memory):
        h.update(memory[a])
    return h.hexdigest()


def load_isolated(specs, load):
    """The old<new notation matches the engine's variant code list."""
    result = {}
    for spec in specs:
        names, path = spec.split('=', 1)
        old, new = names.split('<')
        if not new.startswith(old + '_') or old in result:
            raise ValueError(f'not a unique renamed variant: {names}')
        code = load(path)
        if set(code.kd) != {new}:
            raise ValueError(f'expected only {new} in {path}')
        result[old] = (code, new)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant')
    parser.add_argument('--score-v2', action='store_true', help='bound candidate deltas by paired work and overlap')
    parser.add_argument('--isolated', action='append', default=[], metavar='OLD<NEW=HSACO',
                        help='score the exact single-symbol module delivered to the coordinator')
    for opt in ('sim', 'root', 'dump', 'modules', 'model'):
        parser.add_argument('--' + opt, required=True, type=Path)
    opts = parser.parse_args()
    if not __debug__ or not opts.variant or Path(opts.variant).name != opts.variant or opts.variant == '..':
        parser.error('expected a single variant name and enabled assertions')
    sys.path.insert(0, str(opts.sim))
    import card
    import isa
    dest = opts.root / opts.variant
    dest.mkdir(exist_ok=True)
    cache = opts.root / 'base'
    base = dest == cache
    if opts.score_v2:
        if base:
            parser.error('generate base snapshots first, then pair the variant')
        import hy41_score_v2 as v2
    controls = {}
    mods = opts.modules if base else dest
    paths = [mods / f'vj_hy41_{name}.hsaco' for name in MODULES]
    codes = {i: isa.Code(str(path)) for i, path in enumerate(paths) if path.exists()}
    isolated = load_isolated(opts.isolated, isa.Code)
    if base and isolated:
        parser.error('isolated modules cannot be part of the baseline')
    if not (codes or isolated) or (base and len(codes) != 4):
        parser.error('missing modules')
    used = set()
    signature = dict(version=card.version(), dump=hashlib.sha256(opts.dump.read_bytes()).hexdigest())
    if base:
        header = gguf_slice.parse_gguf_header(opts.model)
        db = signature.copy()
    else:
        db = json.loads((cache / 'results.json').read_text())
        assert all(db[k] == v for k, v in signature.items())
    print(card.version(), file=sys.stderr)
    for r, l, rows, args, spans in lists(opts.dump):
        if base:
            memory = inputs(opts.model, header, r, l, args, spans)
        for i in range(4):
            original = name = rows[i][3] + ('_t' if i in (0, 2) else '')
            if name in isolated:
                if i in codes:
                    parser.error(f'ambiguous replacement for {name}')
                used.add(name)
                code, name = isolated[name]
            elif i in codes:
                code = codes[i]
            else:
                continue
            key = f'{r}-{l}-{i}'
            snap = cache / (key + '.npz')
            if base:
                seg = {a: memory[a] for a, _ in sorted(spans[i])}
                np.savez(snap, **{str(a): x for a, x in seg.items()})
            else:
                with np.load(snap) as z:
                    seg = {int(a): z[a] for a in z.files}
            gx, gy, block = map(int, rows[i][5:8])
            old = digest(seg)
            launch_args = (args[i], (gx * block, gy, 1), (block, 1, 1))
            kw = dict(threads=1, dry=False, par={'dram': 520.})
            if opts.score_v2:
                if i not in controls:
                    controls[i] = isa.Code(str(opts.modules / f'vj_hy41_{MODULES[i]}.hsaco'))
                inputs_copy = {a: x.copy() for a, x in seg.items()}
                before = v2.launch(controls[i], original, *launch_args, list(inputs_copy.items()), **kw)
                assert digest(inputs_copy) == db[key][1] and abs(before['us'] - db[key][0]) < .001
                result = v2.launch(code, name, *launch_args, list(seg.items()), reference=before, **kw)
                print(key, 'raw', result['v2']['times']['stock'], 'scored', result['us'], file=sys.stderr)
            else:
                result = card.launch(code, name, *launch_args, list(seg.items()), **kw)
            d = digest(seg)
            assert old != d
            ok = base or d == db[key][1]
            print(key, name, round(result['us'], 3), ok, file=sys.stderr, flush=True)
            db[key] = [result['us'], d, ok]
            if base:
                nh, = struct.unpack_from('<I', args[1], 56)
                count = (nh * 1600, nh * 512, nh * 256, 3072)[i]
                y = view(memory, args[i], (32, 24, 24, 16)[i])[:count * 4].view('f4')
                assert np.isfinite(y).all() and np.any(y)
    if used != set(isolated):
        parser.error(f'no launch for {sorted(set(isolated) - used)}')
    scores = [sum(db[f'{r}-{l}-{i}'][0] * n for l, n in LAYERS.items() for i in range(4)) for r in range(3)]
    db['scores'] = scores
    (dest / ('results-v2.json' if opts.score_v2 else 'results.json')).write_text(json.dumps(db))
    print(scores, file=sys.stderr)
    if not all(db[f'{r}-{l}-{i}'][2] for r in range(3) for l in LAYERS for i in range(4)):
        sys.exit('different buffer contents')
    print('%.3f' % max(scores))


if __name__ == '__main__':
    main()
