#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU replay of @in16 @gateN-0 on a one-row attention chain.

Use the position-100 dump from hy41_chain_score and pass the reference's
results.json (same modules, no early tiles). The headline score charges the
extra input launch time against the four-launch chain. Other positions are
reported as deltas only, not absolute predictions of the sparse layers.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np
import hy41_chain_score as chain


def shift(input_args, core_args, tiles):
    """Reproduce beside_step's window-only split; each gate tile is 64 rows."""
    x, segments = struct.unpack_from('<QI', input_args)
    heads, sparse = struct.unpack_from('<II', core_args, 56)
    w, gx, y, total = struct.unpack_from('<3QI', core_args, 96)
    if (segments != 2 or sparse or gx != x or total != 4 * heads or
            struct.unpack_from('<2I', input_args, 16) != (16, 25)):
        raise ValueError('expected a window launch without early gate tiles')
    if not 0 <= tiles < min(80, total):
        raise ValueError('invalid early gate split')
    if not tiles:
        return input_args, core_args
    a, b = bytearray(input_args), bytearray(core_args)
    struct.pack_into('<I', a, 8, 3)
    struct.pack_into('<I', a, 24, 25 + tiles)
    struct.pack_into('<Q', a, 48, w)
    struct.pack_into('<Q', a, 80, y)
    struct.pack_into('<Q', b, 96, w + tiles * 48 * 4352)
    struct.pack_into('<QI', b, 112, y + tiles * 256, total - tiles)
    return bytes(a), bytes(b)


def shift_to_qk(qk, core, tiles, tiles_per_group=2):
    """CPU experiment: move a gate prefix to the a591c237 QKG argument layout.

    Apply after shift() on window layers. Unlike the input launch, QKG does
    not use the index segment, so the move is also valid on sparse layers.
    Return both argument blocks and both updated workgroup counts.
    """
    if len(qk) != 104 or len(core) != 208:
        raise ValueError('expected LinQkKA and BesideKA')
    heads, pos, sparse = struct.unpack_from('<3I', qk, 88)
    core_heads, core_sparse = struct.unpack_from('<2I', core, 56)
    core_pos, = struct.unpack_from('<I', core, 200)
    if not 1 <= heads <= 32 or (heads, pos, sparse) != (core_heads, core_pos, core_sparse):
        raise ValueError('mismatched QK and core launches')
    count, store, w, x, y, total = struct.unpack_from('<2I3QI', core, 88)
    if not all((w, x, y)) or not 0 <= tiles < total <= heads * 4:
        raise ValueError('invalid gate range')
    if tiles_per_group not in (1, 2) or tiles % tiles_per_group:
        raise ValueError('incomplete gate workgroup')
    qkg = qk + struct.pack('<3Q2I', w, x, y, tiles, 0)
    updated = bytearray(core)
    struct.pack_into('<Q', updated, 96, w + tiles * 48 * 4352)
    struct.pack_into('<QI', updated, 112, y + tiles * 256, total - tiles)
    return qkg, bytes(updated), heads * 4 + 1 + tiles // tiles_per_group, count + store + total - tiles


def position(qk, core, pos):
    """Recreate the default window plan, including the 100-group threshold."""
    if not 0 <= pos < 2048:
        raise ValueError('outside replay context')
    heads, sparse = struct.unpack_from('<II', core, 56)
    if sparse or struct.unpack_from('<I', core, 204)[0]:
        raise ValueError('expected default window plan')
    count = min(pos + 1, 512)
    blocks, chunks, sub = (count + 15) // 16, (heads + 3) // 4, 1
    while sub < 4 and ((blocks + sub - 1) // sub) * chunks > 100:
        sub *= 2
    rows = (blocks + sub - 1) // sub
    a, b = bytearray(qk), bytearray(core)
    struct.pack_into('<I', a, 92, pos)
    struct.pack_into('<7I', b, 64, pos + 1 - count, count, blocks, sub, rows, chunks, rows * chunks)
    struct.pack_into('<I', b, 200, pos)
    return bytes(a), bytes(b)


def prepare(opts, header, rank, args, spans):
    memory = chain.inputs(opts.model, header, rank, 2, args, spans)
    lines = [s.split() for s in opts.dump.read_text().splitlines() if int(s.split()[1]) == rank]
    row, = [r for r in lines if r[0] == 'LAUNCH' and r[2:4] == ['2', 'vj_hy41_lin_in4']]
    a = bytes.fromhex(row[8])
    assert len(a) == 112 and row[5] == '25'
    for r in lines:
        if r[0] == 'MEM':
            base, size = map(int, r[2:4])
            if base not in memory and any(base <= x < base + size for x in struct.unpack('<14Q', a)):
                memory[base] = np.zeros((size + 4095) & ~4095, 'u1')
    tensors = {t.name: t for t in header.tensors}
    for off, name, rows in [(32, 'q_a', 1024), (40, 'kv_a_mqa', 576)]:
        w = chain.matrix(opts.model, header, tensors[f'blk.2.attn_{name}.weight'], rows, 3072, 0)
        chain.view(memory, a, off)[:len(w)] = w
    chain.view(memory, a, 96)[:4096].view('f4')[:] = 1
    if opts.pos != 100:
        hist = chain.view(memory, args[1], 8)[:1024 * 576 * 2].view('f2')
        hist[:] = np.random.default_rng(opts.pos).normal(0, .1, len(hist))
    return a, memory


def save_summary(path, ref, pos, scores, core_times, ranks):
    """Publish only a complete sweep, never a partial rerun during a simulator update."""
    if scores.keys() != core_times.keys() or 0 not in scores:
        raise ValueError('incomplete tile sweep')
    if any(len(values) != ranks for table in (scores, core_times) for values in table.values()):
        raise ValueError('incomplete rank sweep')
    data = dict(version=ref['version'], dump=ref['dump'], pos=pos, ranks=ranks,
                early_delta_us=scores, reference_us=ref['scores'], core_us=core_times)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, allow_nan=False))
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'sim', 'modules', 'dump', 'reference'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--overlay', type=Path, help='optional directory with just the replacement modules')
    parser.add_argument('--summary', type=Path, help='save validated per-rank deltas for this simulator and launch dump')
    parser.add_argument('--pos', type=int, default=100)
    parser.add_argument('--first', action='store_true', help='rank zero sensitivity only')
    parser.add_argument('tiles', type=int, nargs='+')
    opts = parser.parse_args()
    if not __debug__ or min(opts.tiles) < 1:
        parser.error('enable assertions and pass positive tile counts')
    sys.path.insert(0, str(opts.sim))
    import card
    import isa
    ref = json.loads(opts.reference.read_text())
    assert ref['version'] == card.version() and ref['dump'] == hashlib.sha256(opts.dump.read_bytes()).hexdigest()
    print(card.version(), flush=True)
    header = chain.gguf_slice.parse_gguf_header(opts.model)
    names = ['vj_hy41_' + n for n in ('lin_in16', 'lin_qk_t', 'lin_query', 'q8s_val_t', 'q8s_one_l16')]
    codes = []
    for mod in ('rmi', *chain.MODULES):
        f = 'vj_hy41_' + mod + '.hsaco'
        root = opts.overlay if opts.overlay and (opts.overlay / f).exists() else opts.modules
        codes.append(isa.Code(str(root / f)))
    scores = {n: [] for n in [0, *opts.tiles]}
    core_times = {n: [] for n in scores}
    for rank, layer, rows, args, spans in chain.lists(opts.dump):
        if layer != 2 or (opts.first and rank):
            continue
        a, memory = prepare(opts, header, rank, args, spans)
        qk, core = position(args[0], args[1], opts.pos)
        if opts.pos == 100:
            assert (qk, core) == tuple(args[:2])
        groups, store = struct.unpack_from('<II', core, 88)
        tiles, = struct.unpack_from('<I', core, 120)
        original = chain.view(memory, core, 112)[:tiles * 256]
        for n in scores:
            aa, gg = shift(a, core, n)
            grid = [25 + n] + [int(r[5]) for r in rows]
            grid[2] = groups + store + tiles - n
            m = {k: v.copy() for k, v in memory.items()}
            times = []
            for i, ka in enumerate([aa, qk, gg, *args[2:]]):
                b = 1024 if i == 0 else int(rows[i - 1][7])
                f = card.launch(codes[i], names[i], ka, (grid[i] * b, 1, 1), (b, 1, 1),
                                list(m.items()), threads=1, dry=False, par={'dram': 520.})
                times.append(f['us'])
                if i == 0:
                    gate = chain.view(m, core, 112)[:tiles * 256]
                    assert np.array_equal(gate[n * 256:], original[n * 256:])
                    early = gate[:n * 256].copy()
            assert np.array_equal(gate[:n * 256], early)
            y = chain.view(m, args[3], 16)[:12288].view('f4')
            assert np.isfinite(y).all() and np.any(y)
            digest = chain.digest(m)
            if not n:
                baseline, cost = digest, sum(times)
                if opts.pos == 100:
                    for i, t in enumerate(times[1:]):
                        assert abs(t - ref[f'{rank}-2-{i}'][0]) < .001, 'stale reference timing'
            assert baseline == digest, (rank, n, 'buffer mismatch')
            delta = chain.LAYERS[2] * (sum(times) - cost)
            scores[n].append(delta)
            core_times[n].append(times[2])
            print('rank', rank, 'early', n, 'us', *[round(x, 3) for x in times],
                  'delta', round(delta, 3), 'bits equal', flush=True)
    if opts.summary:
        save_summary(opts.summary, ref, opts.pos, scores, core_times, 1 if opts.first else 3)
    for n, deltas in scores.items():
        if opts.pos == 100 and not opts.first:
            assert len(deltas) == 3
            print('SCORE', n, round(max(x + y for x, y in zip(ref['scores'], deltas)), 3))
        else:
            print('DELTA', n, *[round(x, 3) for x in deltas])


if __name__ == '__main__':
    main()
