"""Count distinct 64-byte lines per wave instruction, not HBM transactions.

The current row1 mapping consumes four consecutive Q5_K blocks per wave,
including when a wave crosses a row boundary at K=768 or K=1280.
"""


def addresses(block, lane, tiled):
    if tiled:
        base, idx = divmod(block, 4)
        origin = base * 704
        return (origin + idx*128 + lane*8,
                origin + 512 + idx*32 + (lane % 4)*8,
                origin + 640 + idx*16)
    origin = block*176
    return origin + lane*8, origin + 128 + (lane % 4)*8, origin + 160


def count(tiled):
    lines = [set(), set(), set()]
    seen = set()
    for tid in range(64):
        block, lane = divmod(tid, 16)
        offsets = addresses(block, lane, tiled)
        for stream, (start, width) in enumerate(zip(offsets, (8, 8, 16))):
            assert start % width == 0 and 0 <= start <= 704-width
            lines[stream].add(start // 64)
            seen.update(range(start, start + width))
    assert seen == set(range(704))
    return tuple(map(len, lines))


if __name__ == '__main__':
    print('64 B line references per wave (low, high, header):', count(False), '->', count(True))
    for name, rows, cols in [('qb', 12288, 1280), ('oa', 3072, 4096), ('ob', 5120, 3072),
                             ('gu', 1536, 5120), ('down', 5120, 768)]:
        n = cols // 256
        step = n * (4 if n % 4 else 1)
        assert step % 4 == 0 and rows*n % step == 0
        waves = rows*n // 4
        print(name, 'weight bytes', waves*704, 'loop wave iterations', waves,
              'line references', waves*sum(count(False)), '->', waves*sum(count(True)))
