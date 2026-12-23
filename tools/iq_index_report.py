#!/usr/bin/env python3
"""Summarize a complete, combined iq_index_probe log. No card access."""
import argparse
import re
from pathlib import Path
from statistics import median

FULL = 1 << 20
HALF = FULL // 2
SIZES = (513, 1025, 17001, 32767, 32768, 32769, HALF, FULL-3, FULL)
LAYERS = (2, 20, 24, 28, 32, 36)
CALL = re.compile(r'MEASURED device index n=(\d+) layer=(\d+) first=(\d+) last=(\d+) card_us=([\d.]+) rep=(\d+)')
STAMP = re.compile(r'^0 0 (\d+) (idx_\w+) (\d+) ([\d.eE+-]+)$', re.M)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def schedule():
    for n in SIZES:
        for layer in LAYERS:
            if layer == 2 and n > HALF:
                continue
            for rep in range(6 if n in (HALF, FULL) else 1):
                yield n, layer, rep


def parse(text):
    variants = re.findall(r'index variant --(tp3|compact|radix|distributed|direct)\b', text)
    require(len(variants) == 1 and text.count('index probe PASS') == 1 and 'index probe FAIL' not in text,
            'expected one successful probe')
    variant = variants[0]
    if variant in ('radix', 'distributed', 'direct'):
        require('score, mask and ids bit identical n=1048575' in text, 'missing full image check')
    evicted = re.findall(r'MEASURED stats_(\d+) evicted_ms=(\d+)', text)
    require(len(set(k for k, _ in evicted)) == 3 and not any(int(v) for _, v in evicted), 'eviction or missing stats')
    publish = re.findall(r'MEASURED index append n=(\d+) us=([\d.]+)', text)
    require(tuple(int(k) for k, _ in publish) == SIZES, 'missing publication samples')
    calls = CALL.findall(text)
    order = list(schedule())
    require(len(calls) == len(order), 'incomplete timing data')
    stamps = STAMP.findall(text)
    require(bool(stamps) or 'idx_score' not in text, 'malformed MRI')
    cur = 0
    rows, picks = {}, {}
    for (n, layer, rep), (nk, lk, first, last, us, index) in zip(order, calls):
        require((int(nk), int(lk), int(index)) == (n, layer, rep), 'unexpected sample order')
        key = n, layer
        require(picks.setdefault(key, (first, last)) == (first, last), 'unstable first/last pick')
        row = dict(wall=float(us), score=0., select=0., pack=0.)
        if stamps:
            tags = ['score', 'select']
            if variant != 'tp3' and layer == 20 and n >= 32768:
                tags.append('pack')
            for tag in tags:
                require(cur < len(stamps), 'truncated MRI')
                l, name, ticks, duration = stamps[cur]
                require(int(l) == layer and name == 'idx_'+tag and int(ticks) > 0, 'incorrect MRI alignment')
                row[tag] = float(duration)
                cur += 1
        rows.setdefault(key, []).append(row)
    require(cur == len(stamps), 'extra MRI records')
    return variant, bool(stamps), {int(k):float(v) for k, v in publish}, rows


def report(text):
    variant, mri, append, rows = parse(text)
    lines = [f'{variant}: MEASURED us; MRI={mri} (includes stamps if enabled)',
             'rows layer first_wall median_wall' + (' score select pack' if mri else '')]
    wall = {}
    for key in [(HALF, 2)] + [(FULL, l) for l in LAYERS[1:]]:
        group = rows[key]
        med = {name:median(item[name] for item in group[1:]) for name in group[0]}
        wall[key] = med['wall']
        line = f'{key[0]} {key[1]} {group[0]["wall"]:.2f} {med["wall"]:.2f}'
        if mri:
            line += ' ' + ' '.join(f'{med[name]:.2f}' for name in ('score', 'select', 'pack'))
        lines.append(line)
    publication = 1.5*append[HALF]+append[FULL]
    total = publication+3*wall[HALF, 2]+sum(wall[FULL, l] for l in LAYERS[1:])
    lines.append(f'DERIVED full index us/token={total:.2f} incl publication={publication:.2f}; '
                 '3x half L2 + full L20/24/28/32/36 + 2.5 appends, excluding query projections. '
                 'Synthetic repeating keys and warm replays, not a measured decode.')
    return '\n'.join(lines)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('logs', type=Path, nargs='+')
    for path in ap.parse_args().logs:
        try:
            print(report(path.read_text()))
        except (OSError, ValueError) as exc:
            ap.error(f'{path}: {exc}')
