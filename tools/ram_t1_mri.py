#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Summarize paired IQ M1 tag intervals without comparing GPU clock origins."""
import collections
import statistics
import sys

HC = 'a_upload ffn_post a_pre qa kv qa_kv prepare comp_value comp_gate a_download f_upload attn_post f_pre router f_download'.split()
ATTN = 'attn_inputs qb rope csa inverse oa ob attn_return'.split()
FFN = 'shared_gu shared_down hot_slots hot_gu hot_down cold_slots cold_gu cold_down ffn_return'.split()


def report(lines):
    groups = collections.defaultdict(dict)
    if next(lines).split() != 'pos rank layer op ticks us_including_stamp'.split():
        raise ValueError('bad header')
    for line in lines:
        p, r, layer, op, ticks, _ = line.split()
        g = groups[int(p), int(layer), int(r)]
        if op in g or int(ticks) <= 0 or op not in HC + ATTN + FFN + ['empty']:
            raise ValueError(line)
        g[op] = int(ticks) / 25  # ds41_tag_mri.hpp, gfx906
    positions = {k[0] for k in groups}
    if positions and min(positions) == 1000:
        if positions != set(range(1000, 1008)):
            raise ValueError('incomplete long MRI')
    elif not positions or min(positions) != 0 or len(positions) != max(positions)+1:
        raise ValueError('missing MRI positions')
    keys = [(p, l) for p in sorted(positions) for l in range(40)]
    if len(groups) != 3 * len(keys):
        raise ValueError('incomplete TP3 capture')
    ops = set().union(*(set(g) for g in groups.values()))
    peer = bool(ops.intersection(HC))
    fanout = bool(ops.intersection({'qa', 'kv', 'qa_kv', 'comp_value', 'comp_gate'}))
    upload = 'f_upload' in ops
    for p, l in keys:
        pattern = set(groups[p, l, 1])
        required = {'empty', *ATTN, 'shared_gu', 'shared_down', 'ffn_return'}
        for side in ('hot', 'cold'):
            if side + '_slots' in pattern:
                required.update(side + '_' + x for x in ('slots', 'gu', 'down'))
        if required != pattern or not pattern.intersection({'hot_slots','cold_slots'}) or set(groups[p,l,2]) != pattern:
            raise ValueError(f'bad stamp sequence pos={p} layer={l}')
        if peer:
            required.update({'a_pre', 'f_pre', 'attn_post', 'a_download', 'f_download'})
            if l not in (0, 1, 14):  # token entry and 1214 Engram sites
                required.add('ffn_post')
            else:
                required.add('a_upload')
            if upload:
                required.update({'a_upload', 'f_upload'})
            if 'router' in ops:
                required.add('router')
            if fanout:
                if 'qa_kv' in groups[p, l, 0]:
                    required.add('qa_kv')
                else:
                    required.update({'qa', 'kv'})
                if 'prepare' in ops and l not in (2, 8, 14, 20, 24, 28, 32, 36):
                    required.add('prepare')
                if l in (2, 8, 14, 20):
                    required.add('comp_value')
                if l in (2, 8, 14):
                    required.add('comp_gate')
        if set(groups[p,l,0]) != required:
            raise ValueError(f'bad rank-zero sequence pos={p} layer={l}')
    labels = [op for op in HC if op in ops] + ATTN + FFN
    rows = []
    for r in range(3):
        samples = [groups[p, l, r] for p, l in keys]
        empty = statistics.median(g['empty'] for g in samples)
        print(f'MEASURED rank={r} empty_median_us={empty:.2f} sites={len(keys)}')
        rows.append({op: sum(g[op]-empty for g in samples if op in g) / len(samples) for op in labels})
    print('DERIVED us/layer by rank, mean over ALL sites, absent=0, median empty subtracted; not additive across ranks')
    for op in sorted(labels,key=lambda k:-max(row[k] for row in rows)):
        print(f'{op:14}', *(f'{row[op]:7.2f}' for row in rows))


if __name__ == '__main__':
    with open(sys.argv[1]) as f:
        report(f)
