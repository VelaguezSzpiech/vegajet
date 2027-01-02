#!/usr/bin/env python3
# Offline ELF, workgroup geometry and sequential-consistency mailbox model.
import re
import subprocess
import sys
from pathlib import Path
from random import Random

sys.path.insert(0, str(Path('../repo/tools').resolve()))
from vj_strict_gate import parse_amdhsa_notes, scan_disasm, audit_hsaco

symbols = {'vj_ds41_sol_csa': 128, 'vj_ds41_sol_csa_woa': 176}
base = {k['name']: k for k in parse_amdhsa_notes('../repo/build-gpu/hsaco/vj_ds41_sol_csa.hsaco')}
for path in ('vj_ds41_sol_csa.hsaco', 'vj_ds41_sol_csa_fast.hsaco'):
    kernels = {k['name']: k for k in parse_amdhsa_notes(path)}
    ds = scan_disasm(path)
    audit = audit_hsaco(path)
    assert kernels.keys() == symbols.keys()
    elf = subprocess.check_output(['readelf', '-SW', path], text=True)
    text = int(re.search(r'\.text\s+PROGBITS\s+\w+\s+\w+\s+(\w+)', elf)[1], 16)
    assert 0 < text <= 16*1024
    for name, explicit in symbols.items():
        k, d = kernels[name], ds[name]
        # Names of source parameters are irrelevant; compare every offset, size, kind.
        keys = ('offset', 'size', 'value_kind')
        layout = lambda v: [tuple(a.get(key) for key in keys) for a in v['args']]
        assert layout(k) == layout(base[name])
        assert k['kernarg_segment_size'] == base[name]['kernarg_segment_size'] == explicit+256
        assert [a['offset'] for a in k['args'] if a['value_kind'] == 'hidden_block_count_x'] == [explicit]
        assert 0 < k['vgpr'] <= 40 and k['wavefront'] == 64
        assert not any(k[x] for x in ('scratch', 'vgpr_spill', 'sgpr_spill'))
        assert not any(d[x] for x in ('flat', 'mul_u32', 's_bfe_i64', 'bad_decode', 'deny'))
        assert d['endpgm'] and d['ins'] and d['barriers']
        assert not any(audit[name][x] for x in ('terminal_hazards', 'load_use_hazard_details', 'barrier_hazards'))
        if explicit == 128:
            assert not d['atomics']
        else:
            assert d['global_atomics'] == 3  # one fan add, one helper XOR, one closer XOR site
    print(f'PASS {path}: both legacy ELF ABIs, hidden X=128/176, .text={text} B, ISA/resource assertions')


def run(h0, n, alias, order, rng, broken=False):
    first, end = h0//8, h0+n
    groups = (end+7)//8-first
    compact = n+48*groups
    legacy = 4*n+512*groups
    assert compact < legacy
    seen = [set() for _ in range(groups)]
    published = set()
    rows = [0]*(groups*1024)
    masks = [0]*(groups*2)
    fan = [0]*groups
    def required(g):
        start = (first+g)*8
        return set(range(max(h0,start),min(end,start+8)))
    def work(g, h):
        assert (set(range(h0,end)) if alias else required(g)) <= published
        assert h not in seen[g]
        seen[g].add(h)
        for tile in range(h,128,48):
            for wave in range(4):
                for pair in range(2):
                    rows[1024*g+tile*8+wave*2+pair] += 1
    # Producer, helper and individual closer-word XORs may interleave.
    todo = list(range(compact))
    if order == 'helpers-first':
        todo = todo[n:]+todo[:n]
    while todo:
        event = todo.pop(rng.randrange(len(todo)) if order == 'random' else 0)
        if isinstance(event, tuple):
            (k,) = event
            bits = masks[k]
            masks[k] ^= 0xffff if k%2 else 0xffffffff
            for i in range(16 if k%2 else 32):
                if bits >> i & 1 and not (broken and k == 0 and i == 0):
                    work(k//2, (k%2)*32+i)
        elif event < n:
            h = h0+event
            published.add(h)
            g = h//8-first
            q = 0 if alias else g
            fan[q] += 1
            if fan[q] == (n if alias else len(required(g))):
                fan[q] = 0
                todos = [(k,) for k in (range(2*groups) if alias else range(2*g,2*g+2))]
                if order == 'producers-first':
                    todo[0:0] = todos
                else:
                    todo.extend(todos)
        else:
            g, home = divmod(event-n,48)
            k, bit = 2*g+home//32, 1 << (home%32)
            before = masks[k]
            masks[k] ^= bit
            if before & bit:
                work(g,home)
    assert not any(masks) and not any(fan)
    assert all(x == 1 for x in rows)
    assert all(count == set(range(48)) for count in seen)


rng = Random(647)
for h0, n in [(0,22),(22,21),(43,21)]:
    for alias in (False,True):
        for order in ('helpers-first', 'producers-first'):
            run(h0,n,alias,order,rng)
        for _ in range(250):
            run(h0,n,alias,'random',rng)
try:
    run(22,21,True,'helpers-first',rng,broken=True)
except AssertionError:
    pass
else:
    raise AssertionError('missing-home negative control did not fail')
print('PASS 1,512 mailbox schedules: coverage, Q-after-read, zero reset, negative control')
