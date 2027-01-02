#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_icache.py MODDIR LIST [--order K1,K2,..] [--skip skip.json] [--emit FILE]
Which 64-byte code lines has each launch of a step to fetch again? A model of the instruction cache of gfx906 (32 KiB, 4 ways, 64-byte lines,
least recently used, shared by three compute units), walked over the launch list of tools/hy41_arm_list.cpp.
Two placements: 'today' = every module at the start of its own 2 MiB range, as Device::load_hsaco_staged does it; 'packed' = the functions of
the arm one after the other in one range. skip.json: {kernel: [[from, to], ...]} byte ranges of a function that this arm never executes.
--emit writes "PACK kernel waves next1,next2" in packing order for hy41_engine --code-list: next = kernels that follow it at least twice in a step.
A model, not a measurement: every line of a function counts as used once per launch unless it is in skip.json."""
import collections, glob, json, os, struct, sys
SETS, WAYS, LINE = 128, 4, 64

def functions(path):
    b = open(path, 'rb').read()
    shoff, = struct.unpack_from('<Q', b, 40); n, = struct.unpack_from('<H', b, 60); out = {}
    sh = [struct.unpack_from('<IIQQQQIIQQ', b, shoff + 64*i) for i in range(n)]
    for s in sh:
        if s[1] != 2: continue
        strtab = sh[s[6]]
        for i in range(s[5]//24):
            name, info, _, _, value, size = struct.unpack_from('<IBBHQQ', b, s[4] + 24*i)
            if info & 15 == 2: out[b[strtab[4]+name:b.index(b'\0', strtab[4]+name)].decode()] = (value, size)
    return out

def simulate(launches, place, skip):
    sets = [collections.OrderedDict() for _ in range(SETS)]; miss = collections.defaultdict(list)
    for rnd in range(2):                                  # the second step counts, the first one fills the cache
        for layer, k, what in launches:
            va, size = place[k]; m = 0
            for line in range(va//LINE, (va+size-1)//LINE+1):
                at = line*LINE-va
                if any(a <= at and at+LINE <= e for a, e in skip.get(k, [])): continue
                s = sets[line % SETS]
                if line in s: s.move_to_end(line)
                else:
                    m += 1; s[line] = 1
                    if len(s) > WAYS: s.popitem(last=False)
            if rnd: miss[what, k].append(m)
    return miss

def main(a):
    moddir, lst = a[0], a[1]; opt = dict(zip(a[2::2], a[3::2]))
    skip = json.load(open(opt['--skip'])) if '--skip' in opt else {}
    raw = [x.split() for x in open(lst)]; launches = [(int(x[1]), x[2], x[3]) for x in raw]
    today = {}; size = {}
    for i, f in enumerate(sorted(glob.glob(moddir+'/*.hsaco'))):
        for k, (v, s) in functions(f).items(): today[k] = ((i+1)*0x200000+v, s); size[k] = s
    used = opt['--order'].split(',') if '--order' in opt else []
    for _, k, _ in launches:
        if k not in used: used.append(k)
    at = 0; packed = {}
    for k in used: packed[k] = (at, size[k]); at += (size[k]+63)//64*64+0
    A, B = simulate(launches, today, skip), simulate(launches, packed, skip)
    print(f'{"part":26s}{"kernel":28s}{"n":>4s}{"bytes":>7s}{"lines":>7s}{"today":>8s}{"packed":>8s}   lines fetched per step')
    ta = tb = 0
    for key in sorted(A, key=lambda k: -sum(A[k])):
        x, y = sum(A[key]), sum(B[key]); ta += x; tb += y
        print(f'{key[0]:26s}{key[1]:28s}{len(A[key]):4d}{size[key[1]]:7d}{(size[key[1]]+63)//64:7d}{x:8d}{y:8d}')
    print(f'all: {len(launches)} launches, {len(used)} kernels, {at} bytes of code; lines fetched per step: today {ta}, packed {tb}')
    for l in (6, 9, 30, 33): print(f'layer {l}: {sum(size[k] for k in {k for q, k, _ in launches if q == l})} bytes of code')

    if '--emit' in opt:
        after = collections.defaultdict(collections.Counter); waves = {}
        for x, y in zip(raw, raw[1:]+raw[:1]): after[x[2]][y[2]] += 1
        for x in raw: n = int(x[4])*int(x[5])*((int(x[6])+63)//64); waves[x[2]] = min(n, waves.get(x[2], n))
        with open(opt['--emit'], 'w') as f:
            for k in used:
                nxt = [n for n, c in after[k].most_common(6) if n != k and (c > 1 or len(after[k]) == 1)]
                f.write(f'PACK {k} {waves[k]} {",".join(nxt) or "-"}\n')

if __name__ == '__main__': main(sys.argv[1:])
