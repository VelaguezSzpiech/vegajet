#!/usr/bin/env python3
"""kernel.py CODE.hsaco [KERNEL --groups X[,Y,Z] --block X[,Y,Z] --args LIST] [--json FILE]
Forecast one compiled gfx906 kernel on an MI50 without a card and without writing a probe program.
Without KERNEL it lists the kernels and their arguments. LIST has one item per argument, in order:
  buf:BYTES  a buffer of zeros   rnd:BYTES  random floats   file:PATH  a buffer with the bytes of a file
  u32:N  i32:N  f32:X  u64:N
Example: kernel.py tests/values.hsaco flags --groups 1 --block 64 --args rnd:256,rnd:256,buf:4096"""
import argparse, json, os, struct, sys
import numpy as np
os.environ.setdefault('SIM_NOPAUSE', '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import card, isa

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('code'); p.add_argument('kernel', nargs='?'); p.add_argument('--groups', default='1'); p.add_argument('--block', default='64')
p.add_argument('--args', default=''); p.add_argument('--json')
a = p.parse_args()
code = isa.Code(a.code)
meta = {k: [x for x in v if not x['.value_kind'].startswith('hidden')] for k, v in code.meta().items()}
if not a.kernel:
    for k, v in meta.items():
        print(k, ' '.join(f'{x[".value_kind"]}:{x[".size"]}' for x in v))
    sys.exit(0)
if a.kernel not in meta:
    sys.exit(f'no kernel {a.kernel}; run without a kernel name for the list')
three = lambda s: tuple((list(map(int, s.split(',')))+[1, 1])[:3])
groups, block, items = three(a.groups), three(a.block), [x for x in a.args.split(',') if x]
if len(items) != len(meta[a.kernel]):
    sys.exit(f'{a.kernel} takes {len(meta[a.kernel])} arguments, got {len(items)}')
size = max([x['.offset']+x['.size'] for x in meta[a.kernel]]+[8])
ka, mem, va = bytearray(size), [], 1 << 44
rng = np.random.default_rng(1)
for item, x in zip(items, meta[a.kernel]):
    kind, _, val = item.partition(':')
    if kind in ('buf', 'rnd', 'file'):
        if kind == 'file':
            d = np.fromfile(val, np.uint8)
        else:
            n = int(val)
            d = np.zeros(n, np.uint8) if kind == 'buf' else rng.normal(size=(n+3)//4).astype(np.float32).view(np.uint8)[:n].copy()
        mem.append((va, d))
        b = struct.pack('<Q', va)
        va += (len(d)+(1 << 21)) & ~((1 << 21)-1)
    else:
        b = struct.pack({'u32': '<I', 'i32': '<i', 'f32': '<f', 'u64': '<Q'}[kind], float(val) if kind == 'f32' else int(val, 0))
    if len(b) != x['.size']:
        sys.exit(f'{item}: the kernel expects {x[".size"]} bytes here')
    ka[x['.offset']:x['.offset']+len(b)] = b
try:
    r = card.launch(code, a.kernel, bytes(ka), tuple(g*b for g, b in zip(groups, block)), block, mem, dry=False, threads=min(4, os.cpu_count() or 1))
except NotImplementedError as e:
    sys.exit(f'SIMULATOR FAILED: {e}')
d = card.DEFAULT
cyc = r['us']*d['clock'] or 1
busy = dict(arithmetic=r['alu']*d['valu_cost']/60/cyc, local_memory=r['lds']/60/cyc, address_unit=r['ta']/60/cyc, card_memory=r['dram_b']/d['dram']/cyc)
print(f'FORECAST {a.kernel}: {r["us"]:.2f} us   busy: '+'  '.join(f'{k} {100*v:.0f}%' for k, v in busy.items()))
if a.json:
    json.dump(dict(tool='irongate-sim', model=card.version(), kernel=a.kernel, groups=groups, block=block, us=r['us'], busy=busy), open(a.json, 'w'), indent=1)
