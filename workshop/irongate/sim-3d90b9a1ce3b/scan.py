"""scan.py FILES...: instructions of these kernels that emu.cpp does not know."""
import collections
import sys
import card
import isa
n, bad = 0, collections.Counter()
for f in sys.argv[1:]:
    try:
        c = isa.Code(f)
    except Exception as e:
        print('SKIP', f.split('/')[-1], str(e)[:80])
        continue
    code = {}
    orig = card.LIB.emu_prog
    class Keep:
        pass
    ops = []
    def grab(o, k, d, nd):
        ops.append((o, k))
        return orig(o, k, d, nd)
    grab.restype = None
    lib = card.LIB
    real, lib.emu_prog = lib.emu_prog, grab
    card.compile_code(c)
    lib.emu_prog = real
    n += 1
    o, k = ops[0]
    for q in range(k):
        if o[q].code < 0:
            i = c.ins[q]
            bad[i.op, ' '.join(f'{a}:{b}' if a in ('neg_lo', 'mul', 'div', 'omod', 'neg_hi') else '' for a, b in i.mods.items()).strip()] += 1
print(n, 'files;', bad.most_common(60))
