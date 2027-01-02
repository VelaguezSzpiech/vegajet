"""cmp.py A B SLIDE_K: raw arguments of two replays, launch by launch: every 8-byte word is equal or differs by exactly the slide."""
import sys, struct, collections
a, b = (open(p, 'rb').read() for p in sys.argv[1:3]); D = int(sys.argv[3]) << 39
at = n = same = moved = 0; bad = collections.Counter(); first = {}; still = collections.defaultdict(list)
if len(a) != len(b): sys.exit(f'FAIL: {len(a)} and {len(b)} bytes')
while at < len(a):
    if a[at:at+96] != b[at:at+96]: sys.exit(f'FAIL: launch {n} has another kernel, card, size or grid')
    k = struct.unpack_from('<I', a, at+4)[0]; name = a[at+32:at+96].split(b'\0')[0].decode(); at += 96
    for o in range(0, k//8*8, 8):
        x, y = struct.unpack_from('<Q', a, at+o)[0], struct.unpack_from('<Q', b, at+o)[0]
        if x == y:
            same += 1
            if 0x1000000000 <= x < 0x2800000000: still[name, o].append(x)
        elif y - x == D: moved += 1
        else: bad[name, o] += 1; first.setdefault((name, o), (hex(x), hex(y)))
    if a[at+k//8*8:at+k] != b[at+k//8*8:at+k]: bad[name, 'tail'] += 1
    at += k; n += 1
print(f'{n} launches, {same} words equal, {moved} moved by exactly the slide, {sum(bad.values())} other')
print('UNMOVED words that look like an old address (must all be pairs of two small numbers):')
for k, v in sorted(still.items()): print(' ', *k, len(v), 'high half', sorted({x >> 32 for x in v})[:40], 'low half up to', max(x & 0xffffffff for x in v))
for k, v in bad.most_common(20): print(' ', *k, v, first.get(k))
print('PASS' if not bad else 'FAIL')
