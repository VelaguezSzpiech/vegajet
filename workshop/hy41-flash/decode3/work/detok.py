#!/usr/bin/env python3
"""detok.py LOG|FILE.i32 ...   token numbers of a card log ("case X: ... out: ...") or an .i32 file as text, with the vocabulary of the Hy4.1 GGUF."""
import re, struct, sys
M = '/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf'

def vocab():
    f = open(M, 'rb')
    u = lambda fmt: struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    assert f.read(4) == b'GGUF'
    u('<I'); u('<Q'); kv = u('<Q')
    s = lambda: f.read(u('<Q'))
    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    def val(t):
        if t == 8: return s()
        if t == 9:
            et, n = u('<I'), u('<Q')
            if et == 8: return [s() for _ in range(n)]
            f.seek(size[et] * n, 1); return None
        f.seek(size[t], 1); return None
    for _ in range(kv):
        k = s(); v = val(u('<I'))
        if k == b'tokenizer.ggml.tokens': return v
    raise SystemExit('no vocabulary')

# byte-level BPE alphabet (GPT-2 style)
bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
for b in range(256):
    if b not in bs: bs.append(b); cs.append(256 + n); n += 1
rev = {chr(c): b for b, c in zip(bs, cs)}

V = vocab()
def text(ids):
    out = b''
    for i in ids:
        t = V[i].decode('utf-8', 'replace') if 0 <= i < len(V) else f'<{i}?>'
        if all(c in rev for c in t): out += bytes(rev[c] for c in t)
        else: out += t.replace('\u2581', ' ').encode()
    return out.decode('utf-8', 'replace')

for p in sys.argv[1:]:
    if p.endswith('.i32'):
        d = open(p, 'rb').read(); ids = list(struct.unpack(f'<{len(d)//4}i', d))
        print(f'== {p}: {len(ids)}\n{ids[:12]}\n{text(ids)[:600]!r}')
        continue
    seen = set()
    for l in open(p, errors='replace'):
        m = re.match(r'case (\w+): (\d+) tokens in, out: ([\d ]+)$', l.rstrip('\n'))
        if m and m[1] not in seen:
            seen.add(m[1]); ids = [int(x) for x in m[3].split()]
            print(f'== {p} {m[1]} ({len(ids)} tokens)\n{text(ids)[:420]!r}')
