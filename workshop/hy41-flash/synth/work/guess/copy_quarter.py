#!/usr/bin/env python3
"""Way B: prefix of the Engram table (all rows of layer 1) on the other drive. Same byte offsets as the source. Direct I/O, both sides hashed from the drives."""
import sys, os, json, mmap, hashlib, time, shutil, struct
sys.path[:0] = ['/srv/dev/projects/hy41-flash/ref/src/tools']
import hy41_engram as h
P = '/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-0000%d-of-00002.gguf'
SRC, DIR = P % 2, '/srv/ai/work/hy41-engram-half'
OUT = DIR + '/layer1-prefix.bin'
m = h.Meta(P % 1)
class t: pass
with open(SRC, 'rb') as f: head = f.read(1 << 20)
assert head[:4] == b'GGUF' and struct.unpack_from('<Q', head, 8)[0] == 1, 'expected one tensor'
name = b'per_layer_token_embd.weight'; at = head.index(struct.pack('<Q', len(name)) + name) + 8 + len(name)
nd, = struct.unpack_from('<I', head, at); ne = struct.unpack_from('<%dQ' % nd, head, at + 4); typ, off = struct.unpack_from('<IQ', head, at + 4 + 8 * nd)
end = at + 16 + 8 * nd
assert ne[0] == 96 and all(x == 1 for x in ne[2:]) and typ == 20 and b'general.alignment' not in head[:end], (ne, typ)
t.rows, t.start = ne[1], (end + 31) // 32 * 32 + off
assert t.start + t.rows * 54 <= os.stat(SRC).st_size < t.start + t.rows * 54 + 64, 'layout'
ends = [m.offs[c] + m.primes[c] for c in range(64)]
rows = max(ends[:16]); assert m.layers[0] == 1 and rows <= min(m.offs[16:]) and max(ends) <= t.rows
size = (t.start + rows * 54 + 4095) // 4096 * 4096
print('rows of layer 1:', rows, 'of', t.rows, 'bytes', size, flush=True)
if '--copy' not in sys.argv: sys.exit()
os.makedirs(DIR, exist_ok=True)
assert shutil.disk_usage(DIR).free - size >= 60 * 2**30, 'less than 60 GiB would remain'
assert os.stat(DIR).st_dev != os.stat(SRC).st_dev and not os.path.exists(OUT)
B = 8 << 20; buf = mmap.mmap(-1, B); st = os.stat(SRC)
def run(path, out=None):
    d, at = hashlib.sha256(), 0; f = os.open(path, os.O_RDONLY | os.O_DIRECT)
    while at < size:
        n = min(B, size - at); mv = memoryview(buf)[:n]
        assert os.preadv(f, [mv], at) == n
        d.update(mv)
        if out is not None: assert os.pwritev(out, [mv], at) == n
        at += n
    os.close(f); return d.hexdigest()
t0 = time.time(); part = OUT + '.part'
o = os.open(part, os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_DIRECT, 0o644)
a = run(SRC, o); os.fsync(o); os.close(o); b = run(part)
print('source', a, 'copy', b, 'seconds', round(time.time() - t0), flush=True)
s2 = os.stat(SRC); assert a == b and (st.st_size, st.st_mtime_ns) == (s2.st_size, s2.st_mtime_ns), 'NOT EQUAL'
json.dump({'what': 'First quarter of the Engram table of Hy4.1 Flash (all rows of layer 1), byte for byte the start of the source file. It lets the engine read these rows from two drives at once.',
  'delete': 'May be deleted at any time: the engine then uses the source alone.', 'source': SRC, 'source_bytes': st.st_size, 'source_mtime_ns': st.st_mtime_ns,
  'bytes': size, 'rows': rows, 'sha256': b, 'date': time.strftime('%Y-%m-%d %H:%M')}, open(DIR + '/README.json', 'w'), indent=1)
os.chmod(part, 0o444); os.rename(part, OUT); f = os.open(DIR, os.O_RDONLY); os.fsync(f)
print('PASS', shutil.disk_usage(DIR).free // 2**30, 'GiB free')
