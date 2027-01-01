"""Header of a GGUF or safetensors model: [(name, shape, format, bytes)], metadata. Reads only headers, never weights."""
import json
import struct
from pathlib import Path

# ggml type number -> name, weights per block, bytes per block
TYPES = {0: ('F32', 1, 4), 1: ('F16', 1, 2), 2: ('Q4_0', 32, 18), 3: ('Q4_1', 32, 20), 6: ('Q5_0', 32, 22), 7: ('Q5_1', 32, 24), 8: ('Q8_0', 32, 34), 9: ('Q8_1', 32, 40),
         10: ('Q2_K', 256, 84), 11: ('Q3_K', 256, 110), 12: ('Q4_K', 256, 144), 13: ('Q5_K', 256, 176), 14: ('Q6_K', 256, 210), 15: ('Q8_K', 256, 292),
         16: ('IQ2_XXS', 256, 66), 17: ('IQ2_XS', 256, 74), 18: ('IQ3_XXS', 256, 98), 19: ('IQ1_S', 256, 50), 20: ('IQ4_NL', 32, 18), 21: ('IQ3_S', 256, 110),
         22: ('IQ2_S', 256, 82), 23: ('IQ4_XS', 256, 136), 24: ('I8', 1, 1), 25: ('I16', 1, 2), 26: ('I32', 1, 4), 27: ('I64', 1, 8), 28: ('F64', 1, 8),
         29: ('IQ1_M', 256, 56), 30: ('BF16', 1, 2), 34: ('TQ1_0', 256, 54), 35: ('TQ2_0', 256, 66), 39: ('MXFP4', 32, 17)}
SCALAR = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
SAFE = {'F32': 4, 'F16': 2, 'BF16': 2, 'F8_E4M3': 1, 'F8_E5M2': 1, 'I8': 1, 'U8': 1, 'I64': 8, 'I32': 4, 'I16': 2, 'BOOL': 1, 'U16': 2, 'U32': 4, 'U64': 8, 'F64': 8}


def read_gguf(path):
    f = open(path, 'rb')

    def r(c):
        return struct.unpack('<'+c, f.read(struct.calcsize('<'+c)))[0]

    def text():
        return f.read(r('Q')).decode('utf8', 'replace')

    def value(t):
        if t == 8:
            return text()
        if t == 9:
            e, n = r('I'), r('Q')
            if e in SCALAR:
                raw = f.read(struct.calcsize('<'+SCALAR[e])*n)
                return list(struct.unpack(f'<{n}{SCALAR[e]}', raw)) if n < 5000 else None
            for _ in range(n):
                value(e)
            return None
        return r(SCALAR[t])
    if f.read(4) != b'GGUF':
        raise ValueError(f'{path}: no GGUF file')
    if r('I') < 2:
        raise ValueError(f'{path}: GGUF version 1 is not supported')
    n, k = r('Q'), r('Q')
    meta = {}
    for _ in range(k):
        name = text()
        meta[name] = value(r('I'))
    out = []
    for _ in range(n):
        name = text()
        shape = [r('Q') for _ in range(r('I'))]
        out.append((name, shape, r('I'), r('Q')))
    # own formats of our packs have no table entry: their size is the distance to the next tensor (up to one alignment too large)
    align = meta.get('general.alignment', 32)
    end = Path(path).stat().st_size-(f.tell()+align-1)//align*align
    order = sorted(o for *_, o in out)
    following = dict(zip(order, order[1:]+[end]))
    done = []
    for name, shape, t, o in out:
        fmt, per, size = TYPES.get(t, (f'TYPE{t}', 0, 0))
        w = 1
        for d in shape:
            w *= d
        done.append((name, shape, fmt, w//per*size if per else following[o]-o))
    return done, meta


def read_safetensors(path):
    f = open(path, 'rb')
    head = json.loads(f.read(struct.unpack('<Q', f.read(8))[0]))
    return [(k, v['shape'][::-1], v['dtype'], v['data_offsets'][1]-v['data_offsets'][0]) for k, v in head.items() if k != '__metadata__']


def read(path):
    p = Path(path)
    files = sorted(p.glob('*.gguf')) if p.is_dir() else [p]
    files = [f for f in files if not f.name.startswith(('mmproj', 'imatrix'))]
    if files and files[0].suffix == '.gguf':
        tensors, meta = [], {}
        for f in files:
            t, m = read_gguf(f)
            tensors += t
            meta = {**m, **meta}
        return tensors, meta
    files = sorted(p.glob('*.safetensors')) if p.is_dir() else [p]
    if not files:
        raise ValueError(f'{path}: no .gguf and no .safetensors file')
    meta = json.loads((p/'config.json').read_text()) if p.is_dir() and (p/'config.json').is_file() else {}
    return [t for f in files for t in read_safetensors(f)], meta
