#!/usr/bin/env python3
"""Extract small samples of real weights and hidden states into samples/<model_id>/ for `iron-rule sim`.

Reads are targeted byte ranges, budgeted and cached (a range is read from the model drive once). Paths below a
--guard prefix are read only while gpuq shows no job in a state other than "waiting": checked before every chunk.
Model-neutral part: PackSource, GgufSource and SafetensorsSource all answer tensor(name, first, rows, index).
A recipe decides which tensors, states and router rule a model contributes. Sealing is a separate, reviewed step:
tools/seal_samples.py.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import re
import struct
import subprocess
import sys
import time
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import registry, weight_sim as ws
import numpy as np

CHUNK = 16 << 20  # about 5 ms on the NVMe drive, far less than one gpuq query
MAX_READ, MAX_STORE = 200_000_000, 60_000_000
GUARDED = tuple(p for p in __import__('os').environ.get('VJ_GUARDED_DIRS', '').split(':') if p)


def cards_idle():
    """True only on positive proof that nobody holds a reservation."""
    try:
        r = subprocess.run(['/usr/local/bin/gpuq', 'status'], capture_output=True, timeout=10, check=True)
        return all(j['state'] == 'waiting' for j in json.loads(r.stdout)['jobs'])
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        return False


class Reader:
    def __init__(self, cache, guarded=GUARDED, idle=cards_idle, budget=MAX_READ, poll=0.2):
        self.cache, self.guarded, self.idle, self.budget, self.poll = Path(cache), guarded, idle, budget, poll
        self.cache.mkdir(parents=True, exist_ok=True)
        self.used, self.fresh, self.waited, self.seen = 0, 0, 0.0, set()

    def read(self, path, offset, size):
        path, key = str(path), hashlib.sha256(f'{path}:{offset}:{size}'.encode()).hexdigest()[:24]
        if key not in self.seen:  # a range comes from the drive once, later requests from the cache
            self.seen.add(key)
            self.used += size
        if self.used > self.budget:
            raise ValueError(f'read budget of {self.budget} bytes exceeded')
        hit = self.cache/key
        if hit.exists() and hit.stat().st_size == size:
            return hit.read_bytes()
        guard = os.path.realpath(path).startswith(self.guarded) or path.startswith(self.guarded)
        out = bytearray()
        fd = None
        try:
            while len(out) < size:
                while guard and not self.idle():
                    time.sleep(self.poll)
                    self.waited += self.poll
                if fd is None:
                    fd = os.open(path, os.O_RDONLY)
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)  # no readahead beyond the range
                b = os.pread(fd, min(CHUNK, size - len(out)), offset + len(out))
                if not b:
                    raise ValueError(f'{path}: short read')
                out += b
        finally:
            if fd is not None:
                os.close(fd)
        self.fresh += size
        tmp = hit.with_suffix('.tmp')
        tmp.write_bytes(out)
        tmp.rename(hit)
        return bytes(out)


# ------------------------------------------------------------------------------------------------ sources
class PackSource:
    """VegaJet pack (pack.idx + pack-0000.vjdata)."""

    def __init__(self, reader, root):
        self.data = Path(root)/'pack-0000.vjdata'
        idx = Path(root)/'pack.idx'
        b = reader.read(idx, 0, idx.stat().st_size)
        if b[:8] != b'VJIDX001':
            raise ValueError('not a VegaJet pack index')
        _, n, _ = struct.unpack_from('<IQQ', b, 8)
        at, self.t = 28, {}
        for _ in range(n):
            size, = struct.unpack_from('<I', b, at)
            name = b[at + 4:at + 4 + size].decode()
            self.t[name] = struct.unpack_from('<QQQQIIII', b, at + 4 + size)
            at += 52 + size

    def tensor(self, name, first=0, rows=None, index=None):
        off, size, R, C, group, fmt, disk, _ = self.t[name]
        rows = R - first if rows is None else min(rows, R - first)
        rng = lambda o, n: (str(self.data), off + o, n)
        if fmt == 0x4651000C:
            if first % 16 or rows % 16:
                raise ValueError('T3 rows come in tiles of 16')
            if abs(struct.unpack('<f', struct.pack('<I', disk))[0] - float(ws.FitqT3.unit)) > 0:
                raise ValueError(f'{name}: unexpected T3 unit')
            codec, parts = 'fitq_t3', dict(codes=rng(first*C*3//8, rows*C*3//8), s_row=rng(R*C*3//8 + 2*first, 2*rows))
        elif fmt == 1 and group == 32 and size == R*C//2 + R*C//16:
            codec, parts = 'vj_q4_dot8_g32', dict(codes=rng(first*C//2, rows*C//2),
                                                  scales=rng(R*C//2 + first*C//16, rows*C//16))
        elif fmt == 5 and group == 64 and size == R*C*7//16 + 16:
            codec, parts = 'vj_q3_dot8_g64', dict(codes=rng(first*C*3//8, rows*C*3//8),
                                                  meta=rng(R*C*3//8 + 16 + first*C//16, rows*C//16))
        elif fmt == 0xFFFFFFFF and disk == 43:
            s_off, s_size, sr, sc = self.t[name[:-6] + 'scale'][:4]
            if first % 32 or rows % 32 or (sr, sc) != (R//32, C//32):
                raise ValueError('FP8 rows come in blocks of 32')
            codec, parts = 'fp8_e4m3_b32', dict(codes=rng(first*C, rows*C),
                                                scale=(str(self.data), s_off + first//32*sc, rows//32*sc))
        elif fmt == 0xFFFFFFFF and disk in (0, 30):
            w = 4 if disk == 0 else 2
            codec, parts = ('f32' if disk == 0 else 'bf16'), dict(data=rng(first*C*w, rows*C*w))
        else:
            raise ValueError(f'{name}: format {fmt:#x}/{disk} not sampled')
        return dict(tensor=name, codec=codec, rows=rows, cols=C, first_row=first, parts=parts)


class GgufSource:
    """GGUF; `header` may be a local copy of the first bytes so that the big file is not touched for metadata."""
    TYPES = {0: ('f32', 1, 4), 1: ('f16', 1, 2), 30: ('bf16', 1, 2), 2: ('ggml_q4_0', 32, 18), 8: ('ggml_q8_0', 32, 34),
             39: ('ggml_mxfp4', 32, 17), 12: ('ggml_q4_k', 256, 144), 13: ('ggml_q5_k', 256, 176),
             14: ('ggml_q6_k', 256, 210), 20: ('ggml_iq4_nl', 32, 18)}
    SCALAR = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}

    def __init__(self, reader, path, header=None):
        self.path, self.meta, self.t = str(path), {}, {}
        src = header or path
        raw = reader.read(src, 0, min(os.path.getsize(src), 48 << 20))
        f = io.BytesIO(raw)
        u = lambda fmt: struct.unpack('<' + fmt, f.read(struct.calcsize(fmt)))[0]
        text = lambda: f.read(u('Q')).decode('utf-8', 'replace')

        def val(t):
            if t == 8:
                return text()
            if t == 9:
                et, n = u('I'), u('Q')
                if et in self.SCALAR:
                    fmt = f'<{n}{self.SCALAR[et]}'
                    return list(struct.unpack(fmt, f.read(struct.calcsize(fmt))))
                return [val(et) for _ in range(n)]
            return u(self.SCALAR[t])

        if f.read(4) != b'GGUF':
            raise ValueError('not a GGUF file')
        _, nt, nk = u('I'), u('Q'), u('Q')
        for _ in range(nk):
            key = text()
            self.meta[key] = val(u('I'))
        rows = []
        for _ in range(nt):
            name = text()
            rows.append((name, [u('Q') for _ in range(u('I'))], u('I'), u('Q')))
        align = self.meta.get('general.alignment', 32)
        base = (f.tell() + align - 1)//align*align
        for name, ne, t, off in rows:
            self.t[name] = (tuple(reversed(ne)), t, base + off)

    def tensor(self, name, first=0, rows=None, index=None):
        shape, t, off = self.t[name]
        if t not in self.TYPES:
            raise ValueError(f'{name}: ggml type {t} has no codec')
        codec, be, bb = self.TYPES[t]
        if len(shape) == 3:
            if index is None:
                raise ValueError(f'{name}: which expert?')
            off += index*shape[1]*shape[2]//be*bb
            shape = shape[1:]
        R, C = shape if len(shape) == 2 else (1, shape[0])
        rows = R - first if rows is None else min(rows, R - first)
        return dict(tensor=name if index is None else f'{name}[{index}]', codec=codec, rows=rows, cols=C, first_row=first,
                    parts=dict(data=(self.path, off + first*C//be*bb, rows*C//be*bb)))


class SafetensorsSource:
    """Hugging Face safetensors, plain or compressed-tensors pack-quantized int4 (weight_packed + weight_scale)."""

    def __init__(self, reader, root):
        self.t = {}
        for p in sorted(Path(root).glob('*.safetensors')):
            n, = struct.unpack('<Q', reader.read(p, 0, 8))
            for name, e in json.loads(reader.read(p, 8, n)).items():
                if name != '__metadata__':
                    a, b = e['data_offsets']
                    self.t[name] = (str(p), 8 + n + a, b - a, e['dtype'], e['shape'])

    def tensor(self, name, first=0, rows=None, index=None):
        """`name` ends in .weight; a packed tensor is found through its weight_packed sibling."""
        if name in self.t:
            path, off, size, dt, shape = self.t[name]
            R, C = shape if len(shape) == 2 else (1, shape[0])
            rows = R - first if rows is None else min(rows, R - first)
            codec = {'F32': 'f32', 'F16': 'f16', 'BF16': 'bf16'}.get(dt)
            if codec is None:
                raise ValueError(f'{name}: dtype {dt} has no codec')
            w = size//(R*C)
            return dict(tensor=name, codec=codec, rows=rows, cols=C, first_row=first,
                        parts=dict(data=(path, off + first*C*w, rows*C*w)))
        path, off, size, dt, (R, words) = self.t[name + '_packed']
        spath, soff, ssize, sdt, (sr, groups) = self.t[name + '_scale']
        C, sb = words*8, ssize//(sr*groups)
        if dt != 'I32' or sr != R or name + '_zero_point' in self.t:
            raise ValueError(f'{name}: only symmetric pack-quantized int4 is supported')
        codec = f"ct_int4_g{C//groups}_{sdt.lower()}"
        if codec not in ws.CODECS:
            raise ValueError(f'{name}: no codec {codec}')
        rows = R - first if rows is None else min(rows, R - first)
        return dict(tensor=name, codec=codec, rows=rows, cols=C, first_row=first,
                    parts=dict(codes=(path, off + first*words*4, rows*words*4),
                               scales=(spath, soff + first*groups*sb, rows*groups*sb)))


# ------------------------------------------------------------------------------------------------ output
class Bundle:
    def __init__(self, reader, model_id, spec_id, specs_dir=None, others=()):
        self.r, self.files, self.tensors = reader, {}, []
        self.head = dict(schema_version=1, model_id=model_id, spec_id=spec_id)
        self.spec, self.head['spec_sha256'] = _spec(spec_id, specs_dir)
        if others:  # the same weights in another placement; sim reports its bytes as well
            self.head['other_specs'] = {o: _spec(o, specs_dir)[1] for o in others}

    def _put(self, file, raw):
        buf = self.files.setdefault(file, bytearray())
        buf += bytes(-len(buf) % 64)
        at = len(buf)
        buf += raw
        return dict(file=file, offset=at, bytes=len(raw))

    def weight(self, tid, desc, role, file='weights.bin', **extra):
        parts = {}
        for name, (path, off, n) in desc['parts'].items():
            raw = self.r.read(path, off, n)
            parts[name] = dict(self._put(file, raw), sha256=hashlib.sha256(raw).hexdigest(),
                               source=dict(path=path, offset=off, bytes=n))
        t = dict(id=tid, role=role, **{k: v for k, v in desc.items() if k != 'parts'}, parts=parts,
                 shape=[desc['rows'], desc['cols']] if desc['rows'] > 1 else [desc['cols']], **extra)
        self.tensors.append(t)
        return tid

    def array(self, tid, a, source, role='state'):
        a = np.ascontiguousarray(a, np.int32 if role == 'ids' else np.float32)
        raw = a.tobytes()
        self.tensors.append(dict(id=tid, tensor=tid, role=role, codec='i32' if role == 'ids' else 'f32', shape=list(a.shape),
                                 parts=dict(data=dict(self._put('states.bin', raw), sha256=hashlib.sha256(raw).hexdigest(),
                                                      source=dict(derived=source)))))
        return tid

    def derived(self, tid, desc, a, codec, role, file):
        """A lossless re-encoding of one whole real tensor; the hash of the original bytes is kept."""
        path, off, n = desc['parts']['data']
        raw = a.tobytes()
        self.tensors.append(dict(id=tid, tensor=desc['tensor'], role=role, codec=codec, shape=[desc['rows'], desc['cols']], parts=dict(
            data=dict(self._put(file, raw), sha256=hashlib.sha256(raw).hexdigest(),
                      source=dict(path=path, offset=off, bytes=n, sha256=hashlib.sha256(self.r.read(path, off, n)).hexdigest(),
                                  derived=f'{desc["codec"]} -> {codec}, lossless')))))
        return tid

    def full(self, desc):
        """Decode a whole tensor for deriving an activation; nothing of it is stored."""
        t = dict(desc, parts=None)
        raw = {n: np.frombuffer(self.r.read(*p), np.uint8) for n, p in desc['parts'].items()}
        c = ws.CODECS[t['codec']]
        return c.values(c.kernel(raw.__getitem__, desc['rows'], desc['cols']))

    def write(self, out, router, not_covered):
        size = sum(map(len, self.files.values()))
        if size > MAX_STORE:
            raise ValueError(f'{size} sample bytes exceed {MAX_STORE}')
        out = Path(out)/self.head['model_id']
        out.mkdir(parents=True, exist_ok=True)
        for name, raw in self.files.items():
            (out/name).write_bytes(raw)
        m = dict(self.head, files={n: dict(bytes=len(b), sha256=hashlib.sha256(b).hexdigest()) for n, b in self.files.items()},
                 tensors=self.tensors, router=router, not_covered=not_covered, weight_bytes_read=self.r.used)
        (out/'MANIFEST.json').write_text(json.dumps(m, indent=1, sort_keys=True) + '\n')
        return dict(model_id=self.head['model_id'], stored_bytes=size, bytes_requested=self.r.used,
                    bytes_read_now=self.r.fresh, seconds_waiting_for_gpuq=self.r.waited)


def _spec(spec_id, specs_dir):
    docs, entries = registry.snapshot(specs_dir)
    rel = f'models/{spec_id}.json'
    if rel not in docs:
        raise registry.SpecNotFoundError(f'{spec_id}: seal the model spec first')
    return docs[rel], entries[rel]['sha256_raw']


def read_pt(path):
    """A torch.save zip of nested lists/dicts of contiguous tensors, without torch (restricted unpickler)."""
    z = zipfile.ZipFile(path)
    root = z.namelist()[0].split('/')[0]
    dt = {'FloatStorage': '<f4', 'LongStorage': '<i8'}

    def rebuild(st, off, size, stride, *_):
        want, n = [], 1
        for s in reversed(size):
            want.insert(0, n)
            n *= s
        if tuple(stride) != tuple(want):
            raise ValueError('non-contiguous tensor')
        d = np.dtype(dt[st[1]])
        return np.frombuffer(z.read(f'{root}/data/{st[2]}'), d, n, off*d.itemsize).reshape(size)

    class U(pickle.Unpickler):
        def find_class(self, module, name):
            if name == '_rebuild_tensor_v2':
                return rebuild
            if (module, name) == ('collections', 'OrderedDict'):
                return dict
            if module == 'torch' and name in dt:
                return name
            raise ValueError(f'refused pickle global {module}.{name}')

        def persistent_load(self, pid):
            return pid
    return U(io.BytesIO(z.read(f'{root}/data.pkl'))).load()


# ------------------------------------------------------------------------------------------------ recipes
def ds41(b, a):
    src = PackSource(b.r, a.source)
    states = read_pt(a.states)
    note = 'CPU FP8 reference forward of one prose text, positions 70..81'
    ids = {str(l): b.array(f'ids.{l}', states[l]['ids'][:, :6], note, 'ids') for l in range(40)}
    layers = []
    for l in range(0, 40, 2):
        layers.append(dict(layer=l, weight=b.weight(f'gate.{l}', src.tensor(f'layers.{l}.ffn.gate.weight'), 'router', 'router.bin'),
                           bias=b.weight(f'gate_bias.{l}', _vector(src.tensor(f'layers.{l}.ffn.gate.bias')), 'router', 'router.bin'),
                           norm=b.weight(f'norm.{l}', _vector(src.tensor(f'layers.{l}.ffn_norm.weight')), 'norm', 'router.bin'),
                           states=b.array(f'ffn_in.{l}', states[l]['ffn_in'], note)))
    for l in (0, 20, 38):
        e = int(states[l]['ids'][-1, 0])
        act = dict(states=f'ffn_in.{l}', note='real ffn input; expert chosen by the last row')
        for w in ('w1', 'w3'):
            b.weight(f'expert.{l}.{w}', src.tensor(f'layers.{l}.ffn.experts.{e}.{w}.weight', 0, 64), 'routed-expert',
                     activation=act, formats=True)
        extra = {}
        if l == 20:
            x = states[l]['ffn_in'][-8:].astype(np.float64)
            y = [(ws.h128(ws.h128(x*ws.signs(1214, 5120)) @ b.full(src.tensor(f'layers.{l}.ffn.experts.{e}.{w}.weight')).T)
                  * ws.signs(1215, 2304)) for w in ('w1', 'w3')]
            g, u = np.minimum(y[0], 10), np.clip(y[1], -10, 10)  # config.json swiglu_limit
            b.array('mid.20', g/(1 + np.exp(-g))*u, note + '; clamped silu(w1 x)*(w3 x) through the real expert weights')
            extra = dict(activation=dict(states='mid.20', note='derived: SwiGLU of the real w1/w3 on real states'))
        b.weight(f'expert.{l}.w2', src.tensor(f'layers.{l}.ffn.experts.{e}.w2.weight', 0, 64), 'routed-expert', formats=True, **extra)
    for w in ('w1', 'w3'):
        b.weight(f'shared.20.{w}', src.tensor(f'layers.20.ffn.shared_experts.{w}.weight', 0, 64), 'shared-expert',
                 activation=dict(states='ffn_in.20', note='real ffn input'), formats=w == 'w1')
    for l in (0, 20):
        b.array(f'attn_in.{l}', states[l]['attn_in'], note)
        b.weight(f'wq_a.{l}', src.tensor(f'layers.{l}.attn.wq_a.weight', 0, 64), 'attention',
                 activation=dict(states=f'attn_in.{l}', note='real attention input'), formats=l == 20)
    b.weight('wq_b.20', src.tensor('layers.20.attn.wq_b.weight', 0, 64), 'attention', activation={})
    b.weight('head', src.tensor('head.weight', 0, 64), 'head', activation={})
    b.weight('mtp.w1', src.tensor('mtp.0.ffn.experts.104.w1.weight', 0, 64), 'drafter-expert', activation={})
    router = dict(score='sqrtsoftplus', top_k=6, layers=layers, recorded_ids=ids,
                  experts_per_layer={str(l): n for l, n in enumerate(b.spec['prune_summary']['kept_experts_per_layer'])},
                  texts=[dict(name='prose_bench_raw', first=0, rows=12, skip=0)],
                  states_note=note + '. The states come from the FP8 checkpoint, not from the T3 pack. Only one text exists, so '
                                     'independent streams rest on synthetic states.')
    return router, ['independent streams on real states (one recorded text)', 'one-text windows above 12 rows',
                    '20 of 40 routers (even layers); recorded ids cover all 40', 'nucleus top-p routing (off by default)']


def _vector(d):
    return dict(d, rows=1, cols=d['rows']*d['cols']) if d['cols'] == 1 else d


def nano(b, a):
    src = GgufSource(b.r, a.source, a.header)
    runs = [Path(p) for p in a.states.split(',')]
    names = [p.name if p.name != 'ref' else p.parent.name for p in runs]
    load = lambda n: np.concatenate([np.load(p/f'{n}.npy') for p in runs])
    lens = [len(np.load(p/'final.npy', mmap_mode='r')) for p in runs]
    note = 'recorded taps of the real GGUF: ' + ', '.join(names)
    blocks = sorted(int(m.group(1)) for n in src.t if (m := re.fullmatch(r'blk\.(\d+)\.ffn_gate_inp\.weight', n)) and int(m.group(1)) < 40)
    ids = {str(l): b.array(f'ids.{l}', load(f'b{l:02d}.router_ids'), note, 'ids') for l in blocks}
    layers = []
    for l in (4, 10, 17, 24, 30, 37):
        p = f'blk.{l}.'
        w = lambda n: np.frombuffer(b.r.read(*src.tensor(p + n)['parts']['data']), '<f4')
        read, norm = w('hc_moe_read.weight'), w('ffn_pre_exp_norm.weight')
        S = load(f'b{l - 1:02d}.streams')
        x = (S.reshape(len(S), 3, 3072)*read[None, :, None]).sum(1, dtype=np.float32)
        x = x/np.sqrt((x*x).mean(1, keepdims=True) + np.float32(1e-5))*norm
        layers.append(dict(layer=l, weight=b.weight(f'gate.{l}', src.tensor(p + 'ffn_gate_inp.weight'), 'router', 'router.bin'),
                           bias=b.weight(f'gate_bias.{l}', src.tensor(p + 'exp_probs_b.bias'), 'router', 'router.bin'),
                           norm=b.weight(f'norm.{l}', src.tensor(p + 'ffn_pre_exp_norm.weight'), 'norm', 'router.bin'),
                           states=b.array(f'short.{l}', x, note + '; shortcut read of the previous block, RMS-normed')))
    for l in (4, 24, 37):
        p, z = f'blk.{l}.', load(f'b{l:02d}.moe_latent_in')[-8:]
        e = int(load(f'b{l:02d}.router_ids')[-1, 0])
        b.array(f'latent.{l}', z, note)
        up = b.full(src.tensor(p + 'ffn_up_exps.weight', index=e))
        h = np.maximum(16*np.tanh(z.astype(np.float64) @ up.T/16), 0)**2
        b.array(f'mid.{l}', h, note + '; clamped squared ReLU of the real up projection')
        b.weight(f'expert.{l}.up', src.tensor(p + 'ffn_up_exps.weight', 0, 64, e), 'routed-expert', formats=True,
                 activation=dict(states=f'latent.{l}', note='real expert input; expert chosen by the last row'))
        b.weight(f'expert.{l}.down', src.tensor(p + 'ffn_down_exps.weight', 0, 64, e), 'routed-expert', formats=True,
                 activation=dict(states=f'mid.{l}', note='derived: activation of the real up projection on real states'))
        b.array(f'ffn_in.{l}', load(f'b{l:02d}.ffn_in')[-8:], note)
        b.weight(f'shexp.{l}.up', src.tensor(p + 'ffn_up_shexp.weight', 0, 64), 'shared-expert', formats=l == 24,
                 activation=dict(states=f'ffn_in.{l}', note='real ffn input'))
        b.weight(f'latent_down.{l}', src.tensor(p + 'ffn_latent_down.weight', 0, 64), 'latent',
                 activation=dict(states=f'short.{l}', note='real shortcut state'))
    b.array('mixer_in.24', load('b24.mixer_in')[-8:], note)
    b.weight('attn_q.24', src.tensor('blk.24.attn_q.weight', 0, 64), 'attention', formats=True,
             activation=dict(states='mixer_in.24', note='real mixer input'))
    b.array('final', load('final')[-8:], note)
    b.weight('head', src.tensor('output.weight' if 'output.weight' in src.t else 'token_embd.weight', 1000, 64), 'head',
             activation=dict(states='final', note='real final hidden state'))
    texts, at = [], 0
    for n, size in zip(names, lens):
        texts.append(dict(name=n, first=at, rows=size, skip=14))
        at += size
    router = dict(score='sigmoid', top_k=10, layers=layers, recorded_ids=ids, experts_per_layer={str(l): 512 for l in blocks},
                  texts=texts, states_note=note + '. All three share the 14-token chat prefix, skipped for independent streams.')
    return router, ['independent real streams above 3 distinct texts are drawn from random positions of the same 3 texts',
                    'one-text windows above 98 rows', '6 of 28 routers; recorded ids cover all 28', 'the MTP block (blk.40)']


def moe(b, a):
    """Generic softmax-router MoE (Qwen4): GGUF or safetensors, FFN gate/up/down experts, optional recorded states.

    --states DIR holds texts.json [{name, first, rows, skip}] and per layer L00.ffn_in.npy [T, d] (the router input,
    after the norm) and L00.ids.npy [T, k]."""
    gguf = str(a.source).endswith('.g' 'guf')
    src = GgufSource(b.r, a.source, a.header) if gguf else SafetensorsSource(b.r, a.source)
    arch = b.spec['architecture']
    n, k, experts = arch['n_layer'], arch['n_expert_used'], arch['n_expert_src']
    if gguf:
        gate, bias, norm = 'blk.{}.ffn_gate_inp.weight', None, 'blk.{}.ffn_norm.weight'
        expert = lambda l, e, w, r: src.tensor(f'blk.{l}.ffn_{w}_exps.weight', 0, r, e)
    else:
        pre = a.prefix + 'layers.{}.'
        gate, bias, norm = pre + 'mlp.gate.weight', None, pre + 'post_attention_layernorm.weight'
        expert = lambda l, e, w, r: src.tensor(pre.format(l) + f'mlp.experts.{e}.{w}_proj.weight', 0, r)
    moe_layers = [l for l in range(n) if gate.format(l) in src.t]
    st = Path(a.states) if a.states else None
    texts = json.loads((st/'texts.json').read_text()) if st else []
    ids, layers = {}, []
    if st:
        ids = {str(l): b.array(f'ids.{l}', np.load(st/f'L{l:02d}.ids.npy')[:, :k], str(st), 'ids') for l in moe_layers}
    for l in moe_layers[::a.stride]:
        lay = dict(layer=l, weight=b.weight(f'gate.{l}', src.tensor(gate.format(l)), 'router', 'router.bin'))
        if norm.format(l) in src.t:
            lay['norm'] = b.weight(f'norm.{l}', src.tensor(norm.format(l)), 'norm', 'router.bin')
        if st:
            lay['states'] = b.array(f'ffn_in.{l}', np.load(st/f'L{l:02d}.ffn_in.npy'), str(st))
        layers.append(lay)
    have = {lay['layer'] for lay in layers}
    for l in sorted({moe_layers[0], moe_layers[::a.stride][len(layers)//2], moe_layers[::a.stride][-1]} & have):
        e = int(np.load(st/f'L{l:02d}.ids.npy')[-1, 0]) if st else 0
        for w in ('gate', 'up', 'down'):
            act = dict(states=f'ffn_in.{l}', note='real ffn input') if st and w != 'down' else {'note': 'standard normal'}
            b.weight(f'expert.{l}.{w}', expert(l, e, w, 64), 'routed-expert', formats=True, activation=act)
    for name in filter(None, (a.extra or '').split(',')):  # trunk tensors, synthetic activations
        b.weight(name, src.tensor(name, 0, 64), 'trunk', activation={'note': 'standard normal'})
    router = dict(score='softmax', top_k=k, layers=layers, recorded_ids=ids, experts_per_layer={str(l): experts for l in moe_layers},
                  texts=texts, states_note=f'recorded states: {st}' if st else 'no recorded states: every union is synthetic')
    return router, ([] if st else ['real hidden states']) + [f'{len(layers)} of {len(moe_layers)} routers', 'the MTP block']


def qwen4(b, a):
    """Qwen4-35B-A3B GGUF in the layouts of the Qwen4 lane. --states DIR as for the moe recipe, Lxx.ffn_in = router input."""
    src = GgufSource(b.r, a.source, a.header)
    n, k, experts = 40, 8, 256
    st = Path(a.states) if a.states else None
    texts = json.loads((st/'texts.json').read_text()) if st else []
    read = lambda l, what: np.load(st/f'L{l:02d}.{what}.npy')
    ids = {str(l): b.array(f'ids.{l}', read(l, 'ids')[:, :k], str(st), 'ids') for l in range(n)} if st else {}
    keep = set()
    if st:  # all layers' ids, but the input rows of only as many layers as 12 MB hold
        size = read(0, 'ffn_in').astype(np.float32).nbytes
        keep = set(np.linspace(0, n - 1, max(3, min(n, 12_000_000//size))).round().astype(int).tolist())
    layers = []
    for l in range(n):
        d = src.tensor(f'blk.{l}.ffn_gate_inp.weight')
        w = np.frombuffer(b.r.read(*d['parts']['data']), '<u4').reshape(experts, -1)
        if (w & 0xFFFF).any():
            raise ValueError(f'router {l} is not exactly bf16')
        g = np.frombuffer(b.r.read(*src.tensor(f'blk.{l}.hc_ffn_norm.weight')['parts']['data']), '<f4').reshape(4, -1)
        lay = dict(layer=l, weight=b.derived(f'gate.{l}', d, (w >> 16).astype('<u2'), 'bf16', 'router', 'router.bin'),
                   norm=b.array(f'norm.{l}', np.sqrt((g*g).mean(0)), 'RMS of the four real stream gammas (hc_ffn_norm)', 'norm'))
        if l in keep:
            lay['states'] = b.array(f'ffn_in.{l}', read(l, 'ffn_in'), str(st))
        layers.append(lay)
    kind = lambda l: tuple(src.t[f'blk.{l}.ffn_{w}_exps.weight'][1] for w in ('gate', 'down'))
    pick = {}
    for l in (*sorted(keep), *range(n)):
        pick.setdefault(kind(l), l)
    rng = np.random.default_rng(35)
    for l in sorted({*pick.values(), n}):  # every combination of expert formats, and the MTP layer
        real = l in keep
        e = int(read(l, 'ids')[-1, 0]) if real else 0
        x = read(l, 'ffn_in')[-8:] if real else rng.standard_normal((8, 2048)).astype(np.float32)
        lab = dict(provenance=ws.REAL if real else ws.SYNTH)
        note = 'real router/expert input' if real else 'standard normal input'
        b.array(f'x.{l}', x, note)
        y = [x.astype(np.float64) @ b.full(src.tensor(f'blk.{l}.ffn_{w}_exps.weight', index=e)).T for w in ('gate', 'up')]
        b.array(f'mid.{l}', y[0]/(1 + np.exp(-y[0]))*y[1], note + '; SwiGLU through the real gate and up matrices')
        for w in ('gate', 'up', 'down'):
            b.weight(f'expert.{l}.{w}', src.tensor(f'blk.{l}.ffn_{w}_exps.weight', 0, 64, e),
                     'routed-expert' if l < n else 'drafter-expert', formats=l < n,
                     activation=dict(lab, states=f'mid.{l}' if w == 'down' else f'x.{l}', note=note + (', SwiGLU' if w == 'down' else '')))
    q8 = lambda name, first=0: dict(src.tensor(name, first, 64), codec='ggml_q8_0_q4')
    for name, role, fmt in (('blk.0.attn_qkv_gate.weight', 'attention', True), ('blk.0.ssm_out.weight', 'attention', False),
                            ('blk.0.ssm_beta_alpha.weight', 'attention', False), ('blk.3.attn_q.weight', 'attention', False),
                            ('blk.3.attn_output.weight', 'attention', False), ('blk.0.ffn_gate_shexp.weight', 'shared-expert', True),
                            ('blk.0.ffn_down_shexp.weight', 'shared-expert', False),
                            ('blk.0.hc_ffn_down_inject.weight', 'hyper-connection', False),
                            ('blk.0.hc_ffn_up.weight', 'hyper-connection', False)):
        b.weight(name, q8(name), role, formats=fmt, activation={})
    b.weight('head', dict(src.tensor('output.weight', 1000, 64), codec='ggml_q6_k_head'), 'head', formats=True, activation={})
    b.weight('embed', src.tensor('token_embd.weight', 1000, 64), 'embedding')
    b.weight('mtp.attn_q', src.tensor('blk.40.attn_q.weight', 0, 64), 'drafter', deployed='q8', activation={})
    router = dict(score='softmax', top_k=k, layers=layers, recorded_ids=ids, experts_per_layer={str(l): experts for l in range(n)},
                  texts=texts, states_note=f'recorded states: {st}' if st else 'NO recorded states: every union number is SYNTHETIC')
    return router, ([] if st else ['real hidden states: every union number is synthetic']) + [
        'the routers of the MTP layer', 'BF16 trunk matrices the loader rounds to Q8 (PLE, index projections)', 'the n-gram table']


RECIPES = {'ds41': ds41, 'nano': nano, 'moe': moe, 'qwen4': qwen4}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('recipe', choices=RECIPES)
    p.add_argument('--model', required=True)
    p.add_argument('--spec', help='sealed model spec ID (default: --model)')
    p.add_argument('--other-specs', help='comma-separated sealed specs of the same weights in another placement')
    p.add_argument('--source', required=True, help='pack folder, GGUF file or safetensors folder')
    p.add_argument('--header', help='local copy of the GGUF header')
    p.add_argument('--states', help='recorded hidden states (recipe specific)')
    p.add_argument('--prefix', default='model.language_model.', help='safetensors name prefix')
    p.add_argument('--stride', type=int, default=2, help='moe: sample every n-th router')
    p.add_argument('--extra', help='moe: comma-separated trunk tensors to sample as well')
    p.add_argument('--out', type=Path, default=ws.SAMPLES)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--specs-dir', type=Path)
    a = p.parse_args()
    b = Bundle(Reader(a.cache), a.model, a.spec or a.model, a.specs_dir,
               [o for o in (a.other_specs or '').split(',') if o])
    print(json.dumps(b.write(a.out, *RECIPES[a.recipe](b, a))))


if __name__ == '__main__':
    main()
