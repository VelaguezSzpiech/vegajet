"""Real-weight simulation: sealed samples of the deployed weights replayed through the kernels' integer arithmetic.

The Iron Rule's other commands reason about byte counts. This module decodes real weight blocks the way the gfx906
kernels do, runs real rows against activations, counts distinct experts with the real router, and measures the error
of a re-encoding. It never opens a model folder or a GPU: its only input is samples/<model_id>/, checked by hash.

Model-neutral: a sample manifest names tensors (codec, shape, role), a router rule and hidden states. A new model needs
an extraction adapter (tools/sample_weights.py) and, only if its weight format is new, one entry in CODECS.
Limits are fixed here, before any result, and are never read from a manifest.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import stat

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '4')
import numpy as np

from . import registry
from .schema import strict_loads

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT/'samples'
# Reviewed trust anchor of samples/LOCK.json (tools/seal_samples.py prints it), separate from registry.LOCK_SHA256.
SAMPLES_LOCK_SHA256 = '27e2cb1569cf87ab1b92978930763edef69be4f1fed3a8efe57853532870e8a6'

INT32_MAX = 2**31 - 1
F32_EXACT_INT = 2**24
FP16_MAX = 65504.0
FP16_MIN_NORMAL = 2.0**-14
ARITH_LIMIT = 1e-6    # |kernel - float64| / sum|w_i x_i|, same quantised activations: fp32 rounding only
COS_LIMIT = 0.998     # kernel vs float64 with unquantised activations; the engine's own parity gate (parity_real.sh)
ROUTER_LIMIT = 0.99   # recomputed top-k must reproduce this share of the recorded router ids
UNION_M = (1, 2, 3, 4, 8, 16, 32)
CHECKS = ('codec', 'gemv', 'union', 'formats')
REAL, SYNTH = 'real_weights+real_states', 'real_weights+synthetic_states'
F32 = np.float32


# ------------------------------------------------------------------------------------------------ sealed samples
class Samples:
    """One model's verified snapshot. Bytes are hashed and parsed from the same read."""

    def __init__(self, manifest, files):
        self.m, self.files, self.others = manifest, files, {}

    def part(self, tensor, name):
        p = tensor['parts'][name]
        raw = self.files[p['file']]
        end = p['offset'] + p['bytes']
        if p['offset'] < 0 or end > len(raw):
            raise registry.TamperedSpecError(f"{tensor['id']}/{name}: part outside its file")
        return np.frombuffer(raw, np.uint8, p['bytes'], p['offset'])

    def tensors(self, **want):
        return [t for t in self.m['tensors'] if all(t.get(k) == v for k, v in want.items())]

    def one(self, tid):
        hit = [t for t in self.m['tensors'] if t['id'] == tid]
        if len(hit) != 1:
            raise ValueError(f'sample tensor {tid!r} not found')
        return hit[0]

    def dense(self, tid):
        """An unquantised tensor (router weights, norms, states, ids) as a numpy array."""
        t = self.one(tid)
        raw, shape = self.part(t, 'data'), tuple(t['shape'])
        if t['codec'] == 'bf16':
            return (raw.view('<u2').astype(np.uint32) << 16).view(F32).reshape(shape)
        return raw.view({'f32': '<f4', 'f16': '<f2', 'i32': '<i4'}[t['codec']]).reshape(shape)


def _read(directory, name):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, 'rb') as f:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise registry.TamperedSpecError(f'not a regular file: {name}')
        return f.read()


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def list_samples(root=None, anchor=None):
    """Sealed model ids -> manifest sha256. The lock itself is pinned by SAMPLES_LOCK_SHA256."""
    root = Path(root or SAMPLES)
    anchor = SAMPLES_LOCK_SHA256 if anchor is None else anchor
    try:
        raw = (root/'LOCK.json').read_bytes()
        lock = strict_loads(raw)
        if _sha(raw) != anchor:
            raise registry.TamperedSpecError('unreviewed samples/LOCK.json digest')
        if set(lock) != {'schema_version', 'models'} or lock['schema_version'] != 1:
            raise registry.TamperedSpecError('invalid samples lock')
        if {p.name for p in root.iterdir()} != {'LOCK.json', *lock['models']}:
            raise registry.TamperedSpecError('missing or unsealed entry in samples/')
        return dict(lock['models'])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise registry.TamperedSpecError(f'invalid samples lock: {exc}') from exc


def load(model_id, root=None, anchor=None, specs_dir=None):
    if not isinstance(model_id, str) or not registry.SAFE_ID.fullmatch(model_id):
        raise registry.TamperedSpecError(f'unsafe model ID: {model_id!r}')
    root = Path(root or SAMPLES)
    models = list_samples(root, anchor)
    if model_id not in models:
        raise registry.SpecNotFoundError(f'no sealed weight samples for {model_id}; have {sorted(models)}')
    try:
        fd = os.open(root/model_id, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
        try:
            raw = _read(fd, 'MANIFEST.json')
            if _sha(raw) != models[model_id]:
                raise registry.TamperedSpecError(f'{model_id}/MANIFEST.json: SHA-256 mismatch')
            m = strict_loads(raw)
            if m['schema_version'] != 1 or m['model_id'] != model_id:
                raise registry.TamperedSpecError('wrong sample manifest identity')
            if set(os.listdir(fd)) != {'MANIFEST.json', *m['files']}:
                raise registry.TamperedSpecError(f'{model_id}: missing or unsealed sample file')
            files = {}
            for name, entry in m['files'].items():
                data = _read(fd, name)
                if len(data) != entry['bytes'] or _sha(data) != entry['sha256']:
                    raise registry.TamperedSpecError(f'{model_id}/{name}: size/SHA-256 mismatch')
                files[name] = data
        finally:
            os.close(fd)
        docs, entries = registry.snapshot(specs_dir)
        rel = f"models/{m['spec_id']}.json"
        if rel not in docs:
            raise registry.SpecNotFoundError(f"{m['spec_id']}: seal the model spec before its weight samples")
        if m['spec_sha256'] != entries[rel]['sha256_raw']:
            raise registry.TamperedSpecError('samples were taken for another version of the model spec')
        for other, sha in m.get('other_specs', {}).items():
            if entries.get(f'models/{other}.json', {}).get('sha256_raw') != sha:
                raise registry.TamperedSpecError(f'samples were taken for another version of {other}')
        sm = Samples(m, files)
        sm.others = {o: docs[f'models/{o}.json'] for o in m.get('other_specs', {})}
        return sm, docs[rel]
    except registry.SpecNotFoundError:
        raise
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise registry.TamperedSpecError(f'invalid weight samples: {exc}') from exc


# ------------------------------------------------------------------------------------------------ activations
def act32_rne(x):
    """vj_ds41_rms_quant / m5n quant_store64: per 32, fp32 scale amax/127, nearest-even, clip."""
    v = np.asarray(x, F32).reshape(*np.shape(x)[:-1], -1, 32)
    a = np.abs(v).max(-1)
    inv = np.where(a > 0, F32(127) / np.where(a > 0, a, F32(1)), F32(0)).astype(F32)
    q = np.clip(np.rint(v*inv[..., None]), -127, 127).astype(np.int8)
    return q.reshape(np.shape(x)), a*F32(1/127), {}


def act32_fp16(x):
    """vj_gemv_q8_fused: per 32, scale amax/127 stored as fp16, round half away from zero."""
    v = np.asarray(x, F32).reshape(*np.shape(x)[:-1], -1, 32)
    d = np.abs(v).max(-1)/F32(127)
    inv = np.where(d > 0, F32(1)/np.where(d > 0, d, F32(1)), F32(0)).astype(F32)
    t = v*inv[..., None]
    q = np.sign(t)*np.floor(np.abs(t) + F32(0.5))
    with np.errstate(over='ignore'):
        return q.astype(np.int8).reshape(np.shape(x)), d.astype(np.float16).astype(F32), {}


def h128(x):
    """Orthonormal Sylvester H128 over the last axis, blocks of 128, fp32 butterflies as in the act bridge."""
    y = np.array(x, copy=True)
    shape = y.shape
    y = y.reshape(-1, 128)
    for h in (1, 2, 4, 8, 16, 32, 64):
        z = y.reshape(-1, 128//(2*h), 2, h)
        y = np.stack((z[:, :, 0] + z[:, :, 1], z[:, :, 0] - z[:, :, 1]), 2).reshape(-1, 128)
    return (y*y.dtype.type(0.08838834764831844)).reshape(shape)


def signs(seed, n):
    """FITQ sign plane: MT19937 words, bit set = negate."""
    words = np.random.RandomState(seed).randint(0, 1 << 32, n//32, dtype=np.uint32)
    return 1 - 2*np.unpackbits(words.view(np.uint8), bitorder='little').astype(np.int8)


def act_bridge(x, signed=True):
    """fitq_act::bridge: sign flips, H128, one int8 frame per vector, header {step, sum_q}."""
    v = np.asarray(x, F32)
    if signed:
        v = v*signs(1214, v.shape[-1]).astype(F32)
    v = h128(v)
    step = np.abs(v).max(-1)/F32(127)
    inv = np.where(step > 0, F32(1)/np.where(step > 0, step, F32(1)), F32(0)).astype(F32)
    q = np.rint(np.clip(v*inv[..., None], -127, 127)).astype(np.int8)
    return q, step, {'sum_q': q.sum(-1, dtype=np.int64)}


# ------------------------------------------------------------------------------------------------ codecs
def _u32(b):
    return np.frombuffer(b.tobytes(), '<u4')


def _f16(b):
    return np.frombuffer(b.tobytes(), '<f2').astype(F32)


def _f16_bits(b):
    """Independent FP16 decode from the bit fields, exact in float64."""
    h = np.frombuffer(b.tobytes(), '<u2').astype(np.int64)
    e, f, s = (h >> 10) & 31, h & 1023, np.where(h >> 15, -1.0, 1.0)
    v = np.where(e == 0, f*2.0**-24, (1024 + f)*np.exp2(e - 25.0))
    return s*np.where(e == 31, np.where(f == 0, np.inf, np.nan), v)


class Decoded:
    """codes [R,C] integers, scale [R, C/group] (fp32), zero [R, C/group] or None: weight = scale*(codes - zero)."""

    def __init__(self, codes, scale, group, zero=None):
        self.codes, self.scale, self.group, self.zero = codes, scale, group, zero

    def f64(self):
        s = np.repeat(self.scale.astype(np.float64), self.group, 1)
        z = 0.0 if self.zero is None else np.repeat(self.zero.astype(np.float64), self.group, 1)
        return s*(self.codes.astype(np.float64) - z)


class Codec:
    """kernel(): the kernel's bit manipulation. independent(): the format definition, by another route, as float64."""
    act = staticmethod(act32_rne)
    lanes, width, integer, bpw = 32, 32, True, None

    def values(self, d):
        return d.f64()


def _nibbles_kernel(words):
    """tb_w4_xor_dot: w ^ 0x88888888, low/high nibbles by mask; minus 8 is the 8*sum(x) correction."""
    u = words ^ np.uint32(0x88888888)
    lo, hi = (u & np.uint32(0x0F0F0F0F)), ((u >> np.uint32(4)) & np.uint32(0x0F0F0F0F))
    out = np.empty((*words.shape, 8), np.int16)
    for i in range(4):
        out[..., 2*i] = (lo >> np.uint32(8*i)) & np.uint32(255)
        out[..., 2*i + 1] = (hi >> np.uint32(8*i)) & np.uint32(255)
    return (out - 8).astype(np.int8)


class Q4Dot8(Codec):
    """VJ_Q4_DOT8 g32: 8 signed nibbles per u32, FP16 scale per 32."""
    group, bpw = 32, 4.5

    def kernel(self, p, R, C):
        return Decoded(_nibbles_kernel(_u32(p('codes')).reshape(R, C//8)).reshape(R, C),
                       _f16(p('scales')).reshape(R, C//self.group), self.group)

    def independent(self, p, R, C):
        table = np.array([0, 1, 2, 3, 4, 5, 6, 7, -8, -7, -6, -5, -4, -3, -2, -1], np.float64)
        b = p('codes')
        q = np.stack((table[b & 15], table[b >> 4]), -1).reshape(R, C)
        return q*np.repeat(_f16_bits(p('scales')).reshape(R, -1), self.group, 1)


class CtInt4(Codec):
    """compressed-tensors pack-quantized int4 (value + 8, low nibble first, u32 words), symmetric, any group.
    Kernel path: transcode to a VJ_Q4_DOT8 image, the scale rounded to FP16 and repeated per 32."""

    def __init__(self, group, scale_dtype):
        self.group, self.sd, self.bpw = group, scale_dtype, 4 + 16/group

    def _scale(self, p, R):
        b = p('scales')
        s = {'f16': _f16, 'f32': lambda v: np.frombuffer(v.tobytes(), '<f4'),
             'bf16': lambda v: (np.frombuffer(v.tobytes(), '<u2').astype(np.uint32) << 16).view(F32)}[self.sd](b)
        return s.reshape(R, -1)

    def kernel(self, p, R, C):
        w = _u32(p('codes')).reshape(R, C//8) ^ np.uint32(0x88888888)  # offset binary -> two's complement
        with np.errstate(over='ignore'):
            s = self._scale(p, R).astype(np.float16).astype(F32)
        return Decoded(_nibbles_kernel(w).reshape(R, C), np.repeat(s, self.group//32, 1), 32)

    def independent(self, p, R, C):
        b = p('codes').astype(np.int64)
        q = np.stack((b % 16 - 8, b//16 - 8), -1).reshape(R, C).astype(np.float64)
        return q*np.repeat(self._scale(p, R).astype(np.float64), self.group, 1)


class Q8Ggml(Codec):
    """GGUF Q8_0 -> VJ_Q8_DP4A planes (lossless copy); vj_gemv_q8_fused sums 16-element dots."""
    group, bpw, act, lanes = 32, 8.5, staticmethod(act32_fp16), 32

    def kernel(self, p, R, C):
        b = p('data').reshape(R, C//32, 34)
        return Decoded(b[..., 2:].reshape(R, C).view(np.int8), _f16(b[..., :2]).reshape(R, C//32), 32)

    def independent(self, p, R, C):
        rec = np.frombuffer(p('data').tobytes(), np.dtype([('d', 'S2'), ('q', 'u1', 32)]))
        q = rec['q'].astype(np.int64)
        q = np.where(q > 127, q - 256, q).astype(np.float64)
        d = _f16_bits(p('data').reshape(-1, 34)[:, :2])
        return (q*d[:, None]).reshape(R, C)


class Q40Ggml(Codec):
    """GGUF Q4_0 -> VJ_Q4_DOT8 (lossless: q - 8). Low nibble = element j, high = j + 16."""
    group, bpw = 32, 4.5

    def kernel(self, p, R, C):
        b = p('data').reshape(-1, 18)
        el = np.concatenate((b[:, 2:] & 15, b[:, 2:] >> 4), 1).astype(np.uint32) ^ 8  # q - 8 in two's complement
        w = (el.reshape(-1, 8) << (4*np.arange(8, dtype=np.uint32))).sum(1, dtype=np.uint32)
        return Decoded(_nibbles_kernel(w.reshape(R, C//8)).reshape(R, C), _f16(b[:, :2]).reshape(R, C//32), 32)

    def independent(self, p, R, C):
        b = p('data').reshape(-1, 18)
        q = np.empty((len(b), 32))
        for j in range(16):
            q[:, j], q[:, j + 16] = b[:, 2 + j] % 16 - 8.0, b[:, 2 + j]//16 - 8.0
        return (q*_f16_bits(b[:, :2])[:, None]).reshape(R, C)


def _perm8(s0, s1, sel):
    src = (np.uint64(s0) << np.uint64(32)) | np.uint64(s1)
    out = np.zeros(sel.shape, np.uint32)
    for i in range(4):
        pick = (sel >> np.uint32(8*i)) & np.uint32(7)
        out |= ((src >> (np.uint64(8)*pick.astype(np.uint64))) & np.uint64(255)).astype(np.uint32) << np.uint32(8*i)
    return out


class Mxfp4Ggml(Codec):
    """GGUF MXFP4 {u8 e; u8 qs[16]} -> the m5n pack image (natural nibble order), e2m1_i8 byte permute, 2^(e-128)."""
    group, bpw = 32, 4.25

    def kernel(self, p, R, C):
        b = p('data').reshape(-1, 17)
        el = np.concatenate((b[:, 1:] & 15, b[:, 1:] >> 4), 1).astype(np.uint32)
        w = (el.reshape(-1, 8) << (4*np.arange(8, dtype=np.uint32))).sum(1, dtype=np.uint32)
        codes = np.empty((len(w), 8), np.int8)
        for odd in (0, 1):
            n = (w >> np.uint32(4*odd)) & np.uint32(0x0F0F0F0F)
            sel, s = n & np.uint32(0x07070707), (n >> np.uint32(3)) & np.uint32(0x01010101)
            m = (s << np.uint32(8)) - s
            v = (_perm8(0xF4F8FAFC, 0xFDFEFF00, sel) & m) | (_perm8(0x0C080604, 0x03020100, sel) & ~m)
            for i in range(4):
                codes[:, 2*i + odd] = ((v >> np.uint32(8*i)) & np.uint32(255)).astype(np.uint8).view(np.int8)
        e = b[:, 0].astype(np.uint32)
        d = np.where(e > 0, (e - np.uint32(1)) << np.uint32(23), 0).astype(np.uint32).view(F32)
        return Decoded(codes.reshape(R, C), d.reshape(R, C//32), 32)

    def independent(self, p, R, C):
        """OCP definition: E2M1 value * 2^(e-127) (e = 0: ggml stores a zero block)."""
        b = p('data').reshape(-1, 17)
        n = np.concatenate((b[:, 1:] % 16, b[:, 1:]//16), 1).astype(np.int64)
        ex, man, sg = (n >> 1) & 3, n & 1, np.where(n >> 3, -1.0, 1.0)
        v = sg*np.where(ex == 0, man*0.5, (1 + man*0.5)*np.exp2(ex - 1.0))
        e = b[:, 0].astype(np.float64)
        return (v*np.where(e == 0, 0.0, np.exp2(e - 127))[:, None]).reshape(R, C)


class Q3Dot8(Codec):
    """VJ_Q3_DOT8 / VJ_Q2_DOT8 affine, group 64: bit stripes, dm = fp16 scale | fp16 zero point << 16."""
    group = 64

    def __init__(self, bits=3):
        self.bits, self.bpw = bits, bits + 0.5

    def _meta(self, p, R, C):
        dm = _u32(p('meta')).reshape(R, C//64)
        return dm

    def kernel(self, p, R, C):
        w = _u32(p('codes')).reshape(-1, self.bits)
        m3, m4, u = np.uint32(0x33333333), np.uint32(0x44444444), np.uint32
        s = [w[:, 0] & m3, (w[:, 0] >> u(2)) & m3, w[:, 1] & m3, (w[:, 1] >> u(2)) & m3]
        if self.bits == 3:
            x = w[:, 2]
            s[0] = s[0] | ((x << u(2)) & m4); s[1] = s[1] | ((x << u(1)) & m4)
            s[2] = s[2] | (x & m4); s[3] = s[3] | ((x >> u(1)) & m4)
        q = np.empty((len(w), 32), np.int8)
        for h, (ev, od) in enumerate(((s[0], s[1]), (s[2], s[3]))):  # dot16_q8: even / odd nibble stripes
            for i in range(8):
                q[:, 16*h + 2*i] = (ev >> u(4*i)) & u(15)
                q[:, 16*h + 2*i + 1] = (od >> u(4*i)) & u(15)
        dm = self._meta(p, R, C)
        f = lambda v: v.astype('<u2').view('<f2').astype(F32)
        return Decoded(q.reshape(R, C), f(dm & u(65535)), 64, f(dm >> u(16)))

    def independent(self, p, R, C):
        w = _u32(p('codes')).reshape(-1, self.bits).astype(np.int64)
        q = np.empty((len(w), 32))
        for k in range(32):  # sub4_code()
            v = (w[:, k//16] >> (4*((k % 16)//2) + 2*(k % 2))) & 3
            if self.bits == 3:
                v = v + 4*((w[:, 2] >> (4*((k % 16)//2) + 2*(k//16) + k % 2)) & 1)
            q[:, k] = v
        pair = _f16_bits(p('meta')).reshape(R, -1, 2)
        return np.repeat(pair[..., 0], 64, 1)*(q.reshape(R, C) - np.repeat(pair[..., 1], 64, 1))


class Fp8Block(Codec):
    """E4M3 codes with a UE8M0 scale per 32x32 block. The engine never dots FP8: it transcodes to VJ_Q8_DP4A or
    (VJ_DS41_TRUNK_ALL_W4, the production default) VJ_Q4_DOT8, so gemv runs both images."""
    integer, bpw = False, 8.0

    def _grid(self, p, R, C):
        return np.repeat(np.repeat(p('scale').reshape(-1, C//32), 32, 0)[:R], 32, 1).astype(np.int64)

    def kernel(self, p, R, C):
        b = p('codes').reshape(R, C)
        ax = (b & 0x7F).astype(np.int32)
        ex, man = ax >> 3, (ax & 7).astype(F32)
        v = np.where(ex == 0, np.ldexp(man, -9), np.ldexp(F32(1) + man/F32(8), ex - 7)).astype(F32)
        v = np.where(ax == 0x7F, np.nan, np.where(b & 0x80, -v, v))
        return np.ldexp(v, self._grid(p, R, C) - 127).astype(F32)

    def independent(self, p, R, C):
        t = np.empty(256)
        for i in range(256):
            e, m = (i >> 3) & 15, i & 7
            n = 2*m if e == 0 else (8 + m) << e
            t[i] = math.nan if i & 127 == 127 else math.copysign(n/1024, -1 if i & 128 else 1)
        return t[p('codes').reshape(R, C)]*2.0**(self._grid(p, R, C) - 127.0)

    def values(self, d):
        return d.astype(np.float64)


class FitqT3(Codec):
    """Signed two-sided H128 FITQ T3/32. Codes come from 32-bit windows of a 768-bit ring per 16x16 tile."""
    act, bpw = staticmethod(act_bridge), 3.0
    unit = F32(0.02089974470436573)
    K = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED)

    def kernel(self, p, R, C):
        """swar<P, Mode 2>: u24 limbs plus a packed byte cross term, nibble mix, ^0x80 -> int8."""
        u = np.uint32
        ring = _u32(p('codes')).reshape(-1, 24)
        out = np.empty((len(ring), 16, 16), np.int8)
        for r in range(16):
            bit = r*48
            w = bit >> 5
            prev, cur, nxt, off = ring[:, w - 1 if w else 23], ring[:, w], ring[:, w + 1], bit & 31
            for q in range(4):
                e = off + 12*(q + 1)
                a, b = (prev, cur) if e <= 32 else (cur, nxt)
                x = ((a.astype(np.uint64) << np.uint64(32) | b) >> np.uint64((-e) & 31)).astype(u)
                k = self.K[q]
                cross = (x & u(255))*u(k >> 24) + (x >> u(24))*u(k & 255)
                r1 = (x & u(0xFFFFFF))*u(k & 0xFFFFFF) + (cross << u(24))
                y = r1 & u(0x87878787)
                z = ((y + (y << u(4))) + r1) ^ u(0x80808080)
                out[:, r, 4*q:4*q + 4] = z.astype('<u4').view(np.int8).reshape(-1, 4)
        codes = out.reshape(R//16, C//16, 16, 16).transpose(0, 2, 1, 3).reshape(R, C)
        return Decoded(codes, _f16(p('s_row')).reshape(R, 1), C, np.full((R, 1), -421/256, F32))

    def independent(self, p, R, C):
        """The packer's definition (tools/stage3/fitq_t3.py): full 64-bit products over an explicit bit string."""
        words = _u32(p('codes')).reshape(-1, 24)
        bits = np.unpackbits(words.astype('>u4').view(np.uint8).reshape(-1, 96), axis=1)
        power = 1 << np.arange(31, -1, -1, dtype=np.uint64)
        out = np.empty((len(words), 64, 4), np.float64)
        for i in range(64):
            end = 12*(i + 1)
            state = (bits[:, np.arange(end - 32, end) % 768].astype(np.uint64)*power).sum(1, dtype=np.uint64)
            prod = (state*np.uint64(self.K[i % 4])) & np.uint64(0xFFFFFFFF)
            mix = (prod + (prod & np.uint64(0x87878787))*np.uint64(17)) & np.uint64(0xFFFFFFFF)
            for b in range(4):
                out[:, i, b] = (mix >> np.uint64(8*b)) & np.uint64(255)
        q = out.reshape(R//16, C//16, 16, 16).transpose(0, 2, 1, 3).reshape(R, C)
        return (q - 32347/256)*float(self.unit)*_f16_bits(p('s_row'))[:, None]

    def values(self, d):
        """Rotated-frame weights; the unit is part of the kernel epilogue."""
        return (d.codes.astype(np.float64) + 421/256)*float(self.unit)*d.scale.astype(np.float64)


class Q8Q4(Q8Ggml):
    """Q8_0 in the Qwen4 lane (q4_gemv.hiph gemv_rows): fp32 activation scale, 16 columns per lane, 64 lanes."""
    act, lanes, width = staticmethod(act32_rne), 64, 16


class KDecoded:
    """Unsigned codes and one fp16 pair per 32 columns: (scale, minimum), or for 6 bits the scales of either half."""

    def __init__(self, codes, pair, six):
        self.codes, self.scale, self.six = codes, pair, six

    def f64(self):
        R, C = self.codes.shape
        q, p = self.codes.astype(np.float64).reshape(R, -1, 32), self.scale.astype(np.float64)
        if self.six:
            return ((q - 32)*np.repeat(p, 16, 2)).reshape(R, C)
        return (q*p[..., :1] - p[..., 1:]).reshape(R, C)


class KQuant(Codec):
    """GGUF Q4_K / Q5_K / Q6_K -> the expert planes of q4_abi.hpp: 16 bytes of low nibbles, 0 / 4 / 8 bytes of bit planes
    and two fp16 per 32 columns. The products scale*sub-scale are rounded to fp16, so the deployed value differs slightly
    from ggml's; independent() is the deployed definition and source() is ggml's."""
    lanes = 64

    def __init__(self, planes):
        self.P, self.block, self.bpw = planes, (144, 176, 210)[planes], (20 + 4*planes)/4

    def _fields(self, b):
        """Codes [blocks, 256] and unrounded pairs [blocks, 8, 2], one element at a time from the ggml block layout."""
        v = b.reshape(-1, self.block).astype(np.int64)
        q = np.empty((len(v), 256), np.int64)
        if self.P == 2:
            for i in range(256):
                h, j, l = i//128, i % 128//32, i % 32  # half, nibble/crumb stream, lane
                q[:, i] = v[:, 64*h + 32*(j % 2) + l]//16**(j//2) % 16 + 16*(v[:, 128 + 32*h + l]//4**j % 4)
            sub = np.where(v[:, 192:208] > 127, v[:, 192:208] - 256, v[:, 192:208])
            pair = _f16_bits(b.reshape(-1, 210)[:, 208:])[:, None]*sub
            return q, pair.reshape(-1, 8, 2)
        d = _f16_bits(b.reshape(-1, self.block)[:, :4]).reshape(-1, 2)
        t, sub = v[:, 4:16], np.empty((len(v), 8, 2))
        for i in range(8):
            if i < 4:
                sub[:, i, 0], sub[:, i, 1] = t[:, i] % 64, t[:, 4 + i] % 64
            else:
                sub[:, i, 0] = t[:, 4 + i] % 16 + 16*(t[:, i - 4]//64)
                sub[:, i, 1] = t[:, 4 + i]//16 + 16*(t[:, i]//64)
        low = 48 if self.P else 16
        for i in range(256):
            j, l = i//32, i % 32
            q[:, i] = v[:, low + 32*(j//2) + l]//16**(j % 2) % 16
            if self.P:
                q[:, i] += 16*(v[:, 16 + l]//2**j % 2)
        return q, sub*d[:, None]

    def _value(self, q, pair, R, C):
        q = q.reshape(-1, 8, 32).astype(np.float64)
        w = (q - 32)*np.repeat(pair, 16, 2) if self.P == 2 else q*pair[..., :1] - pair[..., 1:]
        return w.reshape(R, C)

    def independent(self, p, R, C):
        q, pair = self._fields(p('data'))
        with np.errstate(over='ignore'):
            pair = _f16_bits(pair.astype('<f2')).reshape(pair.shape)
        return self._value(q, pair, R, C)

    def source(self, p, R, C):
        return self._value(*self._fields(p('data')), R, C)

    def _codes(self, b):
        """k_codes() of q4_load.hpp, vectorised."""
        b = b.reshape(-1, self.block)
        if self.P == 2:
            ql, qh = b[:, :128].reshape(-1, 2, 2, 32), b[:, 128:192].reshape(-1, 2, 32)
            q = np.concatenate([(ql >> 4*n) & 15 for n in (0, 1)], 2)  # [blocks, half, 4, 32]
            q = q | np.stack([(qh >> 2*j & 3) << 4 for j in range(4)], 2)
            pair = _f16(b[:, 208:])[:, None]*b[:, 192:208].view(np.int8).astype(F32)
        else:
            s = b[:, 4:16]
            lo, hi = s[:, :8] & 63, s[:, :8] >> 6 << 4
            sc = np.concatenate((lo[:, :4], (s[:, 8:] & 15) | hi[:, :4]), 1).astype(F32)
            mn = np.concatenate((lo[:, 4:], (s[:, 8:] >> 4) | hi[:, 4:]), 1).astype(F32)
            low = b[:, 48 if self.P else 16:].reshape(-1, 4, 32)
            q = np.stack((low & 15, low >> 4), 2).reshape(-1, 8, 32)
            if self.P:
                q = q | np.stack([(b[:, 16:48] >> j & 1) << 4 for j in range(8)], 1)
            d = _f16(b[:, :4]).reshape(-1, 2)
            pair = np.stack((d[:, :1]*sc, d[:, 1:]*mn), 2)
        with np.errstate(over='ignore'):
            return q.reshape(-1, 32), pair.reshape(-1, 2).astype('<f2')

    def planes(self, b, C):
        """pack_planes(): one image row = all nibbles, then all bit planes, then all fp16 pairs."""
        q, pair = self._codes(b)
        o, g = q.reshape(-1, 4, 2, 4), C//32
        out = [((o[:, :, 0] & 15) | (o[:, :, 1] & 15) << 4).astype(np.uint8).reshape(-1, 16*g)]
        if self.P:
            bit = q.reshape(-1, 8, 4)
            out.append(np.stack([np.bitwise_or.reduce([(bit[:, j] >> 4 + k & 1) << j for j in range(8)])
                                 for k in range(self.P)], 1).astype(np.uint8).reshape(-1, 4*self.P*g))
        out.append(np.frombuffer(pair.tobytes(), np.uint8).reshape(-1, 4*g))
        return np.concatenate(out, 1)

    def unplane(self, image, R, C):
        """group<P>() of q4_kernels.hip: columns 4j..4j+3 from dword j/2, the odd j from the high nibbles."""
        g, u = C//32, np.uint32
        n = _u32(image[:, :16*g]).reshape(-1, 4)
        h = _u32(image[:, 16*g:(16 + 4*self.P)*g]).reshape(-1, self.P) if self.P else None
        q = np.empty((R*g, 32), np.uint8)
        for j in range(8):
            c = (n[:, j//2] >> u(4*(j & 1))) & u(0x0F0F0F0F)
            for k in range(self.P):
                c = c | ((h[:, k] >> u(j)) & u(0x01010101)) << u(4 + k)
            q[:, 4*j:4*j + 4] = c.astype('<u4').view(np.uint8).reshape(-1, 4)
        return KDecoded(q.reshape(R, C), _f16(image[:, (16 + 4*self.P)*g:]).reshape(R, g, 2), self.P == 2)

    def kernel(self, p, R, C):
        return self.unplane(self.planes(p('data'), C), R, C)

    def gemv(self, d, x, track):
        """expert_up / expert_down: one group per lane, then a tree over the lanes. -> [M, R] fp32, q, xs"""
        q, xs, _ = act32_rne(x)
        M, C = q.shape
        half = (q.reshape(M, -1, 16).sum(-1, dtype=np.int64).astype(F32)*np.repeat(xs, 2, 1)).reshape(M, -1, 2)
        acc = np.zeros((M, len(d.codes), C//32), F32)
        for g in range(C//32):
            s = slice(32*g, 32*g + 32)
            a, x1 = d.scale[:, g], xs[:, g, None]
            if d.six:
                for h in (0, 1):
                    t = slice(32*g + 16*h, 32*g + 16*h + 16)
                    dp = track(d.codes[:, t], q[:, t]).T
                    f = (x1.astype(np.float64)*dp - np.float64(F32(32)*half[:, g, h, None])).astype(F32)  # fmaf
                    acc[..., g] += a[None, :, h]*f
            else:
                dp = track(d.codes[:, s], q[:, s]).T.astype(F32)
                acc[..., g] = a[None, :, 0]*x1*dp - a[None, :, 1]*(half[:, g, 0] + half[:, g, 1])[:, None]
        return _tree(acc), q, xs


class Q6Head(KQuant):
    """The Qwen4 output head: Q6_K codes minus 32 as int8 with their own fp16 scale per 16 columns."""
    lanes, width = 64, 16

    def __init__(self):
        super().__init__(2)
        self.bpw = 9.0

    def kernel(self, p, R, C):
        q, pair = self._codes(p('data'))
        return Decoded((q.astype(np.int16) - 32).astype(np.int8).reshape(R, C), pair.astype(F32).reshape(R, C//16), 16)


class Iq4Nl(Codec):
    """GGUF IQ4_NL (Qwen4 token embedding): decoded to fp32 on the host, never dotted."""
    integer, bpw = False, 4.5
    NL = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)

    def kernel(self, p, R, C):
        b = p('data').reshape(-1, 18)
        el = np.concatenate((b[:, 2:] & 15, b[:, 2:] >> 4), 1)
        return (_f16(b[:, :2])[:, None]*np.array(self.NL, np.int8)[el]).astype(F32).reshape(R, C)

    def independent(self, p, R, C):
        b = p('data').reshape(-1, 18)
        q = np.empty((len(b), 32))
        for j in range(32):
            q[:, j] = [self.NL[v] for v in (b[:, 2 + j % 16]//16**(j//16) % 16)]
        return (_f16_bits(b[:, :2])[:, None]*q).reshape(R, C)

    def values(self, d):
        return d.astype(np.float64)


CODECS = {'fitq_t3': FitqT3(), 'vj_q4_dot8_g32': Q4Dot8(), 'vj_q3_dot8_g64': Q3Dot8(3), 'vj_q2_dot8_g64': Q3Dot8(2),
          'fp8_e4m3_b32': Fp8Block(), 'ggml_q8_0': Q8Ggml(), 'ggml_q4_0': Q40Ggml(), 'ggml_mxfp4': Mxfp4Ggml(),
          'ggml_q8_0_q4': Q8Q4(), 'ggml_q4_k': KQuant(0), 'ggml_q5_k': KQuant(1), 'ggml_q6_k': KQuant(2),
          'ggml_q6_k_head': Q6Head(), 'ggml_iq4_nl': Iq4Nl(),
          **{f'ct_int4_g{g}_{s}': CtInt4(g, s) for g in (32, 64, 128) for s in ('bf16', 'f16', 'f32')}}
RAW = ('f32', 'f16', 'bf16', 'i32')


def decode(sm, t, codecs=None):
    c = (codecs or CODECS)[t['codec']]
    return c, c.kernel(lambda n: sm.part(t, n), t['rows'], t['cols'])


# ------------------------------------------------------------------------------------------------ encoders
def _group(w, g):
    return w.reshape(w.shape[0], -1, g)


def enc_int(w, g, top):
    """quant_block_q8 / _q4: scale = fp16(amax/top), nearest even, symmetric."""
    b = _group(np.asarray(w, F32), g)
    with np.errstate(over='ignore'):
        d = (np.abs(b).max(-1)/F32(top)).astype(np.float16).astype(F32)
    inv = np.where(d > 0, F32(1)/np.where(d > 0, d, F32(1)), F32(0)).astype(F32)
    return Decoded(np.clip(np.rint(b*inv[..., None]), -top, top).astype(np.int8).reshape(w.shape), d, g)


def enc_affine(w, bits, g=64):
    """pack_f32_to_vj_sub4: min/max affine group, fp16 scale and zero point."""
    b, top = _group(np.asarray(w, F32), g), (1 << bits) - 1
    lo, hi = b.min(-1), b.max(-1)
    d = np.where(hi == lo, F32(1), (hi - lo)/F32(top)).astype(np.float16).astype(F32)
    d = np.where(d == 0, F32(2**-24), d)
    z = (-lo/d).astype(np.float16).astype(F32)
    q = np.rint(np.clip(b/d[..., None] + z[..., None], 0, top))
    return Decoded(q.astype(np.int8).reshape(w.shape), d, g, z)


def enc_levels(w, levels, g=64, iters=12):
    """Symmetric levels with a least-squares fp16 scale (Lloyd): Q2G64 (+-1, +-3) or ternary (-1, 0, 1)."""
    b, lv = _group(np.asarray(w, np.float64), g), np.asarray(levels, np.float64)
    s = np.sqrt((b*b).mean(-1))/np.sqrt((lv*lv).mean())
    cut = (lv[1:] + lv[:-1])/2
    for _ in range(iters):
        q = lv[np.searchsorted(cut, b/np.where(s > 0, s, 1)[..., None])]
        den = (q*q).sum(-1)
        s = np.where(den > 0, (q*b).sum(-1)/np.where(den > 0, den, 1), s)
    s = s.astype(np.float16).astype(F32)
    q = lv[np.searchsorted(cut, b/np.where(s > 0, s, 1).astype(np.float64)[..., None])]
    return Decoded(q.astype(np.int8).reshape(w.shape), s, g)


def enc_mxfp4(w):
    """E2M1 per 32 with a power-of-two scale; the exponent with the least squared error of four candidates."""
    b = _group(np.asarray(w, np.float64), 32)
    grid = np.array([-12, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 12], np.float64)
    cut = (grid[1:] + grid[:-1])/2
    amax = np.abs(b).max(-1)
    e0 = np.ceil(np.log2(np.where(amax > 0, amax, 1)/12))
    best = None
    for k in (-2, -1, 0, 1):
        s = np.exp2(np.clip(e0 + k, -127, 127))
        q = grid[np.searchsorted(cut, b/s[..., None])]
        err = ((q*s[..., None] - b)**2).sum(-1)
        if best is None:
            best = [err, q, s]
        else:
            m = err < best[0]
            best = [np.where(m, err, best[0]), np.where(m[..., None], q, best[1]), np.where(m, s, best[2])]
    return Decoded(best[1].astype(np.int8).reshape(w.shape), np.where(amax > 0, best[2], 0).astype(F32), 32)


ENCODERS = {  # name: (encoder, bits per weight, note)
    'q8_g32': (lambda w: enc_int(w, 32, 127), 8.5, 'VJ_Q8_DP4A'),
    'int4_sym_g32': (lambda w: enc_int(w, 32, 7), 4.5, 'VJ_Q4_DOT8'),
    'int4_sym_g64': (lambda w: enc_int(w, 64, 7), 4.25, 'VJ_Q4_DOT8 codes, one FP16 scale per 64'),
    'mxfp4': (enc_mxfp4, 4.25, 'E2M1 + UE8M0 per 32'),
    'q3_affine_g64': (lambda w: enc_affine(w, 3), 3.5, 'VJ_Q3_DOT8'),
    'q2_affine_g64': (lambda w: enc_affine(w, 2), 2.5, 'VJ_Q2_DOT8'),
    'q2_sym_g64': (lambda w: enc_levels(w, (-3, -1, 1, 3)), 2.25, 'VJ_Q2G64'),
    'ternary_g64': (lambda w: enc_levels(w, (-1, 0, 1)), 2.25, 'ternary in 2-bit cells (Q2G64 storage)'),
}


# ------------------------------------------------------------------------------------------------ checks
def check_codec(sm, codecs=None):
    rows, bad = [], 0
    for t in sm.m['tensors']:
        if t['codec'] in RAW:
            continue
        c, d = decode(sm, t, codecs)
        ref = CODECS[t['codec']].independent(lambda n: sm.part(t, n), t['rows'], t['cols'])
        got = c.values(d)
        # Exact on both sides except T3, whose definition multiplies three rounded factors in another order.
        miss = ~((got == ref) | (np.isnan(got) & np.isnan(ref)))
        if t['codec'] == 'fitq_t3':
            miss = np.abs(got - ref) > 1e-12*np.abs(ref)
        n, nonfinite = int(miss.sum()), int((~np.isfinite(got)).sum())
        bad += n + nonfinite
        row = dict(tensor=t['tensor'], codec=t['codec'], role=t['role'], weights=int(got.size), mismatches=n,
                   nonfinite=nonfinite, provenance='real_weights')
        if hasattr(c, 'source'):  # what the fp16 products of the deployed image cost against the file's own values
            src = c.source(lambda n: sm.part(t, n), t['rows'], t['cols'])
            row['relative_error_to_file_values'] = float(np.linalg.norm(got - src)/max(np.linalg.norm(src), 1e-300))
        rows.append(row)
    if not rows:
        raise ValueError('no quantised samples')
    return dict(ok=bad == 0, mismatches=bad, weights=sum(r['weights'] for r in rows), tensors=rows,
                formats=sorted({r['codec'] for r in rows}), limit='0 mismatches, 0 nonfinite')


def int_dot(codes, act):
    """Exact sums, the same sums in wrapping int32, and the largest magnitude any partial sum can reach."""
    c, a = np.asarray(codes, np.int64), np.asarray(act, np.int64)
    exact = c @ a.T
    wrapped = ((exact + 2**31) % 2**32) - 2**31
    return exact, wrapped, np.abs(c) @ np.abs(a).T


def _tree(acc):
    n = acc.shape[-1]
    while n > 1:
        half = (n + 1)//2
        nxt = acc[..., :half].copy()
        nxt[..., :n - half] += acc[..., half:n]
        acc, n = nxt, half
    return acc[..., 0]


def kernel_gemv(codec, d, x):
    """[M, C] fp32 activations -> ([M, R] kernel output fp32, float64 with the same int8 activations, stats)."""
    stats = dict(max_abs_accumulator=0, max_partial_bound=0, int32_overflows=0)

    def track(codes, act):
        e, w, b = int_dot(codes, act)
        stats['max_abs_accumulator'] = max(stats['max_abs_accumulator'], int(np.abs(e).max()))
        stats['max_partial_bound'] = max(stats['max_partial_bound'], int(b.max()))
        stats['int32_overflows'] += int((e != w).sum())
        return w

    if isinstance(d, KDecoded):
        y, q, xs = codec.gemv(d, x, track)
        w64, qx = d.f64(), q.astype(np.float64)*np.repeat(xs, 32, 1).astype(np.float64)
        return y, qx @ w64.T, np.abs(qx) @ np.abs(w64).T, stats
    q, xs, hdr = codec.act(x)
    M, C = q.shape
    R = d.codes.shape[0]
    if isinstance(codec, FitqT3):
        acc = track(d.codes, q).T  # [M, R]
        adj = acc.astype(F32) + F32(421/256)*hdr['sum_q'].astype(F32)[:, None]
        y = ((adj*xs[:, None])*codec.unit)*d.scale[:, 0][None]
        w64 = codec.values(d)
        qx = q.astype(np.float64)*xs[:, None].astype(np.float64)
        return y, qx @ w64.T, np.abs(qx) @ np.abs(w64).T, stats
    width = codec.width
    acc = np.zeros((M, R, codec.lanes), F32)
    for b in range(C//width):
        s = slice(width*b, width*b + width)
        dp = track(d.codes[:, s], q[:, s]).T.astype(F32)
        g, xb = width*b//d.group, width*b//32
        if d.zero is not None:  # fmaf(ds.x, dp, -zero*sum_x) then fmaf(scale, .., acc)
            sx = q[:, s].sum(1, dtype=np.int64).astype(F32)*xs[:, xb]
            t = (xs[:, xb, None].astype(np.float64)*dp - (d.zero[:, g][None]*sx[:, None])).astype(F32)
            step = d.scale[:, g][None].astype(np.float64)*t
        else:
            step = (d.scale[:, g][None]*xs[:, xb, None]).astype(np.float64)*dp
        lane = b % codec.lanes
        acc[..., lane] = (acc[..., lane] + step).astype(F32)
    w64 = d.f64()
    qx = q.astype(np.float64)*np.repeat(xs, 32, 1).astype(np.float64)
    return _tree(acc), qx @ w64.T, np.abs(qx) @ np.abs(w64).T, stats


def compare(codec, d, x, w64=None):
    y, same, mag, st = kernel_gemv(codec, d, x)
    true = np.asarray(x, np.float64)
    if isinstance(codec, FitqT3):  # the weights are in the rotated frame
        true = h128(true*signs(1214, true.shape[-1]))
    w64 = codec.values(d) if w64 is None else w64
    ref = true @ w64.T
    yy = y.astype(np.float64)
    rms = np.sqrt((ref**2).mean(1, keepdims=True))
    rms = np.where(rms > 0, rms, 1)
    cos = (yy*ref).sum(1)/np.maximum(np.linalg.norm(yy, axis=1)*np.linalg.norm(ref, axis=1), 1e-300)
    return dict(rows=int(y.shape[1]), activation_rows=int(y.shape[0]),
                arithmetic_worst_relative_error=float((np.abs(yy - same)/np.maximum(mag, 1e-300)).max()),
                worst_error_over_rms=float((np.abs(yy - ref)/rms).max()),
                relative_l2_error=float(np.linalg.norm(yy - ref)/max(np.linalg.norm(ref), 1e-300)),
                min_cosine=float(cos.min()), finite=bool(np.isfinite(yy).all()),
                accumulator=dict(st, int32_limit=INT32_MAX, int32_used=st['max_abs_accumulator']/INT32_MAX,
                                 above_exact_f32_integers=st['max_abs_accumulator'] > F32_EXACT_INT))


def scale_report(d):
    s = np.abs(d.scale[d.scale != 0].astype(np.float64))
    if not len(s):
        return dict(max_scale=0.0, fp16_overflow=0, fp16_subnormal=0)
    return dict(max_scale=float(s.max()), min_nonzero_scale=float(s.min()), fp16_used=float(s.max()/FP16_MAX),
                fp16_overflow=int((~np.isfinite(d.scale)).sum()), fp16_subnormal=int((s < FP16_MIN_NORMAL).sum()))


def _images(t, codec, d):
    """The device image(s) whose integer path runs for this tensor."""
    if t.get('deployed') == 'q8':  # q8_rows() of the Qwen4 loader: fp16(amax/127), then round by that scale
        w = np.asarray(codec.source(lambda n: t['raw'](n), *d.codes.shape), F32)
        b = _group(w, 32)
        s = (np.abs(b).max(-1)/F32(127)).astype(np.float16).astype(F32)
        q = np.clip(np.rint(b/np.where(s > 0, s, F32(1))[..., None]), -127, 127)*(s > 0)[..., None]
        return [('q8 (rounded by the loader)', CODECS['ggml_q8_0_q4'], Decoded(q.astype(np.int8).reshape(w.shape), s, 32),
                 w.astype(np.float64))]
    if codec.integer:
        return [(t['codec'], codec, d, None)]
    w = codec.values(d)
    return [('vj_q4_dot8_g32 (W4 transcode, production default)', CODECS['vj_q4_dot8_g32'], enc_int(d, 32, 7), w),
            ('vj_q8_dp4a (Q8 transcode)', CODECS['vj_q4_dot8_g32'], enc_int(d, 32, 127), w)]


def check_gemv(sm, M=4):
    out, ok = [], True
    for t in sm.m['tensors']:
        if t['codec'] in RAW or 'activation' not in t:  # {} = synthetic activations
            continue
        a = t['activation']
        if a.get('states'):
            x, prov = sm.dense(a['states'])[-M:], a.get('provenance', REAL)
            if prov not in (REAL, SYNTH):
                raise ValueError('unknown provenance')
        else:
            x = np.random.default_rng(20261222).standard_normal((M, t['cols'])).astype(F32)
            prov = SYNTH
        x = x[:, a.get('first', 0):a.get('first', 0) + t['cols']]
        codec, d = decode(sm, t)
        for name, c, img, w in _images(dict(t, raw=lambda n: sm.part(t, n)), codec, d):
            r = compare(c, img, x, w)
            fails = [k for k, bad in (
                ('arithmetic', not r['arithmetic_worst_relative_error'] <= ARITH_LIMIT),
                ('int32_overflow', r['accumulator']['int32_overflows'] > 0), ('nonfinite', not r['finite']),
                ('fp16_scale', scale_report(img)['fp16_overflow'] > 0),
                ('cosine', not r['min_cosine'] >= COS_LIMIT)) if bad]
            ok &= not fails
            out.append(dict(tensor=t['tensor'], role=t['role'], image=name, activation=a.get('note', 'standard normal'),
                            provenance=prov, failed=fails, scales=scale_report(img), **r))
    if not out:
        raise ValueError('no gemv samples')
    return dict(ok=ok, tensors=out, limits=dict(arithmetic=ARITH_LIMIT, min_cosine=COS_LIMIT, int32=INT32_MAX,
                                               fp16=FP16_MAX, cosine_source='parity_real.sh --min-cos'))


# ---------------------------------------------------------------- router
def router_scores(rule, logits):
    if rule == 'sigmoid':
        return F32(1)/(F32(1) + np.exp(-logits))
    if rule == 'sqrtsoftplus':
        return np.sqrt(np.where(logits > 20, logits, np.log1p(np.exp(np.minimum(logits, 20)))))
    if rule in ('softmax', 'none'):  # monotone: the top-k of the logits
        return logits
    raise ValueError(f'unknown router score {rule!r}')


def route(rule, k, w, bias, x):
    s = router_scores(rule, np.asarray(x, F32) @ np.asarray(w, F32).T)
    return np.argsort(-(s if bias is None else s + bias), axis=1, kind='stable')[:, :k]


def distinct(ids, groups):
    """Distinct experts in each group of row indices."""
    s = np.sort(ids[groups].reshape(len(groups), -1), 1)
    return 1 + (s[:, 1:] != s[:, :-1]).sum(1)


def uniform_union(n, k, m):
    """The formula of the sealed specs: independent rows, every expert equally likely."""
    return n*(1 - (1 - k/n)**m)


def _summary(per_layer, bytes_per_expert, layers, dense, m, prov, weights=None, **extra):
    means = np.array([np.mean(v) for v in per_layer])
    mean = float(means.mean())
    cost = np.ones(len(means)) if weights is None else np.asarray(weights, np.float64)
    routed = float((means*cost).sum()/cost.sum())*layers*bytes_per_expert  # layers whose experts cost more count more
    return dict(m_rows=m, distinct_experts_per_layer=round(mean, 3), min_layer=round(float(min(np.mean(v) for v in per_layer)), 2),
                max_layer=round(float(max(np.mean(v) for v in per_layer)), 2), routed_bytes_per_step_per_gpu=int(routed),
                total_bytes_per_step_per_gpu=int(routed + dense), provenance=prov, layers_used=len(per_layer), **extra)


def spec_bytes(spec):
    """(routed bytes per expert on the critical card, dense bytes per step per card, MoE layers), from the sealed spec."""
    m1, a = spec['active_bytes_per_step']['M1'], spec['architecture']
    layers = a.get('n_moe_layers', a['n_layer'])
    return m1['routed_active_per_gpu_bytes']/(layers*a['n_expert_used']), m1['dense_per_gpu_bytes'], layers


def check_union(sm, spec, extra_m=None):
    r = sm.m['router']
    k, rng = r['top_k'], np.random.default_rng(20261222)
    per_expert, dense, n_layers = spec_bytes(spec)
    ms = sorted({*UNION_M, *([extra_m] if extra_m else [])})
    ids = {int(l): sm.dense(t) for l, t in r['recorded_ids'].items()}
    each = spec['prune_summary'].get('bytes_per_routed_expert_full_per_layer')
    order = {int(l): i for i, l in enumerate(sorted(r['experts_per_layer'], key=int))}
    cost = lambda layers: None if each is None else [each[order[l]] for l in layers]
    n_exp = {int(l): n for l, n in r['experts_per_layer'].items()}
    if len(ids) not in (0, n_layers) or len(n_exp) != n_layers:
        raise ValueError('recorded router ids must cover every MoE layer')
    texts = r['texts']  # [{name, first, rows, skip}] rows of one text are consecutive positions; skip = shared prefix
    # 1. The recorded ids must follow from the sealed router weights and the sealed states.
    match = []
    for lay in r['layers']:
        if lay.get('states'):
            w, b = sm.dense(lay['weight']), sm.dense(lay['bias']) if lay.get('bias') else None
            got = route(r['score'], k, w, b, sm.dense(lay['states']))
            want = ids[lay['layer']][:, :k]
            share = float(np.mean([len(set(a) & set(c))/k for a, c in zip(got.tolist(), want.tolist())]))
            match.append(dict(layer=lay['layer'], rows=len(want), id_overlap=share, provenance=REAL))
    ok = all(m['id_overlap'] >= ROUTER_LIMIT for m in match)
    # 2. Rows that belong to one text (MTP verify, a prefill chunk): every window of M consecutive rows.
    same, indep = [], []
    for m in ms:
        g = [np.arange(t['first'] + i, t['first'] + i + m) for t in texts for i in range(t['rows'] - m + 1)]
        if ids and g:
            same.append(_summary([distinct(v[:, :k], np.array(g)) for v in ids.values()], per_expert, n_layers, dense, m, REAL, cost(ids),
                                 windows=len(g), texts=sum(t['rows'] >= m for t in texts)))
        else:
            same.append(dict(m_rows=m, distinct_experts_per_layer=None, provenance=REAL,
                             not_covered=f'no recorded text has {m} consecutive rows'))
        # 3. Independent streams, real rows: one row from each of M texts while there are M texts.
        own = [np.arange(t['first'] + t['skip'], t['first'] + t['rows']) for t in texts]
        if ids and m <= len(texts) and (m == 1 or len(texts) > 1):
            g = [[rng.choice(own[j]) for j in rng.permutation(len(texts))[:m]] for _ in range(2000)]
            indep.append(_summary([distinct(v[:, :k], np.array(g)) for v in ids.values()], per_expert, n_layers, dense, m, REAL, cost(ids),
                                  sampling='one row from each of M different texts', texts=len(texts)))
        elif ids and len(texts) > 1 and m <= sum(map(len, own)):
            pool = np.concatenate(own)
            g = [rng.choice(pool, m, replace=False) for _ in range(2000)]
            indep.append(_summary([distinct(v[:, :k], np.array(g)) for v in ids.values()], per_expert, n_layers, dense, m, REAL, cost(ids),
                                  sampling=f'random positions of {len(texts)} texts: fewer texts than streams, reads low',
                                  texts=len(texts)))
    # 4. Independent streams, synthetic states through the real router: RMS-normed Gaussian times the real norm weight.
    synth, calib = [], []
    draws = {}
    for lay in r['layers']:
        w, b = sm.dense(lay['weight']), sm.dense(lay['bias']) if lay.get('bias') else None
        x = rng.standard_normal((1024, w.shape[1])).astype(F32)
        x /= np.sqrt((x*x).mean(1, keepdims=True))
        if lay.get('norm'):
            x *= sm.dense(lay['norm'])
        draws[lay['layer']] = route(r['score'], k, w, b, x)
    for m in ms:
        g = np.array([rng.choice(1024, m, replace=False) for _ in range(1000)])
        synth.append(_summary([distinct(v, g) for v in draws.values()], per_expert, n_layers, dense, m, SYNTH, cost(draws),
                              states='independent Gaussian directions, RMS-normed, times the real norm weight'))
    if ids and len(texts) > 1:
        for m in range(2, len(texts) + 1):
            g = np.array([[rng.choice(own[j]) for j in rng.permutation(len(texts))[:m]] for _ in range(2000)])
            real = float(np.mean([distinct(ids[l][:, :k], g).mean() for l in draws]))
            fake = float(np.mean([distinct(v, np.array([rng.choice(1024, m, replace=False) for _ in range(1000)])).mean()
                                  for v in draws.values()]))
            calib.append(dict(m_rows=m, real_states=round(real, 3), synthetic_states=round(fake, 3),
                              synthetic_over_real=round(fake/real, 4), layers=sorted(draws)))
    formula = [dict(m_rows=m, distinct_experts_per_layer=round(float(np.mean([uniform_union(n, k, m) for n in n_exp.values()])), 3),
                    provenance='spec_formula (no weights, no states)') for m in ms]
    for other, doc in getattr(sm, 'others', {}).items():
        o_each, o_dense, _ = spec_bytes(doc)
        for row in (*same, *indep, *synth):
            if row['distinct_experts_per_layer'] is not None:
                row.setdefault('other_placements_total_per_gpu', {})[other] = int(
                    row['routed_bytes_per_step_per_gpu']*o_each/per_expert + o_dense)
    return dict(ok=ok, top_k=k, router_score=r['score'], router_reproduces_recorded_ids=match,
                limit=f'recorded top-k reproduced to >= {ROUTER_LIMIT}',
                bytes_per_expert_per_gpu=per_expert, dense_bytes_per_step_per_gpu=dense, moe_layers=n_layers,
                one_text=same, independent_streams_real=indep, independent_streams_synthetic=synth,
                synthetic_calibration=calib, uniform_formula=formula, states_note=r['states_note'],
                texts=[dict(name=t['name'], rows=t['rows'], shared_prefix_skipped_for_independent=t['skip']) for t in texts])


# ---------------------------------------------------------------- formats
def error_of(w, d):
    e = d.f64() - w
    num, den = float((e*e).sum()), float((w*w).sum())
    if den == 0:
        raise ValueError('all-zero weight sample')
    return dict(sqnr_db=round(10*math.log10(den/num), 3) if num else None, relative_frobenius=math.sqrt(num/den), exact=num == 0)


def format_bits(sm, role):
    return {CODECS[t['codec']].bpw for t in sm.tensors(role=role)}


def check_formats(sm, spec, union=None):
    union = union or check_union(sm, spec)
    per_expert, dense, layers = spec_bytes(spec)
    pick = {}
    for row in union['independent_streams_synthetic'] + union['independent_streams_real'] + union['one_text']:
        if row['distinct_experts_per_layer'] is not None and row['m_rows'] in (1, 4, 8):
            pick[row['m_rows']] = row  # later lists win: real one-text rows first choice
    tensors, rows = [t for t in sm.m['tensors'] if t.get('formats')], []
    if not tensors:
        raise ValueError('no format samples')
    src_bpw = spec['prune_summary'].get('routed_bits_per_weight')  # several formats: the mean over the sealed tensor table
    if src_bpw is None:
        bits = format_bits(sm, 'routed-expert')
        if len(bits) != 1:
            raise ValueError('routed experts must have one source format')
        src_bpw = bits.pop()
    for name, (enc, bpw, note) in ENCODERS.items():
        errs = []
        for t in tensors:
            codec, d = decode(sm, t)
            w = codec.values(d)
            frame = 'rotated (kernel basis)' if t['codec'] == 'fitq_t3' else 'as stored'
            errs.append(dict(tensor=t['tensor'], role=t['role'], source=t['codec'], frame=frame, provenance='real_weights',
                             **error_of(w, enc(w))))
            if t['codec'] == 'fitq_t3':
                plain = h128(w)*signs(1214, t['cols'])
                errs.append(dict(tensor=t['tensor'], role=t['role'], source=t['codec'], frame='input basis',
                                 provenance='real_weights', **error_of(plain, enc(plain))))
        routed = [e for e in errs if e['role'] == 'routed-expert']
        rows.append(dict(format=name, layout=note, bits_per_weight=bpw,
                         routed_worst_sqnr_db=min((e['sqnr_db'] for e in routed if e['sqnr_db'] is not None), default=None),
                         bytes_per_step_per_gpu={f'M{m}': dict(
                             routed=int(u['routed_bytes_per_step_per_gpu']*bpw/src_bpw),
                             total_dense_unchanged=int(u['routed_bytes_per_step_per_gpu']*bpw/src_bpw + dense),
                             union_provenance=u['provenance']) for m, u in sorted(pick.items())},
                         tensors=errs))
    finite = all(math.isfinite(e['relative_frobenius']) for r in rows for e in r['tensors'])
    return dict(ok=finite, measure='weight error only; NOT a quality claim. Quality needs teacher-forced KL on the whole model.',
                reference='the deployed weights in the sample, not the original checkpoint', routed_source_bits_per_weight=src_bpw,
                not_covered=['re-encoding to FITQ T3 (its trellis search is not ported to numpy)'], candidates=rows)


def simulate(model_id, check='all', rows=None, root=None, anchor=None, specs_dir=None):
    if check not in ('all', *CHECKS):
        raise ValueError(f'unknown check {check!r}')
    if rows is not None and not 1 <= rows <= 64:
        raise ValueError('--rows must be 1..64')
    sm, spec = load(model_id, root, anchor, specs_dir)
    want = CHECKS if check == 'all' else (check,)
    res, union = {}, None
    if 'codec' in want:
        res['codec'] = check_codec(sm)
    if 'gemv' in want:
        res['gemv'] = check_gemv(sm, rows or 4)
    if 'union' in want or 'formats' in want:
        union = check_union(sm, spec, rows)
    if 'union' in want:
        res['union'] = union
    if 'formats' in want:
        res['formats'] = check_formats(sm, spec, union)
    failed = [k for k, v in res.items() if not v['ok']]
    return dict(ok=not failed, status='FAILED' if failed else 'OK', failed_checks=failed, model_id=model_id,
                spec_id=sm.m['spec_id'], placement=spec['serving_config'].get('placement', spec['serving_config'].get('sharding_layout')),
                samples_verified=True, promotion_authorized=False,
                sample_bytes=sum(len(v) for v in sm.files.values()), not_covered=sm.m['not_covered'], checks=res)
