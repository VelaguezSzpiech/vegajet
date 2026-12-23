"""CPU-only exact shard overlay. Clone on write where possible, else stream untouched ranges."""
import argparse
import errno
import fcntl
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from ds41_decoder_v2 import (DEFAULT, HEAD_ROWS, INDEX, LAYERS, FP8, UE, Policy, Source,
                             factor_shapes, finite, fold, require, requant, schema, targets)

WIDTH = {'F8_E4M3': 1, 'F8_E8M0': 1, 'BF16': 2, 'F32': 4, 'I8': 1}
DTYPE = {torch.bfloat16: 'BF16', torch.float32: 'F32', FP8: 'F8_E4M3', UE: 'F8_E8M0'}
CHUNK = 8 << 20
FICLONE = 0x40049409  # Linux ioctl


def selected(policy):
    out = policy.outputs()
    for i in LAYERS:
        out.update({f'layers.{i}.{n}': k for n,k in targets(i, policy).items()})
    return out


def verify(src, policy=Policy()):
    groups = {}
    for key, file in src.index.items():
        groups.setdefault(file, set()).add(key)
    layout = {}
    for file, names in groups.items():
        path = src.path/file
        with path.open('rb') as f:
            size = int.from_bytes(f.read(8), 'little')
            require(0 < size <= 100_000_000, 'invalid header length')
            header = json.loads(f.read(size))
        header.pop('__metadata__', None)
        require(header.keys() == names, 'index disagreement: '+file)
        cursor = 0
        for name, info in sorted(header.items(), key=lambda p: p[1]['data_offsets']):
            lo, hi = info['data_offsets']
            shape = tuple(info['shape'])
            require(all(type(n) is int and n >= 0 for n in shape) and lo == cursor
                    and hi-lo == WIDTH[info['dtype']]*math.prod(shape), 'invalid layout: '+name)
            layout[name] = (info['dtype'], shape, 8+size+lo, hi-lo)
            cursor = hi
        require(path.stat().st_size == 8+size+cursor, 'invalid payload size: '+file)
    c = src.c
    require(layout['norm.weight'][:2] == ('BF16',(c.hidden_size,)) and
            layout['head.weight'][:2] == ('BF16',(c.vocab_size,c.hidden_size)), 'head storage')
    for i in LAYERS:
        shapes, modes = schema(c,i), targets(i,policy)
        if policy.gate_bias:
            shapes['ffn.gate.bias'] = (c.n_routed_experts,)
        for name, shape in shapes.items():
            key = f'layers.{i}.{name}'
            dtype, actual = layout[key][:2]
            require(shape == actual, key+' shape')
            if modes.get(name) == 'AB':
                require(dtype == 'F8_E4M3' and not any(n%32 for n in shape) and
                        layout[key[:-6]+'scale'][:2] == ('F8_E8M0', tuple(n//32 for n in shape)), key+' scale/dtype')
            elif name in modes:
                expected = 'F32' if name in ('ffn.gate.bias','attn.attn_sink') else 'BF16'
                require(dtype == expected, key+' dtype')
    return layout


def load_adapter(src, path):
    with safe_open(path, framework='pt', device='cpu') as f:
        meta = f.metadata() or {}
        require(meta.get('format') == 'ds41-ste-v2', 'not a v2 adapter')
        policy = Policy(**json.loads(meta['policy']))
        layout = verify(src, policy)
        expected = {}
        for key, kinds in selected(policy).items():
            rank = policy.head_rank if key == 'head.weight' else policy.rank
            for kind, size in factor_shapes(layout[key][1], kinds, rank).items():
                expected[key+'.'+kind] = size
        require(set(f.keys()) == expected.keys(), 'missing or forbidden adapter keys')
    state = load_file(path, device='cpu')
    for key, t in state.items():
        require(t.dtype == torch.float32 and t.shape == expected[key], key+' adapter mismatch')
        for chunk in t.split(HEAD_ROWS):
            finite(chunk)
    return policy, layout, state


def ranges(size, modified):
    start = 0
    for _, _, offset, length in sorted(modified, key=lambda x:x[2]):
        if start < offset:
            yield start, offset-start
        start = offset+length
    if start < size:
        yield start, size-start


def stream(path, spans, dst=None):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for start, n in spans:
            f.seek(start)
            if dst is not None:
                dst.seek(start)
            while n:
                data = f.read(min(CHUNK,n))
                require(data, 'short read')
                digest.update(data)
                if dst is not None:
                    require(dst.write(data) == len(data), 'short copy')
                n -= len(data)
    return digest.digest()


def stage_file(path, dest, modified, mode):
    with dest.open('xb') as dst:
        if mode != 'stream':
            try:
                with path.open('rb') as source:
                    fcntl.ioctl(dst, FICLONE, source.fileno())
                # Kernel-provided exact COW clone; no scan of unrelated experts.
                return None
            except OSError as e:
                if mode == 'reflink' or e.errno not in (errno.EXDEV, errno.ENOTTY, errno.EOPNOTSUPP,
                                                        errno.EINVAL, errno.ENOSYS):
                    raise
        size = path.stat().st_size
        dst.truncate(size)
        spans = list(ranges(size,modified))
        return spans, stream(path, spans, dst)


def patch(path, info, tensor, row=0):
    dtype, shape, start, size = info
    require(not path.is_symlink() and path.stat().st_nlink == 1, 'unsafe patch path')
    require(DTYPE[tensor.dtype] == dtype and tuple(tensor.shape[1:]) == shape[1:]
            and 0 <= row < row+len(tensor) <= shape[0], 'patch bounds')
    start += row*(size//shape[0])
    data = memoryview(tensor.contiguous().view(torch.uint8).numpy()).cast('B')
    with path.open('r+b') as f:
        f.seek(start)
        require(f.write(data) == len(data), 'short patch')
        f.seek(start)
        for pos in range(0,len(data),CHUNK):
            piece = data[pos:pos+CHUNK]
            require(f.read(len(piece)) == piece, 'patch readback mismatch')


def merge(base, adapter, destination, mode='auto'):
    src = Source(base)
    dest = Path(destination).absolute()
    require(mode in ('auto', 'reflink', 'stream'), 'unknown mode')
    require(not dest.is_symlink() and not dest.exists() and not dest.resolve().is_relative_to(src.path),
            'overlay must be a NEW path outside base')
    policy, layout, state = load_adapter(src, adapter)
    keys = selected(policy)
    modified = {}
    for key in list(keys) + [k[:-6]+'scale' for k in keys if layout[k][0] == 'F8_E4M3']:
        modified.setdefault(src.index[key], []).append(layout[key])
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix='.overlay-') as tmp:
        stage = Path(tmp)
        copied = {}
        for file in sorted(set(src.index.values())):
            if file not in modified:
                (stage/file).symlink_to(src.path/file)
                continue
            result = stage_file(src.path/file, stage/file, modified[file], mode)
            if result is not None:
                copied[file] = result
        for file in (INDEX, 'config.json'):
            shutil.copyfile(src.path/file, stage/file)

        for key, kinds in keys.items():
            w = src.weight(key)
            step = HEAD_ROWS if key == 'head.weight' else len(w)
            for row in range(0,len(w),step):
                sl = slice(row,row+step)
                factors = {k: state[key+'.'+k][slice(None) if k == 'A' else sl] for k in kinds}
                value = finite(fold(w[sl], policy.alpha, **factors))
                if layout[key][0] == 'F8_E4M3':
                    value, scale = requant(value)
                    skey = key[:-6]+'scale'
                    patch(stage/src.index[skey],layout[skey],scale)
                elif layout[key][0] == 'BF16':
                    value = finite(value.bfloat16())
                patch(stage/src.index[key],layout[key],value,row)
        for file, (spans, digest) in copied.items():
            require(stream(stage/file, spans) == digest, 'untouched payload mismatch: '+file)
        new = Source(stage)
        require(new.index == src.index and verify(new,policy) == layout, 'layout changed')
        stage.rename(dest)
    return {'reflink': sorted(modified.keys()-copied.keys()), 'stream': sorted(copied),
            'patched_bytes': sum(t[3] for seq in modified.values() for t in seq)}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base', default=DEFAULT, type=Path)
    ap.add_argument('--adapter', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--mode', choices=('auto','reflink','stream'), default='auto')
    args = ap.parse_args()
    print(json.dumps(merge(args.base, args.adapter, args.out, args.mode)))
