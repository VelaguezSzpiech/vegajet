#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Compile the pinned Nano R5d rsLoRA into a separate native Q8_0 overlay (CPU/NumPy only)."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile

import numpy as np

from m5n_gguf import GGUF

REV = '2d11876658a7c3ebc3d30ccf3e12d7b66c662c13'
PINS = {'adapter_model.safetensors': 'b5c48829f90e85743700ea4ac3ef678355935dca20f6565669281e5466f10d9b',
        'adapter_config.json': '5e5426289961a054c904f03081b94683ac964f3b597118b16168f11f9d94b2a7',
        'export_manifest.json': 'bb98ab91c84ed9924a8b7583616caafe14549613f083d8feece5131983212a00'}
BASE_SHA = 'a350a65a5acf517b4cc999f956be6dec166e7642bdacb0c6abbf4dfd2e675193'
BASE_BYTES = 55182847168
HEADER_BYTES = 19248416
HEADER_SHA = 'da71d6b4833bb4b6115941b59236223d4f3844a328c4b046350e7d04fb879b62'
TARGET_SHA = 'ff681271314112ac71971c9d2fdf256d9eac90e2c43608949840a9dc924d3b09'
ARCH = 'vegajet.nano.r5d-q8-v1'
# Basalt's EXPORTED places are numbered by mixer block (as in GGUF). Its
# SOURCE NeMo names include other sublayers; never index the GGUF by source_a.
NAMES = {'ffn.shared_w1': 'ffn_up_shexp', 'ffn.shared_w2': 'ffn_down_shexp',
         'ffn.routed_expert_down_proj': 'ffn_latent_down', 'ffn.routed_expert_up_proj': 'ffn_latent_up',
         'ffn.w2': 'ffn_down', 'self_attn.q_proj': 'attn_q', 'self_attn.v_proj': 'attn_v',
         'self_attn.o_proj': 'attn_output'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pinned(path, nmax):
    require(path.is_file() and 0 < path.stat().st_size <= nmax, f'invalid {path.name} size')
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == PINS[path.name], 'unexpected revision/content: ' + path.name)
    return data


def load_adapter(directory):
    cfg = json.loads(pinned(directory / 'adapter_config.json', 65536))
    exp = json.loads(pinned(directory / 'export_manifest.json', 1 << 20))
    raw = pinned(directory / 'adapter_model.safetensors', 8 << 20)
    require(cfg['use_rslora'] is True and not cfg['fan_in_fan_out'], 'unsupported scale/layout')
    size, = struct.unpack_from('<Q', raw)
    hdr = json.loads(raw[8:8+size]); hdr.pop('__metadata__', None)
    data = memoryview(raw)[8+size:]
    result = {}
    for row in exp['mappings']:
        mod = row['exported_module']
        _, bi, suffix = mod.split('.', 2)
        name = f'blk.{int(bi)}.{NAMES[suffix]}.weight'
        require(name not in result and row['transposed'] is False, 'duplicate target or unsupported transpose')
        rank = cfg['rank_pattern'].get(mod, cfg['r']); alpha = cfg['alpha_pattern'].get(mod, cfg['lora_alpha'])
        require((rank, alpha) == (row['rank'], row['alpha']), 'config/manifest disagree')
        pair = []
        for side in ('A', 'B'):
            info = hdr.pop(f'base_model.model.{mod}.lora_{side}.weight')
            lo, hi = info['data_offsets']; sh = info['shape']
            require(info['dtype'] == 'BF16' and len(sh) == 2 and hi-lo == math.prod(sh)*2 and
                    0 <= lo < hi <= len(data), 'bad factor descriptor')
            w = (np.frombuffer(data[lo:hi], '<u2').astype('<u4') << 16).view('<f4').reshape(sh)
            require(np.isfinite(w).all(), 'non-finite trained factor')
            pair.append(w)
        a, b = pair
        require(a.shape[0] == b.shape[1] == rank, 'rank mismatch')
        result[name] = (a, b, alpha / math.sqrt(rank))
    require(len(result) == 29 and not hdr, 'incomplete adapter')
    return result


def dequant(raw):
    d = raw[:, :2].copy().view('<f2').astype(np.float32)
    return raw[:, 2:].view(np.int8).astype(np.float32) * d


def fold_q8(raw, delta):
    """Least-error of base-preserving, original-grid, and refit-grid Q8_0.

    Never requantize unchanged blocks gratuitously. The returned statistics
    measure the *increment*, not total weight cosine (which hides erased LoRA).
    """
    base = dequant(raw); target = base + delta.reshape(-1, 32)
    require(np.isfinite(target).all(), 'non-finite merge')
    best = raw.copy(); best_err = np.square(target - base).sum(axis=1)
    scales = raw[:, :2].copy().view('<f2').astype(np.float32)
    for s in (scales, np.max(np.abs(target), axis=1, keepdims=True) / 127.0):
        half = s.astype('<f2'); h = half.astype(np.float32)
        q = np.clip(np.rint(target / np.where(h != 0, h, 1)), -127, 127).astype(np.int8)
        # If codes do not change, a least-squares scale can still express a
        # small learned delta. Use the best rounded half scale for these codes.
        qf = q.astype(np.float32)
        denom = (qf*qf).sum(axis=1, keepdims=True)
        refit = ((qf * target).sum(axis=1, keepdims=True) / np.maximum(1, denom)).astype('<f2')
        for choice in (half, refit):
            err = np.square(target - qf * choice.astype(np.float32)).sum(axis=1)
            use = err < best_err
            best[use, :2] = choice.view('u1').reshape(-1, 2)[use]
            best[use, 2:] = q.view('u1')[use]; best_err[use] = err[use]
    fitted = dequant(best) - base
    ideal = delta.reshape(-1, 32)
    stats = np.asarray([np.sum(x, dtype=np.float64) for x in
                        (ideal*ideal, fitted*fitted, ideal*fitted, (fitted-ideal)**2)])
    return best, stats


def fit_rows(raw, delta, basis, mode):
    """Improve agreement on the input subspace that the trained factors read.

    This is lossy. Keep the best candidate per row subject to a bound on
    ordinary squared reconstruction error (at most 4x nearest = 2x RMS).
    It may add noise orthogonal to the learned directions. Report both.
    """
    best, _ = fold_q8(raw, delta)
    base = dequant(raw).reshape(delta.shape)
    target = base + delta
    err = target - dequant(best).reshape(delta.shape)
    projected = err @ basis
    limit = 4 * (err * err).sum(axis=1)
    best_score = (projected * projected).sum(axis=1)
    if mode == 'subspace':
        bias = np.zeros_like(delta)
        best = best.reshape(len(delta), -1, 34)
        for _ in range(7):
            bias += projected @ basis.T
            proposed, _ = fold_q8(raw, delta + bias)
            err = target - dequant(proposed).reshape(delta.shape)
            projected = err @ basis
            score = (projected * projected).sum(axis=1)
            use = (score < best_score) & ((err * err).sum(axis=1) <= limit)
            best[use] = proposed.reshape(len(delta), -1, 34)[use]
            best_score[use] = score[use]
        best = best.reshape(-1, 34)
    learned = dequant(best).reshape(delta.shape) - base
    signal_in_basis = delta @ basis
    values = (delta*delta, learned*learned, delta*learned, (learned-delta)**2,
              best_score, signal_in_basis*signal_in_basis)
    return best, np.array([np.sum(v, dtype=np.float64) for v in values])


def string(s):
    raw = s.encode('utf-8'); return struct.pack('<Q', len(raw)) + raw


def gguf_header(meta, shapes):
    buf = bytearray(struct.pack('<4sIQQ', b'GGUF', 3, len(shapes), len(meta)))
    for key, value in meta.items():
        buf.extend(string(key) + struct.pack('<I', 8) + string(value))
    offset = 0
    for name, (rows, cols) in shapes.items():
        buf.extend(string(name) + struct.pack('<IQQIQ', 2, cols, rows, 8, offset))
        size = rows * cols // 32 * 34
        require(size % 32 == 0, 'unaligned target size')
        offset += size
    buf.extend(bytes(-len(buf) % 32))
    return buf


def verify_header(base_file):
    require(base_file.stat().st_size == BASE_BYTES, 'wrong base GGUF size')
    with base_file.open('rb') as f:
        require(hashlib.sha256(f.read(HEADER_BYTES)).hexdigest() == HEADER_SHA, 'wrong base GGUF header')


def compile_overlay(base_file, directory, output, scale, mode='subspace', rows_per_chunk=32):
    require(mode in ('subspace', 'nearest'), 'unsupported Q8 fitting mode')
    require(scale in (0.85, 1.0), 'supported scales: 0.85 and 1.0')
    require(not output.exists() and not output.is_symlink(), 'refusing to overwrite an existing overlay')
    verify_header(base_file)
    adapter = load_adapter(directory)
    g = GGUF(base_file); require(g.meta.get('general.architecture') == 'nemochonk', 'wrong GGUF architecture')
    shapes = {}; offsets = {}
    for n in sorted(adapter):
        a, b, _ = adapter[n]; shape = (b.shape[0], a.shape[1]); desc = g.tensors.get(n)
        require(desc and desc[:2] == (shape, 8) and shape[1] % 32 == 0, 'wrong Q8_0 target: ' + n)
        shapes[n], offsets[n] = shape, desc[2]
    original, folded = hashlib.sha256(), hashlib.sha256()
    meta = {'general.architecture': ARCH, 'nano.base': BASE_SHA, 'nano.adapter': PINS['adapter_model.safetensors'],
            'nano.scale': str(scale), 'nano.fold': mode, 'nano.source_targets': TARGET_SHA, 'nano.folded_targets': '0'*64}
    sites = {}; total = np.zeros(6)
    # Write a temporary sibling; publish only a completely checked output and
    # refuse to replace a concurrently created file. No base writes / duplicate 55 GB pack.
    with tempfile.NamedTemporaryFile(dir=output.parent) as tmp, base_file.open('rb') as src:
        tmp.write(gguf_header(meta, shapes))
        for n, (rows, cols) in shapes.items():
            a, b, mul = adapter[n]; src.seek(offsets[n]); sums = np.zeros(6)
            basis, _ = np.linalg.qr(a.T)
            for i in range(0, rows, rows_per_chunk):
                k = min(rows_per_chunk, rows-i)
                data = src.read(k*cols//32*34); require(len(data) == k*cols//32*34, 'short base read')
                original.update(data)
                delta = (b[i:i+k] @ a) * np.float32(scale * mul)
                enc, stat = fit_rows(np.frombuffer(data, np.uint8).reshape(-1,34), delta, basis, mode)
                out = enc.tobytes(); folded.update(out); tmp.write(out); sums += stat
            total += sums; sites[n] = signal(sums)
        require(original.hexdigest() == TARGET_SHA, 'base projection fingerprint does not match pinned Nano GGUF')
        meta['nano.folded_targets'] = folded.hexdigest(); tmp.seek(0);tmp.write(gguf_header(meta, shapes))
        tmp.flush(); os.fsync(tmp.fileno()); os.link(tmp.name, output)
    return {'format': ARCH, 'revision': REV, 'scale': scale, 'fold': mode, 'sites': sites, 'total': signal(total),
            'folded_sha256': folded.hexdigest(), 'source_targets_sha256': original.hexdigest(),
            'nano_r5d': f'{scale}:{mode}:{folded.hexdigest()}', 'overlay_bytes': output.stat().st_size}


def signal(s):
    ideal, actual, dot, sqerr, proj_err, proj_signal = s
    return {'delta_cosine': float(dot / math.sqrt(ideal*actual)) if ideal*actual else None,
            'delta_relative_rmse': float(math.sqrt(sqerr / ideal)) if ideal else None,
            'retained_projection': float(dot / ideal) if ideal else None,
            'adapter_subspace_relative_rmse': float(math.sqrt(proj_err / proj_signal)) if proj_signal else None}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', required=True, type=Path); p.add_argument('--adapter-dir', required=True, type=Path)
    p.add_argument('--output', type=Path, required=True, help='new .vjoverlay (place outside base model directory)')
    p.add_argument('--scale', type=float, choices=(0.85,1.0), default=0.85)
    p.add_argument('--fold', choices=('subspace', 'nearest'), default='subspace', help='also retain the adapter input subspace or minimize weight error only')
    a = p.parse_args()
    if a.output.suffix != '.vjoverlay': p.error('use .vjoverlay, never a base .gguf filename')
    try: result = compile_overlay(a.base, a.adapter_dir, a.output, a.scale, a.fold)
    except (OSError, ValueError, KeyError) as e: p.exit(1, f'{p.prog}: {e}\n')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
