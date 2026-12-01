#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Independent, offline NumPy inference fixtures; no C++ implementation imports.

Semantics: HF Llama, Qwen2, Qwen3Moe, Mixtral and GptOss modeling modules.
Upstream references (reviewed 2026-11): transformers/src/transformers/models/
{llama,qwen2,qwen3_moe,mixtral,gpt_oss}/modeling_*.py.
GPT-OSS uses explicitly configured default RoPE, NOT its production YaRN default.
GGML MXFP4 serialization: exponent followed by 16 low/high-half nibble pairs;
E2M1 * 2**(E8M0-127). Scale 255 is reserved and never generated.
These are synthetic random weights, not redistributed pretrained weights.
"""
import argparse
import json
from pathlib import Path
try:
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name != 'numpy':
        raise
    print('SKIP: NumPy is required for independent reference fixtures')
    raise SystemExit(77)

F32 = np.float32
LEVELS = np.array([0, .5, 1, 1.5, 2, 3, 4, 6,
                   -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=F32)


def softmax(x):
    p = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return p / np.sum(p, axis=-1, keepdims=True)


def rms(x, weight, eps):
    return x * (1 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + F32(eps))) * weight


def rotary(x, positions, theta, scaling=None):
    dim = x.shape[-1]
    inv = F32(1) / F32(theta) ** (np.arange(0, dim, 2, dtype=F32) / F32(dim))
    # Independent vectorized HF v4.57.1 rope init equations (no C++ imports).
    amplitude = 1.
    if scaling:
        s = scaling
        kind, factor, original = s['type'], s['factor'], s['original_context_length']
        if kind == 'linear':
            inv /= factor
        elif kind == 'yarn':
            bounds = dim * np.log(original / (np.array([s['beta_fast'], s['beta_slow']]) * 2*np.pi)) / (2*np.log(theta))
            if s['truncate']:
                bounds = np.array([np.floor(bounds[0]), np.ceil(bounds[1])])
            low, high = max(bounds[0], 0), min(bounds[1], dim-1)
            if low == high:
                high += .001
            ramp = np.clip((np.arange(dim//2, dtype=F32)-low)/(high-low), 0, 1)
            inv = inv/factor*ramp + inv*(1-ramp)
            def mscale(m):
                return 1 if factor <= 1 else 1 + .1*m*np.log(factor)
            amplitude = s['attention_factor'] or (mscale(s['mscale'])/mscale(s['mscale_all_dim'])
                         if s['mscale'] and s['mscale_all_dim'] else mscale(1))
        elif kind == 'llama3':
            wavelength = 2*np.pi/inv
            smooth = (original/wavelength-s['low_freq_factor'])/(s['high_freq_factor']-s['low_freq_factor'])
            inv = np.where(wavelength > original/s['low_freq_factor'], inv/factor,
                           np.where(wavelength < original/s['high_freq_factor'], inv,
                                    (1-smooth)*inv/factor+smooth*inv))
        elif kind == 'longrope':
            ext = s['long_factor'] if int(positions.max())+1 > original else s['short_factor']
            inv /= np.asarray(ext, dtype=F32)
            amplitude = s['attention_factor'] or np.sqrt(1+np.log(factor)/np.log(original))
    angle = positions.astype(F32)[:, None, None] * inv[None, None, :]
    lo, hi = np.split(x, 2, axis=-1)
    cosine, sine = np.cos(angle)*F32(amplitude), np.sin(angle)*F32(amplitude)
    return np.concatenate((lo * cosine - hi * sine,
                           hi * cosine + lo * sine), axis=-1)


def mxfp4_roundtrip(weight, rng):
    # Sample source-quant weights directly, rather than silently requantizing F32.
    codes = rng.integers(0, 16, (weight.size // 32, 32), dtype=np.uint8)
    exponent = rng.integers(120, 123, codes.shape[0], dtype=np.uint8)
    packed = np.concatenate((exponent[:, None], codes[:, :16] | (codes[:, 16:] << 4)), axis=1)
    decoded = LEVELS[codes] * np.exp2(exponent.astype(F32)[:, None] - F32(127))
    return decoded.reshape(weight.shape), packed.tobytes()


def reference(c, w, tokens, positions, removed=None):
    h, kh, d = c['num_attention_heads'], c['num_key_value_heads'], c['head_dim']
    x = w['token_embd.weight'][tokens].copy()
    seq = len(tokens)
    for layer in range(c['num_hidden_layers']):
        p = f'blk.{layer}.'
        z = rms(x, w[p + 'attn_norm.weight'], c['rms_norm_eps'])
        def project(name):
            v = z @ w[p + name + '.weight'].T
            if p + name + '.bias' in w:
                v += w[p + name + '.bias']
            return v
        q = project('attn_q').reshape(seq, h, d)
        k = project('attn_k').reshape(seq, kh, d)
        v = project('attn_v').reshape(seq, kh, d)
        if c['qk_norm']:
            q = rms(q, w[p + 'attn_q_norm.weight'], c['rms_norm_eps'])
            k = rms(k, w[p + 'attn_k_norm.weight'], c['rms_norm_eps'])
        q = rotary(q, positions, c['rope_theta'], c['rope_scaling'])
        k = rotary(k, positions, c['rope_theta'], c['rope_scaling'])
        # HF repeat_kv repeats each KV head, not the entire head table.
        k, v = np.repeat(k, h // kh, axis=1), np.repeat(v, h // kh, axis=1)
        scores = np.einsum('thd,shd->hts', q, k) * F32(d ** -.5)
        mask = np.arange(seq)[None, :] <= np.arange(seq)[:, None]
        if c['layer_types'][layer] == 'sliding_attention':
            mask &= np.arange(seq)[None, :] > np.arange(seq)[:, None] - c['sliding_window']
        scores = np.where(mask[None, :, :], scores, -np.inf)
        if c['model_type'] == 'gpt_oss':
            sink = np.broadcast_to(w[p + 'attn_sinks'][:, None, None], (h, seq, 1))
            prob = softmax(np.concatenate((scores, sink), axis=-1))[..., :-1]
        else:
            prob = softmax(scores)
        context = np.einsum('hts,shd->thd', prob, v).reshape(seq, h * d)
        att = context @ w[p + 'attn_output.weight'].T
        if p + 'attn_output.bias' in w:
            att += w[p + 'attn_output.bias']
        x = x + att
        z = rms(x, w[p + 'ffn_norm.weight'], c['rms_norm_eps'])
        if c['num_local_experts'] == 0:
            gate, up = z @ w[p + 'ffn_gate.weight'].T, z @ w[p + 'ffn_up.weight'].T
            ff = (gate / (1 + np.exp(-gate)) * up) @ w[p + 'ffn_down.weight'].T
        else:
            router = z @ w[p + 'ffn_gate_inp.weight'].T
            if p + 'ffn_gate_inp.bias' in w:
                router += w[p + 'ffn_gate_inp.bias']
            # Independent mask oracle: retain original expert indices and set
            # removed logits to -inf before BOTH normalization and selection.
            if removed:
                router[:, removed.get(layer, [])] = -np.inf
            # Stable tie policy is explicit in the fixture ABI (ascending expert ID).
            ids = np.argsort(-router, axis=-1, kind='stable')[:, :c['num_experts_per_tok']]
            if c['model_type'] == 'gpt_oss':
                probs = softmax(np.take_along_axis(router, ids, axis=-1))
            else:
                probs = np.take_along_axis(softmax(router), ids, axis=-1)
                if c['norm_topk_prob']:
                    probs /= probs.sum(axis=-1, keepdims=True)
            ff = np.zeros_like(z)
            for expert in range(c['num_local_experts']):
                rows, slots = np.where(ids == expert)
                gate = z[rows] @ w[p + 'ffn_gate_exps.weight'][expert].T
                up = z[rows] @ w[p + 'ffn_up_exps.weight'][expert].T
                if c['model_type'] == 'gpt_oss':
                    gate += w[p + 'ffn_gate_exps.bias'][expert]
                    up += w[p + 'ffn_up_exps.bias'][expert]
                    gate = np.minimum(gate, F32(c['swiglu_limit']))
                    up = np.clip(up, -F32(c['swiglu_limit']), F32(c['swiglu_limit']))
                    act = gate / (1 + np.exp(-F32(c['swiglu_alpha']) * gate)) * (up + 1)
                else:
                    act = gate / (1 + np.exp(-gate)) * up
                out = act @ w[p + 'ffn_down_exps.weight'][expert].T
                if c['model_type'] == 'gpt_oss':
                    out += w[p + 'ffn_down_exps.bias'][expert]
                ff[rows] += out * probs[rows, slots, None]
        x = x + ff
    return rms(x, w['output_norm.weight'], c['rms_norm_eps']) @ w.get('output.weight', w['token_embd.weight']).T


def generate(root, name, seed):
    rng = np.random.default_rng(seed)
    moe = name in ('qwen3moe', 'mixtral', 'gptoss')
    oss = name == 'gptoss'
    c = dict(model_type={'dense': 'llama', 'qwen': 'qwen2', 'qwen3moe': 'qwen3_moe',
                         'mixtral': 'mixtral', 'gptoss': 'gpt_oss'}[name],
             hidden_size=32, intermediate_size=64, num_hidden_layers=2,
             num_attention_heads=4, num_key_value_heads=2, head_dim=8, vocab_size=128,
             num_local_experts=4 if moe else 0, num_experts_per_tok=2 if moe else 0,
             norm_topk_prob=name != 'qwen3moe', rms_norm_eps=1e-5,
             rope_theta=150000.0 if oss else 10000.0,
             rope_scaling=None, qk_norm=name == 'qwen3moe', attention_bias=name in ('qwen', 'gptoss'),
             tie_word_embeddings=name == 'dense', sliding_window=4 if oss else 0,
             layer_types=['sliding_attention', 'full_attention'] if oss else ['full_attention'] * 2,
             swiglu_alpha=1.702, swiglu_limit=7.0)
    w, disk = {}, {}
    def add(key, shape, norm=False, quant=False, bias=False):
        value = (rng.normal(1, .05, shape) if norm else rng.normal(0, .025 if bias else .09, shape)).astype(F32)
        if quant:
            value, payload = mxfp4_roundtrip(value, rng)
            disk[key] = (39, payload)
        else:
            disk[key] = (0, value.astype('<f4').tobytes())
        w[key] = value
    add('token_embd.weight', (128, 32))
    add('output_norm.weight', (32,), norm=True)
    if not c['tie_word_embeddings']:
        add('output.weight', (128, 32))
    for i in range(2):
        p = f'blk.{i}.'
        for role in ('attn_norm', 'ffn_norm'):
            add(p + role + '.weight', (32,), norm=True)
        for role, size in (('attn_q', 32), ('attn_k', 16), ('attn_v', 16), ('attn_output', 32)):
            add(p + role + '.weight', (size, 32))
            if c['attention_bias'] and (oss or role != 'attn_output'):
                add(p + role + '.bias', (size,), bias=True)
        if c['qk_norm']:
            add(p + 'attn_q_norm.weight', (8,), norm=True)
            add(p + 'attn_k_norm.weight', (8,), norm=True)
        if oss:
            add(p + 'attn_sinks', (4,), bias=True)
        if moe:
            add(p + 'ffn_gate_inp.weight', (4, 32))
            if oss:
                add(p + 'ffn_gate_inp.bias', (4,), bias=True)
            for role in ('ffn_gate_exps', 'ffn_up_exps', 'ffn_down_exps'):
                shape = (4, 32, 64) if role == 'ffn_down_exps' else (4, 64, 32)
                add(p + role + '.weight', shape, quant=oss)
                if oss:
                    add(p + role + '.bias', (4, shape[1]), bias=True)
        else:
            for role in ('ffn_gate', 'ffn_up', 'ffn_down'):
                add(p + role + '.weight', (32, 64) if role == 'ffn_down' else (64, 32))
    # Length > window is essential: a short fixture would not test window masking.
    tokens = np.array([1, 17, 3, 92, 4, 11, 6], dtype='<u4')
    positions = np.arange(len(tokens), dtype='<u4') + 3
    logits = reference(c, w, tokens, positions).astype('<f4')
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'config.json').write_text(json.dumps(c, indent=2) + '\n')
    # Simple self-describing transport for C++ (not an alternative reference).
    cfg = [c[k] for k in ('hidden_size', 'intermediate_size', 'num_hidden_layers', 'num_attention_heads',
                         'num_key_value_heads', 'head_dim', 'vocab_size', 'num_local_experts',
                         'num_experts_per_tok', 'rms_norm_eps', 'rope_theta', 'norm_topk_prob',
                         'qk_norm', 'attention_bias', 'tie_word_embeddings', 'sliding_window')]
    header = 'VJIR_REF 1 ' + c['model_type'] + ' ' + ' '.join(str(int(v)) if isinstance(v, bool) else str(v) for v in cfg)
    lines = [header, str(len(tokens)), str(len(w))]
    payload = bytearray()
    for key in sorted(w):
        kind, data = disk[key]
        lines.append(' '.join(map(str, [key, kind, len(w[key].shape), *w[key].shape, len(data)])))
        payload.extend(data)
    (directory / 'model.txt').write_text('\n'.join(lines) + '\n')
    (directory / 'weights.bin').write_bytes(payload)
    tokens.tofile(directory / 'tokens.bin')
    positions.tofile(directory / 'positions.bin')
    logits.tofile(directory / 'logits.bin')
    if moe:
        removed = {0: [1], 1: [0, 3]}
        masked = reference(c, w, tokens, positions, removed).astype('<f4')
        if np.max(np.abs(masked - logits)) <= 1e-4:
            raise ValueError('cut fixture fails to distinguish removed experts')
        masked.tofile(directory / 'logits_cut.bin')
        if name == 'qwen3moe':
            reference(dict(c, norm_topk_prob=True), w, tokens, positions, removed).astype('<f4').tofile(
                directory / 'logits_cut_renorm.bin')
    if name == 'dense':
        # Reuse source weights; only store additional tiny full-logit goldens.
        out = root / 'rope'
        out.mkdir(parents=True, exist_ok=True)
        cases = []
        for kind in ('none', 'linear', 'yarn', 'llama3', 'longrope'):
            s = dict(type=kind, factor=4., original_context_length=128,
                     beta_fast=4., beta_slow=.25, attention_factor=0., mscale=0., mscale_all_dim=0.,
                     low_freq_factor=1., high_freq_factor=4., short_factor=[1., 1.1, 1.2, 1.3],
                     long_factor=[2., 3., 4., 5.], truncate=True)
            cases.append((kind, s, np.array([129, 150, 180, 210, 310, 400, 500], dtype='<u4')))
        for name2, updates in [('yarn_mscale', dict(mscale=1.5, mscale_all_dim=.7)),
                               ('yarn_attention', dict(attention_factor=1.3, truncate=False)),
                               ('yarn_equal', dict(beta_fast=1., beta_slow=1.))]:
            cases.append((name2, dict(cases[2][1], **updates), cases[2][2]))
        for last in (127, 128):
            cases.append((f'longrope_boundary_{last}', cases[4][1],
                          np.array([1, 5, 17, 40, 60, 90, last], dtype='<u4')))
        manifest = []
        for label, scaling, pos in cases:
            reference(dict(c, rope_scaling=scaling), w, tokens, pos).astype('<f4').tofile(out / (label+'.bin'))
            pos.tofile(out / (label+'_positions.bin'))
            manifest.append(dict(name=label, **scaling))
        (out / 'config.json').write_text(json.dumps(manifest, indent=2)+'\n')
    if name == 'qwen3moe':
        normalized = dict(c, norm_topk_prob=True)
        reference(normalized, w, tokens, positions).astype('<f4').tofile(directory / 'logits_renorm.bin')


def compare_fixture(path, expected):
    actual_bytes, expected_bytes = path.read_bytes(), expected.read_bytes()
    # Inputs and transport remain byte-exact. Only computed F32 logits may
    # differ across NumPy/BLAS implementations (Ubuntu uses reference BLAS).
    logits = (path.name.startswith('logits') or
              (path.parent.name == 'rope' and path.suffix == '.bin'
               and not path.name.endswith('_positions.bin')))
    if logits and len(actual_bytes) == len(expected_bytes) and len(actual_bytes) % 4 == 0:
        actual = np.frombuffer(actual_bytes, dtype='<f4')
        golden = np.frombuffer(expected_bytes, dtype='<f4')
        if (np.isfinite(actual).all() and np.isfinite(golden).all() and
                np.allclose(actual, golden, rtol=2e-6, atol=2e-6)):
            return
    if not logits and actual_bytes == expected_bytes:
        return
    raise ValueError(f'fixture differs: {expected}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('tests/fixtures/ir_ref'))
    parser.add_argument('--check', action='store_true', help='regenerate privately and compare committed fixtures')
    args = parser.parse_args()
    import tempfile
    with tempfile.TemporaryDirectory(prefix='vj205-ref-') as scratch:
        output = Path(scratch) if args.check else args.output
        for i, name in enumerate(('dense', 'qwen', 'qwen3moe', 'mixtral', 'gptoss')):
            generate(output, name, 205 + i)
        files = [p for p in output.rglob('*') if p.is_file()]
        total = sum(p.stat().st_size for p in files)
        if total >= 1_000_000:
            raise ValueError(f'fixtures too large: {total}')
        if args.check:
            # Repeated generation on one platform must still be byte-exact.
            # The numeric allowance below applies only to cross-platform goldens.
            with tempfile.TemporaryDirectory(prefix='vj205-repeat-') as repeat:
                for i, name in enumerate(('dense', 'qwen', 'qwen3moe', 'mixtral', 'gptoss')):
                    generate(Path(repeat), name, 205 + i)
                for path in files:
                    if path.read_bytes() != (Path(repeat) / path.relative_to(output)).read_bytes():
                        raise ValueError(f'nondeterministic generation: {path.name}')
            generated = {p.relative_to(output) for p in files}
            committed = {p.relative_to(args.output) for p in args.output.rglob('*') if p.is_file()}
            if generated != committed:
                raise ValueError(f'fixture file set differs: {generated ^ committed}')
            for path in files:
                expected = args.output / path.relative_to(output)
                compare_fixture(path, expected)
        action = 'reproduced' if args.check else 'generated'
        print(f'PASS {action} 5 independent NumPy references; {total} bytes < 1000000')


if __name__ == '__main__':
    main()
