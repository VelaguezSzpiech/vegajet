#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Write tiny real GGUF files and test CPU CLI against independent NumPy logits.

No third-party GGUF package and no C++ imports. GGUF source layout follows
llama.cpp conversion/llama.py, conversion/gpt_oss.py and src/models/openai-moe.cpp:
Llama Q/K adjacent pairs, reversed ne[], split expert MXFP4 blocks, GPT-OSS
attn_post_norm and attn_sinks.weight names. Files exist only in the build tree.
"""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
try:
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name != 'numpy':
        raise
    print('SKIP: NumPy is required for independent reference fixtures')
    raise SystemExit(77)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from ir_ref_gen import reference, LEVELS  # independent HF NumPy equations


def string(s):
    b = s.encode('utf-8')
    return struct.pack('<Q', len(b)) + b


def value(v):
    if isinstance(v, bool):
        return 7, struct.pack('<?', v)
    if isinstance(v, int):
        return 4, struct.pack('<I', v)
    if isinstance(v, float):
        return 6, struct.pack('<f', v)
    if isinstance(v, str):
        return 8, string(v)
    if isinstance(v, list) and v:
        kind = value(v[0])[0]
        assert all(value(x)[0] == kind for x in v)
        return 9, struct.pack('<IQ', kind, len(v)) + b''.join(value(x)[1] for x in v)
    raise ValueError(f'unsupported metadata value: {v!r}')


def write(path, kvs, tensors, version=3, offsets=None):
    header = bytearray(b'GGUF' + struct.pack('<IQQ', version, len(tensors), len(kvs)))
    for key, v in kvs:
        kind, payload = value(v)
        header.extend(string(key) + struct.pack('<I', kind) + payload)
    payload = bytearray()
    for name, kind, shape, raw in tensors:
        offset = (offsets or {}).get(name, len(payload))
        header.extend(string(name) + struct.pack('<I', len(shape)))
        header.extend(struct.pack('<' + 'Q'*len(shape), *reversed(shape)))
        header.extend(struct.pack('<IQ', kind, offset))
        payload.extend(raw)
        payload.extend(b'\0' * (-len(payload) % 32))
    header.extend(b'\0' * (-len(header) % 32))
    path.write_bytes(header + payload)


def fixture(root, name):
    d = root / name
    c = json.loads((d / 'config.json').read_text())
    data = (d / 'weights.bin').read_bytes()
    tensors, weights, off = [], {}, 0
    for line in (d / 'model.txt').read_text().splitlines()[3:]:
        parts = line.split()
        role, kind, rank = parts[0], int(parts[1]), int(parts[2])
        shape, count = tuple(map(int, parts[3:3+rank])), int(parts[-1])
        raw = data[off:off+count]
        off += count
        tensors.append((role, kind, shape, raw))
        if kind == 0:
            decoded = np.frombuffer(raw, '<f4')
        else:
            assert kind == 39
            blocks = np.frombuffer(raw, np.uint8).reshape(-1, 17)
            codes = np.concatenate((blocks[:, 1:] & 15, blocks[:, 1:] >> 4), axis=1)
            decoded = LEVELS[codes] * np.exp2(blocks[:, :1].astype(np.float32) - 127)
        weights[role] = decoded.reshape(shape)
    assert off == len(data)
    return c, tensors, weights


def metadata(c, scaling=None):
    arch = {'mixtral': 'llama', 'qwen3_moe': 'qwen3moe', 'gpt_oss': 'gpt-oss'}.get(c['model_type'], c['model_type'])
    fields = {'embedding_length': c['hidden_size'], 'block_count': c['num_hidden_layers'],
              'attention.head_count': c['num_attention_heads'], 'attention.head_count_kv': c['num_key_value_heads'],
              'attention.key_length': c['head_dim'], 'attention.value_length': c['head_dim'],
              'rope.dimension_count': c['head_dim'], 'rope.freq_base': c['rope_theta'],
              'attention.layer_norm_rms_epsilon': c['rms_norm_eps'],
              'feed_forward_length': c['intermediate_size'], 'vocab_size': c['vocab_size'], 'context_length': 1024}
    if c['num_local_experts']:
        fields.update({'expert_count': c['num_local_experts'], 'expert_used_count': c['num_experts_per_tok'],
                       'expert_feed_forward_length': c['intermediate_size'], 'expert_weights_norm': c['norm_topk_prob']})
    if c['sliding_window']:
        fields['attention.sliding_window'] = c['sliding_window']
    if scaling:
        aliases = {'beta_fast': 'yarn_beta_fast', 'beta_slow': 'yarn_beta_slow',
                   'attention_factor': 'yarn_attn_factor', 'truncate': 'yarn_truncate'}
        for k, v in scaling.items():
            if k != 'name':
                fields['rope.scaling.' + aliases.get(k, k)] = v
    return [('general.architecture', arch), ('general.alignment', 32), ('general.file_type', 0),
            ('tokenizer.ggml.tokens', [f't{i}' for i in range(c['vocab_size'])])] + [(arch+'.'+k, v) for k, v in fields.items()]


def source_layout(c, tensors):
    out = []
    for role, kind, shape, raw in tensors:
        if c['model_type'] in ('llama', 'mixtral') and any('.attn_'+q+'.' in role for q in ('q', 'k')):
            assert kind == 0
            heads = c['num_attention_heads'] if '.attn_q.' in role else c['num_key_value_heads']
            a = np.frombuffer(raw, '<f4').reshape((heads, 2, c['head_dim']//2) + shape[1:])
            raw = a.swapaxes(1, 2).copy().tobytes()
        if c['model_type'] == 'gpt_oss':
            role = role.replace('.ffn_norm.', '.attn_post_norm.')
            if role.endswith('.attn_sinks'):
                role += '.weight'
        out.append((role, kind, shape, raw))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runner', type=Path, required=True)
    ap.add_argument('--fixtures', type=Path, required=True)
    ap.add_argument('--work', type=Path, required=True)
    args = ap.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    good = bad = 0
    errors = []
    with tempfile.TemporaryDirectory(prefix='vj205-gguf-', dir=args.work) as td:
        td = Path(td)
        model, output, golden = td/'model.GGUF', td/'output.bin', td/'golden.bin'
        tok = np.fromfile(args.fixtures/'dense/tokens.bin', '<u4')
        pos = np.fromfile(args.fixtures/'dense/positions.bin', '<u4')

        def run(label, kvs, ts, expected, positions=pos, tokens=tok, version=3):
            nonlocal good
            write(model, kvs, ts, version)
            np.asarray(expected, '<f4').tofile(golden)
            output.unlink(missing_ok=True)
            cmd = [str(args.runner), '--model', str(model), '--tokens', ','.join(map(str, tokens)),
                   '--positions', ','.join(map(str, positions)), '--output', str(output), '--expect', str(golden)]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if p.returncode:
                raise AssertionError(f'{label}: {p.stdout}\n{p.stderr}')
            actual = np.fromfile(output, '<f4')
            want = np.asarray(expected).reshape(-1)
            assert actual.shape == want.shape and np.isfinite(actual).all()
            error = float(np.max(np.abs(actual-want)))
            assert error <= 1e-4, (label, error)
            errors.append(error)
            print(f'PASS GGUF {label} full-logit max_abs={error:.9g}', flush=True)
            good += 1

        for name in ('dense', 'qwen', 'qwen3moe', 'mixtral', 'gptoss'):
            c, ts, w = fixture(args.fixtures, name)
            kvs = metadata(c)
            ts = source_layout(c, ts)
            want = np.fromfile(args.fixtures/name/'logits.bin', '<f4')
            run(name, kvs, ts, want, version=2 if name=='qwen' else 3)
            run(name+'_M1', kvs, ts, reference(c, w, tok[:1], pos[:1]), tokens=tok[:1], positions=pos[:1])
            if name == 'qwen3moe':
                # Real converter default selected-expert normalization is true.
                kvs = [(k,v) for k,v in kvs if not k.endswith('.expert_weights_norm')]
                want = np.fromfile(args.fixtures/name/'logits_renorm.bin', '<f4')
                run(name+'_default_renorm', kvs, ts, want)
            if name == 'gptoss':
                fused = {x[0]: x for x in ts}
                for i in range(c['num_hidden_layers']):
                    for suffix in ('weight', 'bias'):
                        gate, up = f'blk.{i}.ffn_gate_exps.{suffix}', f'blk.{i}.ffn_up_exps.{suffix}'
                        g, u = fused.pop(gate), fused.pop(up)
                        # Quantized rows stay packed; no lossy roundtrip.
                        rowsize = len(g[3]) // (g[2][0]*g[2][1])
                        a = np.frombuffer(g[3], np.uint8).reshape(g[2][0],g[2][1],rowsize)
                        b = np.frombuffer(u[3], np.uint8).reshape(g[2][0],g[2][1],rowsize)
                        raw = np.stack((a,b),axis=2).tobytes()
                        shape = (g[2][0],2*g[2][1])+g[2][2:]
                        role = gate.replace('ffn_gate_exps','ffn_gate_up_exps')
                        fused[role] = (role,g[1],shape,raw)
                run('gptoss_fused_MXFP4', metadata(c), list(fused.values()), want)
                kvs = metadata(c) + [('gpt-oss.attention.sliding_window_pattern', [True,False])]
                run('gptoss_explicit_schedule', kvs, ts, want)
                run('gptoss_integer_schedule',metadata(c)+[('gpt-oss.attention.sliding_window_pattern',2)],ts,want)
                clamped = reference(dict(c,swiglu_limit=.5),w,tok,pos)
                assert np.max(np.abs(clamped.reshape(-1)-want))>1e-4
                run('gptoss_clamp',metadata(c)+[('gpt-oss.swiglu_clamp',.5)],ts,clamped)
                scaling = next(x for x in json.loads((args.fixtures/'rope/config.json').read_text()) if x['name']=='yarn')
                high_pos = np.fromfile(args.fixtures/'rope/yarn_positions.bin','<u4')
                scaled = reference(dict(c,rope_scaling=scaling),w,tok,high_pos)
                run('gptoss_yarn',metadata(c,scaling),ts,scaled,positions=high_pos)

        c, ts, w = fixture(args.fixtures, 'dense')
        ts = source_layout(c, ts)
        # Decode per-tensor types, not general.file_type. Recompute the oracle
        # from independently rounded weights (not from the adapter's output).
        for kind in (1, 30, 8):
            mixed, rounded = [], dict(w)
            for role, old_kind, shape, raw in ts:
                if role != 'token_embd.weight':
                    mixed.append((role,old_kind,shape,raw))
                    continue
                a = w[role]
                if kind == 1:
                    half = a.astype('<f2')
                    payload, decoded = half.tobytes(), half.astype(np.float32)
                elif kind == 30:
                    bits = a.view(np.uint32)
                    hi = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype('<u2')
                    payload = hi.tobytes()
                    decoded = (hi.astype(np.uint32) << 16).view(np.float32)
                else:
                    scale = np.float16(.125)
                    q = np.clip(np.rint(a / scale),-127,127).astype(np.int8).reshape(-1,32)
                    payload = b''.join(struct.pack('<e',float(scale))+row.tobytes() for row in q)
                    decoded = (q.astype(np.float32)*scale).reshape(shape)
                rounded[role] = decoded
                mixed.append((role,kind,shape,payload))
            run(f'mixed_type_{kind}',metadata(c),mixed,reference(c,rounded,tok,pos))
        tied = dict(w)
        tied['output.weight'] = w['token_embd.weight']
        tied_c = dict(c, tie_word_embeddings=True)
        run('tied_embeddings',metadata(c),[x for x in ts if x[0]!='output.weight'],reference(tied_c,tied,tok,pos))
        for s in json.loads((args.fixtures/'rope/config.json').read_text()):
            positions = np.fromfile(args.fixtures/'rope'/(s['name']+'_positions.bin'), '<u4')
            want = np.fromfile(args.fixtures/'rope'/(s['name']+'.bin'), '<f4')
            run(s['name'], metadata(c,s), ts, want, positions=positions)
            if s['name']=='longrope':
                kvs = [(k,v) for k,v in metadata(c,s) if not k.endswith(('.short_factor','.long_factor'))]
                extra = [(f'rope_factors_{key}.weight',0,(len(s[key+'_factor']),),np.array(s[key+'_factor'],'<f4').tobytes()) for key in ('short','long')]
                run('longrope_factor_tensors',kvs,ts+extra,want,positions=positions)
            if s['name']=='llama3':
                # Standard converter bakes frequency multipliers into a tensor.
                inv = 1 / c['rope_theta'] ** (np.arange(0,c['head_dim'],2)/c['head_dim'])
                wavelength = 2*np.pi/inv
                smooth = np.clip((s['original_context_length']/wavelength-s['low_freq_factor'])/(s['high_freq_factor']-s['low_freq_factor']),0,1)
                factors = np.asarray(1/(1/s['factor']*(1-smooth)+smooth),'<f4')
                run('llama3_precomputed',metadata(c),ts+[('rope_freqs.weight',0,factors.shape,factors.tobytes())],want,positions=positions)

        # All mutations are real files and errors must be diagnostic, nonzero and
        # must not leave a success output behind. No WILL_FAIL-only false positives.
        base = metadata(c)
        def reject(label, kvs=base, tensors=ts, expected='', extra=(), mutate=None, tokens='1,2', offsets=None, stdout=''):
            nonlocal bad
            write(model,kvs,tensors,offsets=offsets)
            if mutate:
                mutate(model)
            output.unlink(missing_ok=True)
            p = subprocess.run([str(args.runner),'--model',str(model),'--tokens',tokens,'--output',str(output),*extra],capture_output=True,text=True,timeout=30)
            assert p.returncode!=0 and expected in p.stderr and stdout in p.stdout and not output.exists(), (label,p.stdout,p.stderr)
            bad += 1
            print(f'PASS reject {label}: {p.stderr.strip()}',flush=True)

        def changed(k,v):
            return [(key, v if key==k else val) for key,val in base]
        reject('architecture',changed('general.architecture','phi3'),expected='unsupported architecture')
        reject('missing_metadata',[(k,v) for k,v in base if k!='llama.block_count'],expected='missing llama.block_count')
        reject('string_geometry',changed('llama.block_count','2'),expected='U32 integer')
        reject('zero_geometry',changed('llama.embedding_length',0),expected='hidden/head count')
        reject('excessive_layers',changed('llama.block_count',1000000),expected='layer count')
        reject('unknown_semantics',base+[('llama.attention.logit_softcap',5.)],expected='unsupported architecture metadata')
        reject('duplicate_metadata',base+[('llama.block_count',2)],expected='duplicate')
        reject('split_file',base+[('split.count',2)],expected='multi-file')
        reject('partial_rope',changed('llama.rope.dimension_count',4),expected='partial rotary')
        reject('unknown_scaling',base+[('llama.rope.scaling.type','dynamic')],expected='unsupported RoPE scaling')
        reject('invalid_yarn',base+[('llama.rope.scaling.type','yarn'),('llama.rope.scaling.factor',4.)],expected='rope yarn parameters')
        reject('unknown_role',tensors=ts+[('mystery.weight',0,(1,),struct.pack('<f',1.))],expected='unconsumed/unsupported')
        reject('missing_weight',tensors=ts[1:],expected='missing tensor')
        reject('wrong_axes',tensors=[(n,t,tuple(reversed(shape)) if n=='blk.0.attn_k.weight' else shape,raw) for n,t,shape,raw in ts],expected='permutation shape')
        reject('byte_budget',extra=('--max-total-bytes','32'),expected='byte limit')
        reject('tensor_budget',extra=('--max-tensor-bytes','32'),expected='byte limit')
        reject('duplicate_tensor',tensors=ts+[ts[0]],expected='duplicate tensor')
        reject('overlap',offsets={ts[1][0]:0},expected='overlapping tensor')
        reject('unaligned',offsets={ts[0][0]:1},expected='unaligned tensor')
        reject('tokenizer_type',changed('tokenizer.ggml.tokens',list(range(c['vocab_size']))),expected='vocabulary count')
        reject('invalid_alignment',changed('general.alignment','32'),expected='alignment must be integer')
        reject('nonfinite_weight',tensors=[(n,t,shape,struct.pack('<f',float('nan'))+raw[4:]) if n=='token_embd.weight' else (n,t,shape,raw) for n,t,shape,raw in ts],expected='invalid tensor binding: decoded source')
        reject('bad_magic',mutate=lambda p:p.write_bytes(b'NOPE'+p.read_bytes()[4:]),expected='magic')
        reject('truncated_file',mutate=lambda p:p.write_bytes(p.read_bytes()[:-32]),expected='extends past end of file')
        reject('invalid_token',tokens='999',expected='token out of range')
        reject('duplicate_option',extra=('--tokens','1'),expected='duplicate option')
        reject('invalid_number',extra=('--positions','-1,2'),expected='invalid unsigned')
        reject('position_count',extra=('--positions','0'),expected='length mismatch')
        reject('gpu',extra=('--backend','gpu'),expected='only CPU')
        reject('unknown_option',extra=('--typo','x'),expected='unknown option')
        np.zeros((2,c['vocab_size']),'<f4').tofile(golden)
        reject('wrong_golden',extra=('--expect',str(golden)),stdout='FAIL independent full-logit')
        reject('empty_tokens',tokens='',stdout='vj_ir_run --model')
        gc, gt, _ = fixture(args.fixtures,'gptoss')
        gt = source_layout(gc,gt)
        poisoned = [(n,t,shape,bytes([255])+raw[1:]) if t==39 else (n,t,shape,raw) for n,t,shape,raw in gt]
        reject('reserved_MXFP4',metadata(gc),poisoned,expected='reserved E8M0')
        print(f'PASS GGUF CPU parity: {good} cases; {bad} rejection cases; worst max_abs={max(errors):.9g}')


if __name__ == '__main__':
    main()
