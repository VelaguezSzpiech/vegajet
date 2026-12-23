#!/usr/bin/env python3
"""Model spec + resident plan for NemoChonk-Nano-95B-A7B TP=3 from the real safetensors headers.
Packed sizes and the sharding are the PROPOSED layout (forecast), not a measured pack."""
import collections, hashlib, json, math, re, struct, sys, glob
from pathlib import Path
SRC, META = Path(sys.argv[1]), Path(sys.argv[2])  # checkpoint folder, folder with params.json
NAME, TP = 'nemochonk_nano_tp3', 3
out = Path(__file__).resolve().parents[1] / 'specs'
tensors, hdr_hash = {}, hashlib.sha256()
for f in sorted(glob.glob(str(SRC / 'consolidated-*.safetensors'))):
    with open(f, 'rb') as h:
        n = struct.unpack('<Q', h.read(8))[0]; raw = h.read(n)
    hdr_hash.update(raw); j = json.loads(raw); j.pop('__metadata__', None); tensors.update(j)
params = json.loads((META / 'params.json').read_text())
idx = json.loads((META / 'consolidated.safetensors.index.json').read_text())['weight_map']
assert set(idx) == set(tensors), 'headers do not match the index'
gdp = {k.split('.')[1] for k in tensors if k.startswith('layers.') and k.endswith('w_decay.weight')}

def classify(k):
    if k.startswith(('vision', 'patch_merger', 'pre_mm')): return 'vision', 'skip', 1
    mtp = k.startswith('mtp')
    if k.endswith(('qscale_weight', 'weight_scale')): return 'scale', 'with-weight', 1
    if '.experts.' in k: return 'routed-expert', 'MXFP4', TP
    if k == 'output.weight': return 'head', 'Q8_DP4A', TP
    if k == 'tok_embeddings.weight': return 'embed', 'BF16', 1
    el = math.prod(tensors[k]['shape'])
    if el < 3072 * 64 or 'norm' in k or 'logit' in k or 'router_biases' in k: return 'norm-scalar', 'verbatim', 1
    if '.gate.' in k or 'routed_expert' in k: return 'router' if '.gate.' in k else 'latent-proj', 'Q8_DP4A', 1
    if mtp: return 'mtp-dense', 'Q8_DP4A', TP if ('shared_experts' in k or '.wo.' in k) else 1
    if 'shared_experts' in k: return 'shared-expert', 'Q8_DP4A', TP
    if '.ffn.ffn.' in k: return 'dense-ffn', 'Q8_DP4A', TP
    if '.attention.' in k: return ('gdp' if k.split('.')[1] in gdp else 'sparse-attn'), 'Q8_DP4A', TP
    return 'other', 'verbatim', 1

def stored(k, fmt):
    t = tensors[k]; size = t['data_offsets'][1] - t['data_offsets'][0]; el = math.prod(t['shape']) if t['shape'] else 1
    if fmt == 'MXFP4': return size + el * 2 // 32        # data bytes + one UE8M0 per 32
    if fmt == 'Q8_DP4A': return el + el // 16
    if fmt in ('skip', 'with-weight'): return 0
    return size

pat = collections.OrderedDict(); role_b = collections.Counter(); shard = repl = 0
for k in sorted(tensors):
    role, fmt, tp = classify(k)
    key = (re.sub(r'\.\d+\.', '.N.', k), tensors[k]['dtype'], tuple(tensors[k]['shape']), role, fmt, tp)
    p = pat.setdefault(key, [0, 0]); b = stored(k, fmt); p[0] += 1; p[1] += b
    role_b[role] += b
    if tp == TP: shard += b
    else: repl += b
m, g, d = params['moe'], params['gdp'], params['dsa']
moe_layers = len({k.split('.')[1] for k in tensors if k.startswith('layers.') and '.experts.' in k})
mixers = len({k.split('.')[1] for k in tensors if k.startswith('layers.') and '.attention.' in k})
expert_bytes = (m['expert_hidden_dim'] * m['expert_latent_dim']) * 2 * 17 // 32
dense_active = sum(b for r, b in role_b.items() if r in ('gdp', 'sparse-attn', 'dense-ffn', 'shared-expert', 'router', 'latent-proj', 'head'))
def step(M):
    u = m['num_experts'] * (1 - (1 - m['num_experts_per_tok'] / m['num_experts']) ** M)
    routed = int(moe_layers * u * expert_bytes)
    return {'m_tokens': M, 'expected_unique_experts_per_layer_avg': round(u, 3), 'routed_active_full_bytes': routed,
            'routed_active_per_gpu_bytes': routed // TP, 'dense_per_gpu_bytes': dense_active // TP,
            'total_active_per_gpu_bytes': (routed + dense_active) // TP,
            'bytes_per_token_per_gpu': (routed + dense_active) // TP // M}
spec = {
  'schema_version': 1, 'spec_type': 'model', 'spec_id': NAME,
  'source_pack': {'kind': 'safetensors-headers', 'path': str(SRC), 'header_sha256': hdr_hash.hexdigest(),
                  'revision': '001e8a39c5a0559a4da5683056bcc5547f0a2a18'},
  'serving_config': {'tp': TP, 'ctx': 131072, 'n_ctx_train': params['max_position_embeddings']},
  'architecture': {'d_model': params['dim'], 'n_layer': mixers, 'n_mixer_gdp': len(gdp), 'n_mixer_sparse_attn': mixers - len(gdp),
     'n_moe_layers': moe_layers, 'n_dense_ffn': 4, 'vocab': params['vocab_size'], 'n_head': params['n_heads'], 'n_head_kv': 1,
     'head_dim': params['head_dim'], 'index_topk': d['topk'], 'gdp_heads': g['n_qk_heads'], 'gdp_qk_dim': g['qk_head_dim'],
     'gdp_v_dim': g['v_head_dim'], 'gdp_conv': g['conv_kernel_size'], 'gdp_householder': g['num_householder'],
     'n_expert_src': m['num_experts'], 'n_expert_used': m['num_experts_per_tok'], 'latent_dim': m['expert_latent_dim'],
     'expert_hidden_dim': m['expert_hidden_dim'], 'mtp_depth': params['mtp']['depth'], 'residual_streams': 3},
  'quantization': {'checkpoint': params['quantization'], 'experts': params['moe']['experts_fake_quant']},
  'patterns': [{'pattern': k[0], 'dtype': k[1], 'shape': list(k[2]), 'role': k[3], 'format': k[4], 'tp_split': k[5],
                'count': v[0], 'bytes_total': v[1], 'drafter': k[0].startswith('mtp'), 'cols': 1,
                'bytes_each': v[1] // v[0]} for k, v in pat.items()],
  'totals': {'total_bytes': sum(role_b.values()), 'total_tensors': len(tensors), 'by_role_bytes': dict(sorted(role_b.items())),
             'backbone_bytes': sum(b for r, b in role_b.items() if r not in ('vision', 'mtp-dense'))},
  'tp_sharding_summary': {'tp': TP, 'pack_sharded_bytes': shard, 'pack_replicated_bytes': repl,
                          'pack_per_gpu_bytes': shard // TP + repl},
  'active_bytes_per_step': {f'M{M}': step(M) for M in (1, 2, 4)} | {f'Prefill_M{M}': step(M) for M in (128, 512)},
  'prune_summary': {}, 'external_tables': [],
}
plan = {'schema_version': 1, 'spec_type': 'resident_plan', 'spec_id': NAME, 'hw_id': '3x_mi50_gfx906',
  'source': 'tools/extract_nemochonk_spec.py', 'source_sha256': hdr_hash.hexdigest(),
  'scope': 'FORECAST weights-only placement from tensor headers; no engine exists, no KV/state/arena measured.',
  'ranks': [{'rank': r, 'used': shard // TP + repl, 'cap': 32427003904, 'rx_capacity': 0, 'reserve': 134217728,
             'outside_bytes': 0} for r in range(TP)]}
for sub, obj in (('models', spec), ('plans', plan)):
    (out / sub / f'{NAME}.json').write_text(json.dumps(obj, indent=1, sort_keys=True) + '\n')
print(json.dumps({'per_gpu_GiB': (shard // TP + repl) / 2**30, 'by_role_GiB': {k: round(v / 2**30, 3) for k, v in role_b.items()},
                  'M1_per_gpu_GB': step(1)['total_active_per_gpu_bytes'] / 1e9, 'patterns': len(pat)}, indent=1))
