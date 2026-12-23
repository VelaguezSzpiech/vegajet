#!/usr/bin/env python3
"""Model + resident-plan spec for Qwen4-35B-A3B (or a sibling) from a tensor table and config.json.

Table (exactly one of):
  --tsv FILE          columns name, dims (GGUF order, 2048x512x256), bytes and dtype or ggml_type_id
  --gguf FILE         reads the header only
  --safetensors DIR   reads the headers only; X.weight_packed + X.weight_scale + ... count as one tensor X.weight
Bytes and formats always come from the table, never from an assumption about the quant. Writes DIR/models/ID.json and
DIR/plans/ID.json under --out. It never seals anything and refuses the sealed specs folder; review the files, copy
them in, then run tools/seal_specs.py.

Placement (an input to the bytes per card, not a measurement): expert, shared-expert and head tensors split on their
hidden/vocab dimension in units of 32; attention query/output/linear-attention tensors by heads; everything else is
replicated; n-gram tables stay in host memory unless --ngram sharded. Unknown names stop the build: add them with
--rules FILE, a JSON list of [regex, role, component, split], split = none|heads|hidden|vocab|host|vision.

--placement replica: every card holds a whole copy and serves its own chats; one step is M rows on ONE card. The registry
needs one rank per card, so the plan lists three equal ranks and tp stays 3 (cards); placement says replica and
*_full_bytes count all three cards. --placement tp3: one model split over three cards.
--layout qwen4_lane: bytes of the deployed images (claude/src/tools/qwen4/q4_load.hpp) instead of the file's blocks.
"""
import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import registry

TP, CAP, RESERVE = 3, 32427003904, 134217728
GGML = {0: 'F32', 1: 'F16', 2: 'Q4_0', 8: 'Q8_0', 30: 'BF16', 39: 'MXFP4', 24: 'I8', 26: 'I32', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K',
        20: 'IQ4_NL'}
RULES = [  # first match wins; names are matched after the layer prefix is removed
    (r'visual\.|^v\.|^mm\.', 'vision', 'vision', 'vision'),
    (r'ffn_(gate|up|down)_exps\.|mlp\.experts\.', 'routed-expert', 'routed-expert', 'hidden'),
    (r'ffn_gate_inp_shexp\.|mlp\.shared_expert_gate\.', 'norm', 'shared-expert-gate', 'none'),
    (r'ffn_(gate|up|down)_shexp\.|mlp\.shared_expert\.', 'shared-expert', 'shared-expert', 'hidden'),
    (r'ffn_gate_inp\.|mlp\.gate\.', 'router', 'router', 'none'),
    (r'ngram|engram|per_layer_token_embd|ple_(token_)?embd', 'embedding', 'ngram-table', 'host'),
    (r'(^|\.)ple_', 'dense', 'ple', 'none'),
    (r'token_embd\.|embed_tokens\.', 'dense', 'embed', 'none'),
    (r'^output\.weight|^lm_head\.', 'dense', 'lm-head', 'vocab'),
    (r'norm', 'norm', 'norm', 'none'),
    (r'(^|[._])hc[._]|hyper', 'dense', 'hyper-connection', 'none'),
    (r'indexer', 'dense', 'indexer', 'none'),
    (r'attn_(k|v)\.|self_attn\.(k|v)_proj\.', 'dense', 'attn-kv', 'none'),
    (r'attn_(q|output|gate|qkv|qkv_gate)\.|self_attn\.|linear_attn\.|ssm_', 'dense', 'attention', 'heads'),
    (r'nextn\.|eh_proj|mtp', 'dense', 'mtp-proj', 'none'),
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def from_tsv(path):
    with open(path, encoding='utf-8') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            kind = r.get('dtype') or GGML.get(int(r['ggml_type_id']), f"ggml{r['ggml_type_id']}")
            yield r['name'], kind, [int(x) for x in r['dims'].split('x')], int(r['bytes'])


def from_gguf(path):
    import sample_weights as sw  # same folder; needs numpy, the other sources do not
    big = sw.GgufSource(_Plain, path)
    for name, (shape, t, _) in big.t.items():
        if t not in sw.GgufSource.TYPES:
            raise ValueError(f'{name}: unknown ggml type {t}')
        _, be, bb = sw.GgufSource.TYPES[t]
        yield name, GGML[t], list(reversed(shape)), math.prod(shape)//be*bb


class _Plain:
    @staticmethod
    def read(path, offset, size):
        with open(path, 'rb') as f:
            f.seek(offset)
            return f.read(size)


def from_safetensors(root):
    groups = collections.OrderedDict()
    for p in sorted(Path(root).glob('*.safetensors')):
        n, = struct.unpack('<Q', _Plain.read(p, 0, 8))
        for name, e in json.loads(_Plain.read(p, 8, n)).items():
            if name != '__metadata__':
                base = re.sub(r'_(packed|scale|zero_point|shape)$', '', name)
                groups.setdefault(base, []).append((name[len(base):], e))
    for base, parts in groups.items():
        size = sum(e['data_offsets'][1] - e['data_offsets'][0] for _, e in parts)
        d = dict(parts)
        main = d.get('_packed') or d.get('') or parts[0][1]
        shape = list(main['shape'])
        kind = main['dtype']
        if '_packed' in d:
            per_scale = math.prod(shape)*{'I32': 8, 'U8': 2}[kind]
            shape[-1] *= {'I32': 8, 'U8': 2}[kind]
            kind = f"packed4-g{per_scale//math.prod(d['_scale']['shape'])}"
        yield base, kind, list(reversed(shape)), size


def split(n, unit):
    """Shares of n over the cards in whole units; the first cards take the remainder."""
    k, r = divmod(math.ceil(n/unit), TP)
    at, out = 0, []
    for i in range(TP):
        take = min((k + (i < r))*unit, n - at)
        out.append(take/n)
        at += take
    return out


def qwen4_lane(name, kind, dims, size):
    """(deployed format, bytes on the card, forced split) as loaded by q4_model.hpp."""
    n = math.prod(dims)
    if 'token_embd' in name:  # both embeddings are looked up on the host
        return kind, size, 'host'
    if re.search(r'ffn_(gate|up|down)_exps\.', name):
        return f'{kind} planes', n//32*{'Q4_K': 20, 'Q5_K': 24, 'Q6_K': 28}[kind], None
    if 'ffn_gate_inp' in name:
        return 'BF16', 2*n, None
    if len(dims) == 1 or 'conv1d' in name:
        return 'F32', 4*n, None
    if name == 'output.weight':
        return 'Q6_K int8 + fp16/16', n//32*36, None
    if re.search(r'^output_hc_down\.|hc_head_down\.', name):
        n += 4*dims[0]  # four zero rows
    return 'Q8 + fp16/32', n//32*34, None


def build(rows, cfg, spec_id, source, extra_rules=(), ngram='host', ctx=131072, placement='tp3', layout='file'):
    c = cfg.get('text_config', cfg)
    n_layer, experts, top_k = c['num_hidden_layers'], c['num_experts'], c['num_experts_per_tok']
    rules = [*map(tuple, extra_rules), *RULES]
    frac = dict(none=[1.0]*TP, host=[0.0]*TP, vision=[0.0]*TP, heads=split(c['num_attention_heads'], 1),
                hidden=split(c['moe_intermediate_size'], 32), shared=split(c['shared_expert_intermediate_size'], 32),
                vocab=split(c['vocab_size'], 32))
    copies = 1
    if placement == 'replica':
        copies, frac = TP, {k: [0.0]*TP if k in ('host', 'vision') else [1.0]*TP for k in frac}
    pats, unknown = collections.OrderedDict(), []
    roles, bb_roles, dr_roles, comps = (collections.defaultdict(lambda: dict(bytes=0, tensors=0)) for _ in range(4))
    used, bb_used, dense = [0]*TP, [0]*TP, [0.0]*TP
    dense_full = sharded = replicated = bb_sharded = bb_repl = host_bytes = vision_bytes = count = 0
    moe_layers, routed, routed_params, formats = collections.Counter(), 0, 0, collections.defaultdict(set)
    host_tables = []
    for name, kind, dims, size in rows:
        file_kind, force = kind, None
        if layout == 'qwen4_lane':
            kind, size, force = qwen4_lane(name, kind, dims, size)
        m = re.search(r'(?:^|\.)(?:blk|layers)\.(\d+)\.(.*)$', name)
        drafter = bool(re.search(r'(^|\.)mtp', name)) or bool(m and name.startswith('blk.') and int(m[1]) >= n_layer)
        local = m[2] if m else re.sub(r'^model\.(language_model\.)?', '', name)
        hit = next((r for r in rules if re.search(r[0], local) or (r[3] == 'vision' and re.search(r[0], name))), None)
        if hit is None:
            unknown.append(name)
            continue
        _, role, comp, how = hit
        how = force or how
        if how == 'host' and ngram == 'sharded':
            f = [1/TP]*TP
        else:
            f = frac['shared' if comp == 'shared-expert' else how]
        count += 1
        pattern = re.sub(r'\.experts\.\d+\.', '.experts.N.', re.sub(r'(blk|layers)\.\d+\.', r'\1.N.', name))
        shard = TP if f[0] < 1 and how not in ('host', 'vision') else 1
        key = (pattern, kind, tuple(dims), role, comp, shard, drafter, how == 'vision', file_kind)
        rec = pats.setdefault(key, [0, 0])
        rec[0] += 1
        rec[1] += size
        formats[role].add(kind)
        if how == 'vision':
            vision_bytes += size
            continue
        if how == 'host' and (ngram == 'host' or comp != 'ngram-table'):
            host_bytes += size
            host_tables.append(dict(name=name, bytes=size, dtype=kind, placement='host'))
            continue
        for table, key2 in ((roles, role), (comps, comp), (dr_roles if drafter else bb_roles, role)):
            table[key2]['bytes'] += size
            table[key2]['tensors'] += 1
        sharded += size*(shard > 1)
        replicated += size*(shard == 1)
        bb_sharded += size*(shard > 1 and not drafter)
        bb_repl += size*(shard == 1 and not drafter)
        for i in range(TP):
            used[i] += round(size*f[i])
            bb_used[i] += 0 if drafter else round(size*f[i])
        if drafter:
            continue
        if role == 'routed-expert':
            moe_layers[int(m[1])] += size
            routed += size
            routed_params += math.prod(dims)
        elif comp not in ('embed', 'ngram-table'):
            dense_full += size
            dense = [a + size*b for a, b in zip(dense, f)]
    if unknown:
        raise ValueError(f'{len(unknown)} unclassified tensors (use --rules): {unknown[:8]}')
    if not moe_layers or any(b % experts for b in moe_layers.values()):
        raise ValueError('routed experts missing, or unequal within a layer')
    n_moe, per_layer = len(moe_layers), [moe_layers[l]//experts for l in sorted(moe_layers)]
    each = round(routed/(n_moe*experts))
    crit = round(max(dense))

    def step(M):
        uniq = experts*(1 - (1 - top_k/experts)**M)
        full = round(uniq*sum(per_layer))
        card = round(full*frac['hidden'][0])
        total = card + crit
        out = dict(m_tokens=M, expected_unique_experts_per_layer_avg=round(uniq, 3), routed_active_full_bytes=full*copies,
                   routed_active_per_gpu_bytes=card, dense_per_gpu_bytes=crit, dense_active_full_bytes=dense_full*copies,
                   total_active_per_gpu_bytes=total, bytes_per_token_per_gpu=total//M,
                   total_active_per_gpu_gb=round(total/1e9, 4), total_active_per_gpu_gib=round(total/2**30, 4))
        for n in {n_moe, 40}:  # offload_model.py reads the _40l name
            out[f'expected_unique_experts_total_{n}l'] = round(uniq*n_moe, 3)
        return out

    gib = lambda b: round(b/2**30, 4)
    total, bb = sum(v['bytes'] for v in roles.values()), sum(v['bytes'] for v in bb_roles.values())
    arch = {k: v for k, v in c.items() if type(v) in (int, float, bool, str) and k not in ('dtype', 'model_type')}
    arch.update(d_model=c['hidden_size'], n_layer=n_layer, n_moe_layers=n_moe, n_expert_src=experts, n_expert_used=top_k,
                n_head=c['num_attention_heads'], n_head_kv=c['num_key_value_heads'], vocab=c['vocab_size'],
                expert_hidden_dim=c['moe_intermediate_size'],
                n_full_attention=c.get('layer_types', []).count('full_attention'))
    spec = dict(
        schema_version=1, spec_type='model', spec_id=spec_id, source_pack=source, architecture=arch,
        serving_config=dict(tp=TP, ctx=ctx, n_ctx_train=c['max_position_embeddings'], sharding_layout='replica_per_card' if placement == 'replica' else '32aligned_tp3',
                            placement=placement, model_copies=copies, rows_per_step_are='per card' if placement == 'replica' else 'per model',
                            weight_layout=layout, status='DRAFT: derived from the tensor table, no measured engine arena',
                            ngram_tables=ngram, rank_fractions=frac),
        quantization={k: sorted(v) for k, v in sorted(formats.items())},
        patterns=[dict(pattern=k[0], src_dtype=k[8], format=k[1], shape=list(k[2]), role=k[3], component=k[4], tp_shard=k[5],
                       drafter=k[6], vision=k[7], rows=math.prod(k[2][1:]) if len(k[2]) > 1 else k[2][0],
                       cols=k[2][0] if len(k[2]) > 1 else 1, count=n, bytes_each=b//n, bytes_total=b)
                  for k, (n, b) in pats.items()],
        totals=dict(total_bytes=total, total_gb=round(total/1e9, 4), total_gib=gib(total), total_tensors=count,
                    backbone_bytes=bb, backbone_gib=gib(bb), drafter_bytes=total - bb, drafter_gib=gib(total - bb),
                    by_role=dict(roles), backbone_by_role=dict(bb_roles), drafter_by_role=dict(dr_roles), by_component=dict(comps),
                    host_table_bytes=host_bytes, vision_bytes_not_resident=vision_bytes),
        tp_sharding_summary=dict(tp=TP, pack_sharded_bytes=sharded, pack_replicated_bytes=replicated,
                                 backbone_sharded_bytes=bb_sharded, backbone_replicated_bytes=bb_repl,
                                 backbone_per_gpu_bytes=max(bb_used), backbone_per_gpu_gib=gib(max(bb_used)),
                                 pack_per_gpu_bytes=max(used), pack_per_gpu_gib=gib(max(used)),
                                 per_rank_weight_bytes_even=used, per_rank_backbone_bytes_even=bb_used),
        active_bytes_per_step={**{f'M{m}': step(m) for m in (1, 2, 3, 4, 8, 16, 32)},
                               **{f'Prefill_M{m}': step(m) for m in (64, 128, 256, 512)}},
        prune_summary=dict(kept_experts_per_layer=[experts]*n_moe, kept_mean_per_layer=float(experts),
                           avg_bytes_per_routed_expert_full=each,
                           bytes_per_routed_expert_full_per_layer=per_layer, routed_bits_per_weight=routed*8/routed_params),
        external_tables=host_tables)
    plan = dict(schema_version=1, spec_type='resident_plan', spec_id=spec_id, hw_id='3x_mi50_gfx906',
                source='tools/build_qwen4_spec.py', source_sha256=source['table_sha256'],
                scope=f'DERIVED weights-only placement ({placement}, {layout} layout) from the tensor table; no measured engine arena, '
                      'chat states not included.',
                ranks=[dict(rank=i, used=used[i], cap=CAP, rx_capacity=0, reserve=RESERVE, outside_bytes=0) for i in range(TP)])
    return spec, plan


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--tsv', type=Path)
    g.add_argument('--gguf', dest='ggufs', type=Path, nargs='+', help='all shards')
    g.add_argument('--safetensors', type=Path)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--spec-id', default='qwen4_35b_a3b_tp3')
    p.add_argument('--rules', type=Path)
    p.add_argument('--ngram', choices=('host', 'sharded'), default='host')
    p.add_argument('--placement', choices=('tp3', 'replica'), default='tp3')
    p.add_argument('--layout', choices=('file', 'qwen4_lane'), default='file')
    p.add_argument('--extra-tensor', action='append', default=[], metavar='NAME:DTYPE:DIMS:BYTES',
                   help='a tensor of another file, e.g. the separate n-gram table')
    p.add_argument('--arena', type=Path, help='JSON with the measured allocation of the engine: bytes, widths, source and what it holds')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.resolve() == registry.default_specs_dir().resolve():
        p.error('--out must not be the sealed specs folder')
    if not registry.SAFE_ID.fullmatch(a.spec_id):
        p.error('unsafe --spec-id')
    rows = list(from_tsv(a.tsv) if a.tsv else [r for p in a.ggufs for r in from_gguf(p)] if a.ggufs else from_safetensors(a.safetensors))
    for e in a.extra_tensor:
        name, kind, dims, size = e.split(':')
        rows.append((name, kind, [int(x) for x in dims.split('x')], int(size)))
    table = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
    source = dict(kind='tsv' if a.tsv else 'gguf' if a.ggufs else 'safetensors', path=str(a.tsv or a.safetensors or ' '.join(map(str, a.ggufs))),
                  table_sha256=table, config_json_sha256=sha(a.config))
    spec, plan = build(rows, json.loads(a.config.read_text()), a.spec_id, source,
                       json.loads(a.rules.read_text()) if a.rules else (), a.ngram,
                       placement=a.placement, layout=a.layout)
    if a.arena:
        arena = json.loads(a.arena.read_text())
        widths = arena.pop('widths')
        plan.update(arena=arena, probed_widths=widths, min_m=widths[0], row_bytes=1, widths_note='widths the engine has run:')
        plan['scope'] = 'Weights DERIVED from the tensor table; arena MEASURED: ' + arena['holds']
    for role, obj in (('models', spec), ('plans', plan)):
        (a.out/role).mkdir(parents=True, exist_ok=True)
        (a.out/role/f'{a.spec_id}.json').write_text(json.dumps(obj, indent=1, sort_keys=True) + '\n')
    m1 = spec['active_bytes_per_step']
    print(json.dumps(dict(spec_id=a.spec_id, total_gb=spec['totals']['total_gb'], tensors=spec['totals']['total_tensors'],
                          per_rank_gib=[round(r['used']/2**30, 3) for r in plan['ranks']],
                          fits=all(r['used'] + RESERVE <= CAP for r in plan['ranks']),
                          bytes_per_step_per_gpu={k: v['total_active_per_gpu_bytes'] for k, v in m1.items()})))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError) as exc:
        print(f'FAIL: {type(exc).__name__}: {exc}', file=sys.stderr)
        sys.exit(1)
