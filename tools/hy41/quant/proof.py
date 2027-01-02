# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only allocation audit. Execute from the output lane via run.sh."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile

from blocks import compare, require

ROOT = Path('..')
UP = ROOT/'upstream'
TABLE = 'per_layer_token_embd.weight'
EMBED = 'token_embd.weight'
HEAD = 'output.weight'
# Global jobs in hy41_loader.hpp:347-353 and the separate engine table check.
GLOBALS = {HEAD: 'BF16', TABLE: 'IQ4_NL', EMBED: 'Q8_0',
           **{f'output_{s}.weight': 'F32' for s in ('norm', 'hc_fn', 'hc_scale', 'hc_base')}}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, value):
    Path(name).write_text(json.dumps(value, indent=2, sort_keys=True)+'\n')


def contracts():
    traits, shapes, base = {}, {}, GLOBALS.copy()
    for line in Path('layout.txt').read_text().splitlines():
        kind, name, *v = line.split()
        if kind == 'type':
            traits[name] = tuple(map(int, v))
        else:
            base[name] = v[0]
            shapes[name] = (int(v[1]), [tuple(map(int, v[i:i+4])) for i in (2, 6, 10)])
    require(len(base) == 1380, 'native layer specification changed')
    return traits, shapes, base


def installed_evidence(folder):
    files = ['core/'+n+'.hpp' for n in ('ggml_types', 'hy41_layout', 'hy41_loader', 'hy41_step',
             'hy41_ffn', 'hy41_gu_s64_step', 'hy41_prefill_model', 'hy41_draft_engine')]
    files += ['tools/hy41_engine.cpp', 'ops/kernels/vj_hy41_prefill_expert.hip',
              'ops/kernels/vj_hy41_head_screen.hip', 'ops/kernels/vj_hy41_step.hip']
    with tarfile.open(folder/'source.tgz') as archive:
        for path in files:
            require(archive.extractfile('./'+path).read() == (ROOT/'native'/path).read_bytes(),
                    'installed/native source drift: '+path)
    symbols = set()
    modules = {}
    for foldername in ('mod', 'pmod'):
        for f in sorted((folder/foldername).glob('*.hsaco')):
            text = subprocess.check_output(['readelf', '-hWs', f], text=True)
            require('gfx906' in text, 'unexpected architecture '+f.name)
            functions = set(re.findall(r'FUNC\s+GLOBAL\s+\w+\s+\d+\s+(vj_hy41_\w+)', text))
            symbols.update(functions)
            modules[str(f.relative_to(folder))] = dict(sha256=digest(f), functions=sorted(functions))
    save('inventory.json', dict(commit=(folder/'COMMIT').read_text().strip(),
         arm=(folder/'arm.txt').read_text().strip(), modules=modules,
         source={p:digest(ROOT/'native'/p) for p in files}))
    return symbols


def parse(text, base, traits):
    alloc = {}
    for line in text.splitlines():
        if not line or line.startswith('#'):
            continue
        key, value = line.split(': ')
        require(key not in alloc, 'duplicate: '+key)
        require(value in traits, 'unknown GGML type: '+value)
        alloc[key] = value
    require(alloc.keys() == base.keys(), 'tensor set mismatch: '+str(sorted(base.keys() ^ alloc.keys())[:5]))
    return alloc


def expert_bytes(name, fmt, traits, shapes):
    _, width, size, _ = traits[fmt]
    result = []
    for start, cols, rows, mats in shapes[name][1]:
        require(start % width == cols % width == 0, 'unaligned TP cut '+name)
        result.append(cols//width * size * rows * mats)
    return result


def expert_layers(alloc, traits, shapes, symbols):
    layers = []
    for layer in range(1, 42):
        keys = [f'blk.{layer}.ffn_{role}_exps.weight' for role in ('gate', 'up', 'down')]
        fmts = [alloc[k] for k in keys]
        g, u, d = [str(traits[t][0]) for t in fmts]
        gu = g if g == u else g+'_'+u
        decode = [f'gu_s64_{gu}', f'gu_s64_rows_{gu}', f'down_sl_{d}', f'down_rt_{d}']
        prefill = [f'pre_{role}_{t.lower().replace("_", "")}_t{tile}'
                   for t, role in zip(fmts, ('up', 'up', 'down')) for tile in (1, 2, 4, 8)]
        def missing(names):
            return sorted({'vj_hy41_'+s for s in names} - symbols)
        sizes = [expert_bytes(k, t, traits, shapes) for k, t in zip(keys, fmts)]
        layers.append(dict(layer=layer, gate_up_down=fmts, missing_decode=missing(decode),
                           missing_prefill=missing(prefill), raw_bytes_by_rank=list(map(sum, zip(*sizes)))))
    return layers


def role_gap(role):
    if '_exps.' in role:
        return 'fixed layer schedule; inspect expert_layers for missing GU/down variants'
    if role == HEAD:
        return 'BF16 vocab shard, exact screen/refine and draft shared head; rebuild screen + prefill logits'
    if role == EMBED:
        return 'Q8_0 host decode and DFly shared embedding/mask stride 3264, not BF16 6144'
    if role == TABLE:
        return 'separate IQ4_NL type 20, 96-wide host decoder, 54 not 192 bytes; check PLE maps'
    if role.startswith('indexer_compressor'):
        return 'F32 index store/scan input; widen BF16 before upload or change kernels'
    if role in ('attn_gate.weight', 'attn_output.weight'):
        return 'Q8_0 value-row gate/value-column output; need quant-specific TP packing, decode and prefill'
    if role in ('attn_k_b.weight', 'attn_v_b.weight'):
        return 'Q8_0 absorb/values and stripe_values strides; BF16 needs per-head decode and prefill paths'
    if role in ('attn_q_a.weight', 'attn_kv_a_mqa.weight', 'indexer.attn_k.weight'):
        return 'balanced Q8_0 stack offsets and joint GEMM; BF16 needs new stride, pack and kernels'
    if role == 'engram_kv.weight':
        return 'Q8_0 Engram projection (separate from table); replace engram3/Q8s and prefill KV paths'
    return 'Q8_0 projection pack and dispatch; BF16 not wired for this role in decode/prefill'


def audit(p, info, base, traits, shapes, symbols):
    prefix = 'Hy4.1-flash-GSQ-RCO-'+p['quant']
    path = UP/(prefix+'.rco-allocation.txt')
    files = {f['rfilename']:f for f in info['siblings']}
    data = path.read_bytes()
    blob = hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
    require(blob == files['tensor-allocation/'+path.name]['blobId'] and p['revision'] == info['sha'], 'revision or blob drift')
    alloc = parse(data.decode(), base, traits)
    changes = {k:[base[k], t] for k,t in alloc.items() if base[k] != t}
    require(changes == p['changes'] and len(changes) == p['changed'], 'packs.json differs from native contract')
    unsupported = Counter(t for t in alloc.values() if not traits[t][3])
    require(unsupported == p['unsupported'], 'unexpected HY block ABI')
    groups = defaultdict(list)
    for key, (old, new) in changes.items():
        role = re.sub(r'^blk\.\d+\.', '', key)
        heads = shapes[key][0] if role.startswith('attn_') else None
        groups[role, old, new, heads].append(key)
    rows = [dict(role=r, source=a, requested=b, heads=h, count=len(keys), tensors=keys,
                 gap=role_gap(r), hy_block_bytes=traits[b][3]) for (r,a,b,h),keys in sorted(groups.items())]
    layers = expert_layers(alloc, traits, shapes, symbols)
    table_size = files['Hy4.1-flash-Engram-BF16.gguf']['size']
    need = files[prefix+'.gguf']['size'] + table_size
    require(need == p['required_bytes'], 'file size drift')
    result = dict(id=p['id'], quant=p['quant'], revision=info['sha'], allocation_sha256=digest(path),
                  changed=len(changes), unsupported=unsupported, head=alloc[HEAD], embedding=alloc[EMBED],
                  table=alloc[TABLE], table_file_bytes=table_size, required_bytes=need,
                  shortfall_at_snapshot=need-p['free_bytes'], role_changes=rows, expert_layers=layers,
                  raw_expert_bytes_by_rank=list(map(sum, zip(*(l['raw_bytes_by_rank'] for l in layers)))),
                  missing_GU=sum(any('_gu_' in s for s in l['missing_decode']) for l in layers),
                  missing_down=sum(any('_down_' in s for s in l['missing_decode']) for l in layers),
                  missing_prefill_layers=sum(bool(l['missing_prefill']) for l in layers),
                  expert_changes=sum('_exps.' in k for k in changes), status='BLOCKED whole-pack')
    save(p['id']+'.json', result)
    return result, set(alloc.values())


def controls(base, traits, shapes, symbols):
    text = ''.join(f'{k}: {v}\n' for k,v in base.items())
    for bad, why in [(text+text.splitlines()[0], 'duplicate'), (text.replace('BF16','BAD',1), 'unknown'),
                     (text.split('\n',1)[1], 'tensor set mismatch')]:
        try:
            parse(bad, base, traits)
        except ValueError as exc:
            require(why in str(exc), str(exc))
        else:
            raise ValueError('accepted '+why)
    control = expert_layers(base, traits, shapes, symbols)
    for l in control:
        require(not l['missing_decode'] and not l['missing_prefill'], 'stock coverage missing: '+str(l))
    swapped = base.copy()
    a, b = 'blk.1.ffn_gate_exps.weight', 'blk.6.ffn_gate_exps.weight'
    swapped[a], swapped[b] = swapped[b], swapped[a]
    alt = expert_layers(swapped, traits, shapes, symbols)
    def totals(rows):
        return list(map(sum, zip(*(l['raw_bytes_by_rank'] for l in rows))))
    require(totals(control) == totals(alt), 'not equal raw bytes')
    require([l['layer'] for l in alt if l['missing_decode']] == [1,6], 'missed unsupported mixed GU pairs')
    require(traits['IQ3_S'][2] == traits['Q3_K'][2] and traits['Q3_K'][3] == 0, 'equal-size ABI alias')
    save('Q06.json', dict(stock_raw_expert_bytes_by_rank=totals(control), swap=[a,b],
         swapped_raw_expert_bytes_by_rank=totals(alt), rejected=[alt[0],alt[5]],
         status='negative control only: raw payload equality does not prove resident equality or calibration'))


def main(llama, installed):
    traits, shapes, base = contracts()
    symbols = installed_evidence(installed)
    controls(base, traits, shapes, symbols)
    info = json.loads((UP/'ista.json').read_text())
    packs = json.loads((ROOT/'packs.json').read_text())
    require([p['id'] for p in packs] == ['Q01','Q02','Q03','Q04'], 'missing allocation')
    require([p['quant'] for p in packs] == ['IQ2_XXS', 'IQ2_S', 'Q2_K_XL', 'Q3_K_S'], 'allocation order')
    names = set(base.values())
    for p in packs:
        result, types = audit(p, info, base, traits, shapes, symbols)
        names |= types
        print({k:v for k,v in result.items() if k not in ('role_changes','expert_layers')})
    results = compare(llama, traits, names)
    save('Q05.json', dict(native='tools/hy41_engine.cpp:475-476; core/hy41_step.hpp:272',
         scope='96 elements per row assuming native geometry; FP8 E4M3 raw only, no scale metadata assumed',
         table_file_bytes=next(f['size'] for f in info['siblings'] if f['rfilename']=='Hy4.1-flash-Engram-BF16.gguf'),
         controls={'IQ4_NL': 'eight native rows vs GGML and NumPy', 'BF16': '192-byte stride rejected',
                   'F8_E4M3': '96-byte stride rejected; no supplied allocation'},
         status='BLOCKED table substitution: need matching hash metadata, token map, offsets and new host decoder'))
    sources = ['ggml/src/ggml-quants.c','ggml/src/ggml-common.h','ggml/src/ggml.c',
               'ggml/include/ggml.h','gguf-py/gguf/quants.py','gguf-py/gguf/constants.py']
    save('blocks.json', dict(samples=results, source_sha256={s:digest(llama/s) for s in sources},
         reference='gguf-py NumPy vs GGML C from same local tree; separate algorithms, not independent provenance',
         Q05='Native IQ4_NL host decode and Q8_0 embedding checked; BF16 and FP8 table ABIs unsupported',
         scope='Synthetic CPU only; numeric equality required, signed-zero bit differences counted'))
    print(len(results), 'formats;', sum(r['values'] for r in results.values()), 'values;',
          sum(r['bit_differences'] for r in results.values()), 'bit differences')


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
