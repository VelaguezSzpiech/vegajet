# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only replacement pack vs. a physically merged miniature checkpoint."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def shard(path, tensors):
    header, data = {}, bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[len(data), len(data) + len(raw)])
        data.extend(raw)
    h = json.dumps(header).encode()
    h += b' ' * (-len(h) % 8)
    path.write_bytes(struct.pack('<Q', len(h)) + h + data)


def payload(out):
    data = (out / 'pack-0000.vjdata').read_bytes()
    tensors = {}
    with (out / 'pack.idx').open('rb') as f:
        magic, version, count, size = struct.unpack('<8sIQQ', f.read(28))
        assert (magic, version, size) == (b'VJIDX001', 1, len(data))
        for _ in range(count):
            name = f.read(struct.unpack('<I', f.read(4))[0]).decode()
            offset, length, *_ = struct.unpack('<4Q4I', f.read(48))
            assert name not in tensors
            tensors[name] = data[offset:offset + length]
        assert not f.read()
    return tensors


def run(root, packer):
    base, overlay, merged = (root / d for d in ('base', 'healed', 'merged'))
    for d in (base, overlay, merged):
        d.mkdir()
    config = dict(model_type='x', hidden_size=64, num_hidden_layers=1, n_routed_experts=3)
    for d in (base, merged):
        (d / 'config.json').write_text(json.dumps(config))
    keep, mtp = root / 'keep.json', root / 'mtp.json'
    for path, ids in ((keep, [2, 0]), (mtp, [1])):
        path.write_text(json.dumps(dict(layers=[dict(layer=0, keep=ids)])))
    triangle = [float(i == j) for i in range(16) for j in range(i + 1)]
    (root / 'layer_00_H.bin').write_bytes(struct.pack('<4s4I', b'VJH1', 0, 64, 16, 1) +
                                         struct.pack('<136f', *triangle) * 4)
    expert = 'layers.0.ffn.experts.{}.w1'
    draft = 'mtp.0.ffn.experts.{}.w1'
    w = expert.format(2) + '.weight'
    sc = expert.format(2) + '.scale'
    trunk = 'layers.0.attn.wq_b.weight'
    plain = 'layers.0.attn.wq_a.weight'
    inv = 'layers.0.attn.wkv.weight'
    untouched = 'layers.0.attn_norm.weight'
    gate = 'layers.0.ffn.gate.weight'
    bf16 = ('BF16', [64, 64], struct.pack('<HH', 0x4000, 0xbf80) * 2048)
    fp8 = ('F8_E4M3', [64, 64], b'\x38\xc0' * 2048)  # 1, -2
    grid = ('F8_E8M0', [2, 2], bytes([126, 127, 128, 129]))
    old = {trunk: ('BF16', [64, 64], bytes(8192)), plain: ('BF16', [64, 64], bytes(8192)),
           inv: ('F8_E4M3', [64, 64], bytes(4096)), inv + '_scale_inv': ('F32', [2, 2], bytes(16)),
           untouched: ('BF16', [64], bytes(range(128))), gate: ('BF16', [3, 64], bytes(384))}
    for name in [expert.format(i) for i in range(3)] + [draft.format(i) for i in range(2)]:
        old[name + '.weight'] = ('I8', [64, 32], b'\x20' * 2048)
        old[name + '.scale'] = ('F8_E8M0', [64, 2], bytes([127]) * 128)
    shard(base / 'a.safetensors', {k: v for k, v in old.items() if k != sc})
    shard(base / 'b.safetensors', {sc: old[sc]})
    before = {p: p.read_bytes() for p in base.iterdir()}
    rows = b''.join(bytes([i]) * 128 for i in range(3))
    updates = {w: fp8, sc: grid, trunk: bf16, plain: bf16, inv: fp8,
               inv + '_scale_inv': ('F32', [2, 2], struct.pack('<4f', 1, 2, 3, 4)),
               gate: ('BF16', [3, 64], rows)}
    shard(overlay / 'a.safetensors', {w: fp8})
    shard(overlay / 'b.safetensors', {k: v for k, v in updates.items() if k != w})
    # A stale index must not hide a second shard or a duplicate key.
    (overlay / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {w: 'a.safetensors'}}))
    shard(merged / 'all.safetensors', {**old, **updates})
    opts = ['--fmt', 'q3', '--q3-refit', 'hybrid', '--no-fwht', '--q3-qronos', root,
            '--trunk-w4', '--q4-refit', '--expert-keep-list', keep, '--mtp-keep-list', mtp, '--threads', '2']
    ov = ['--overlay-dir', overlay]

    def invoke(*args, reject=None):
        r = subprocess.run([packer, *args], text=True, capture_output=True)
        if reject:
            assert r.returncode in (1, 2) and reject in r.stderr, (args, r.stderr)
        else:
            assert r.returncode == 0, (args, r.stderr, r.stdout)

    def pack(src, out, *flags):
        args = [src, *opts, *flags, '--out', out]
        for mode in ([], ['--write-index'], ['--verify-index'], ['--verify-pack', '--stride', '1']):
            invoke(*args, *mode)
        return payload(out)

    out = root / 'pack'
    invoke(base, *opts, *ov, '--plan-only')
    got = pack(base, out, *ov)
    baseline = pack(base, root / 'original')
    expected = pack(merged, root / 'reference')
    # Legacy non-overlay packs omit inverse scales. A replacement must retain its own scale.
    assert got.pop(inv + '_scale_inv') == updates[inv + '_scale_inv'][2]
    assert got == expected
    assert got[plain] == bf16[2] and got[inv] == fp8[2] and got[gate] == rows[256:] + rows[:128]
    assert got[untouched] == old[untouched][2]
    assert got[trunk] != baseline[trunk] and got[expert.format(0) + '.weight'] != baseline[expert.format(0) + '.weight']
    for name in (expert.format(1) + '.weight', draft.format(1) + '.weight', untouched):
        assert got[name] == baseline[name]
    assert draft.format(0) + '.weight' not in got
    assert json.loads((out / 'pack.json').read_text())['overlay'] == dict(
        dir=str(overlay), shards=['a.safetensors', 'b.safetensors'], tensors=len(updates),
        bytes=sum(len(t[2]) for t in updates.values()))
    for mode in ('--verify-index', '--write-index'):
        invoke(base, *opts, '--out', out, mode, reject='provenance')

    def dump(name, want, directory=overlay):
        path = root / 'f32'
        invoke(base, *opts, '--overlay-dir', directory, '--dump-fp32', f'{name}={path}')
        assert path.read_bytes() == want, name

    dump(w, b''.join(struct.pack('<ff', s, -2*s) * 16 for r in range(64)
                     for s in ((.5, 1) if r < 32 else (2, 4))))
    dump(inv, b''.join(struct.pack('<ff', s, -2*s) * 16 for r in range(64)
                       for s in ((1, 2) if r < 32 else (3, 4))))
    dump(trunk, struct.pack('<ff', 2, -1) * 2048)
    dump(plain, struct.pack('<ff', 2, -1) * 2048)
    alt = root / 'alt'
    alt.mkdir()
    path = alt / 'one.safetensors'
    mtp_w = draft.format(1) + '.weight'
    shard(path, {w: bf16, inv: bf16, mtp_w: bf16})
    dump(w, struct.pack('<ff', 2, -1) * 2048, alt)
    retired = pack(base, root / 'retired', '--overlay-dir', alt)
    assert inv + '_scale_inv' not in retired and retired[inv] == bf16[2]
    assert retired[mtp_w] != baseline[mtp_w] and retired[mtp_w] == retired[expert.format(0) + '.weight']

    shard(path, {w: ('I8', [64, 32], b'\x22' * 2048), sc: old[sc]})
    dump(w, struct.pack('<f', 1) * 4096, alt)

    def invalid(tensors, reason):
        shard(path, tensors)
        invoke(base, '--overlay-dir', alt, '--only-prefix', 'mtp.', '--out', root / 'invalid', reject=reason)
        assert not (root / 'invalid').exists()

    invalid({w: ('BF16', [32, 128], bf16[2])}, 'shape mismatch')
    invalid({w: fp8}, 'scale')
    invalid({w: old[w]}, 'scale')
    invalid({w: fp8, sc: old[sc]}, 'stale')
    invalid({w: fp8, sc: ('F8_E8M0', [3, 2], bytes(6))}, 'scale')
    invalid({w: fp8, sc: ('I8', [2, 2], bytes(4))}, 'scale')
    invalid({w: bf16, sc: grid}, 'stale')
    invalid({sc: grid}, 'orphan')
    invalid({inv: fp8}, 'scale')
    invalid({inv: fp8, inv + '_scale_inv': ('F32', [1, 2], bytes(8))}, 'scale shape mismatch')
    invalid({trunk: ('BF16', [64, 64], bytes(4))}, 'byte count')
    invalid({'unknown.weight': bf16}, 'unknown tensor')
    path.unlink()
    invoke(base, '--overlay-dir', alt, '--plan-only', reject='no safetensors shard')
    invoke(base, *ov, *ov, '--plan-only', reject='exactly one')
    shard(overlay / 'dup.safetensors', {plain: bf16})
    invoke(base, *ov, '--plan-only', reject='duplicate tensor')
    assert before == {p: p.read_bytes() for p in base.iterdir()}


def sharing_roundtrip(root, packer):
    src, out = root / 'sharing-src', root / 'sharing-pack'
    src.mkdir()
    config = dict(model_type='x', hidden_size=64, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=1, n_routed_experts=3,
                  compress_ratios=[8, 8], kv_source_layer_ids=[0], index_source_layer_ids=[0])
    (src / 'config.json').write_text(json.dumps(config))
    bf16 = ('BF16', [64, 64], bytes(8192))
    shard(src / 'model.safetensors', {f'layers.{i}.attn.wq_a.weight': bf16 for i in range(2)})
    result = subprocess.run([packer, str(src), '--fmt', 'q3', '--no-fwht', '--out', str(out)],
                            text=True, capture_output=True)
    assert result.returncode == 0, (result.stderr, result.stdout)
    structure = json.loads((out / 'pack.json').read_text())['structure']
    assert structure['kv_source'] == [0, 0] and structure['index_source'] == [0, 0], structure

    cmd = [packer, str(src), '--fmt', 'q3', '--no-fwht']
    manifest, weights = out / 'pack.json', out / 'pack-0000.vjdata'
    original = manifest.read_bytes(), weights.read_bytes()
    # Previously the converter exited zero and emitted empty or *different* structure for
    # these inputs. Check the real CLI and prove a rebuild cannot replace a known-good pack.
    for field, value, reason in (
        ('kv_source_layer_ids', [0.75], 'array of integer'),
        ('kv_source_layer_ids', '0', 'array of integer'),
        ('kv_source_layer_ids', [1], 'no source layer precedes'),
        ('kv_source_layer_ids', [0, 2], 'outside the layer range'),
        ('index_source_layer_ids', [0, '1'], 'array of integer'),
        ('index_source_layer_ids', [2**63], 'array of integer'),
        ('compress_ratios', [8, -1], 'outside uint32 range'),
        ('compress_ratios', [8, 2**32], 'outside uint32 range'),
    ):
        (src / 'config.json').write_text(json.dumps({**config, field: value}))
        dest = root / 'invalid-cache-topology'
        failed = subprocess.run(cmd + ['--out', str(dest)], text=True, capture_output=True)
        assert failed.returncode != 0 and reason in failed.stderr, (field, value, failed.stdout, failed.stderr)
        assert not dest.exists(), 'invalid topology created pack output'
        failed = subprocess.run(cmd + ['--out', str(out), '--rebuild-manifest'], text=True, capture_output=True)
        assert failed.returncode != 0 and reason in failed.stderr, (field, value, failed.stdout, failed.stderr)
        assert (manifest.read_bytes(), weights.read_bytes()) == original

    # 1214-style language-model configuration is nested. Absence of both owner lists is
    # distinct from an invalid declaration: it explicitly records independent caches.
    nested = dict(config)
    del nested['kv_source_layer_ids'], nested['index_source_layer_ids']
    (src / 'config.json').write_text(json.dumps({'model_type': 'x', 'text_config': nested}))
    independent = root / 'nested-independent'
    for mode in ([], ['--rebuild-manifest']):
        result = subprocess.run(cmd + ['--out', str(independent)] + mode, text=True, capture_output=True)
        assert result.returncode == 0, (result.stdout, result.stderr)
        structure = json.loads((independent / 'pack.json').read_text())['structure']
        assert structure['kv_source'] == structure['index_source'] == [] and len(structure['layers']) == 2, structure
    assert (manifest.read_bytes(), weights.read_bytes()) == original

    # Partial conversion without a model descriptor stays legal when it explicitly has
    # no compressed layers; the added safeguard is not a blanket model-shape requirement.
    (src / 'config.json').write_text(json.dumps({'model_type': 'fixture', 'compress_ratios': [0, 0]}))
    partial = subprocess.run(cmd + ['--out', str(root / 'partial-no-cache')], text=True, capture_output=True)
    assert partial.returncode == 0, (partial.stdout, partial.stderr)


def deepseek_1214_topology(root, packer):
    # Official deepseek-ai/DeepSeek-V4.1-Flash-1214 config, revision
    # 1589ebaad349c28fa53ee02584ff0b48c1728522. Only topology is real; payloads are miniature.
    # The extra three ratio entries are MTP, not global trunk layers. KV and index owners diverge.
    src, out = root / '1214-src', root / '1214-pack'
    src.mkdir()
    kv = [2, 8, 14, 20]
    idx = [2, 8, 14, 20, 24, 28, 32, 36]
    ratios = [0] * 2 + [2] * 18 + [1] * 20 + [0] * 3
    c = dict(model_type='deepseek_v41_text', hidden_size=64, num_hidden_layers=40,
             n_routed_experts=3, num_attention_heads=64, o_groups=8, compress_ratios=ratios,
             kv_source_layer_ids=kv, index_source_layer_ids=idx)
    (src / 'config.json').write_text(json.dumps({'model_type': 'deepseek_v41', 'text_config': c}))
    bf16 = ('BF16', [64, 64], bytes(8192))
    names = ([f'model.layers.{i}.attn.wq_a.weight' for i in range(40)] +
             [f'mtp.{i}.attn.wq_a.weight' for i in range(3)])
    shard(src / 'model.safetensors', {name: bf16 for name in names})
    cmd = [packer, str(src), '--fmt', 'q3', '--no-fwht', '--out', str(out)]
    run = subprocess.run(cmd, text=True, capture_output=True)
    assert run.returncode == 0, (run.stdout, run.stderr)
    snapshot = (out / 'pack-0000.vjdata').read_bytes()

    def expected(owners):
        return [max((s for s in owners if s <= layer), default=-1) for layer in range(40)]

    for rebuild in (False, True):
        if rebuild:
            run = subprocess.run(cmd + ['--rebuild-manifest'], text=True, capture_output=True)
            assert run.returncode == 0, (run.stdout, run.stderr)
        structure = json.loads((out / 'pack.json').read_text())['structure']
        assert len(structure['layers']) == 40
        assert [x[3] for x in structure['layers']] == ratios[:40]
        assert structure['kv_source'] == expected(kv) and structure['index_source'] == expected(idx)
        assert (out / 'pack-0000.vjdata').read_bytes() == snapshot


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp), sys.argv[1])
        sharing_roundtrip(Path(tmp), sys.argv[1])
        deepseek_1214_topology(Path(tmp), sys.argv[1])
    print('test_vj_fp8_pack_overlay: ok')
