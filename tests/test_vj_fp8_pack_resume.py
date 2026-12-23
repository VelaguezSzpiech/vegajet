# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only FITQ t3/32: stop inside a worker batch and compare with the ordinary writer."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from test_vj_fp8_pack_overlay import payload, shard


def run(root, packer):
    src, ref, out = (root / name for name in ('src', 'ref', 'resumed'))
    src.mkdir()
    (src / 'config.json').write_text(json.dumps(dict(model_type='x', hidden_size=128,
                                                     num_hidden_layers=1, n_routed_experts=3)))
    keep = root / 'keep.json'
    keep.write_text(json.dumps(dict(layers=[dict(layer=0, keep=[2, 0])])))
    weights, scales = {}, {}
    for expert in range(3):
        for proj in (1, 2, 3):
            name = f'layers.0.ffn.experts.{expert}.w{proj}'
            codes = bytes((i * 13 + proj + 7 * expert) % 256 for i in range(256)) * 32
            weights[name + '.weight'] = ('I8', [128, 64], codes)
            scales[name + '.scale'] = ('F8_E8M0', [128, 4], bytes([122, 123, 124, 125]) * 128)
    weights['layers.0.ffn.gate.weight'] = ('BF16', [3, 128], bytes(range(256)) * 3)
    weights['norm.weight'] = ('BF16', [128], bytes(range(256)))
    shard(src / 'a.safetensors', weights)
    shard(src / 'b.safetensors', scales)
    triangle = [float(i == j) for i in range(16) for j in range(i + 1)]
    (root / 'layer_00_H.bin').write_bytes(struct.pack('<4s4I', b'VJH1', 0, 128, 16, 1) +
                                         struct.pack('<136f', *triangle) * 8)

    def invoke(dest, *args, reject=None):
        cmd = [packer, src, '--out', dest, '--fmt', 'fitq_t3', '--expert-keep-list', keep,
               '--q3-qronos', root, '--threads', '1', *args]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if 'AVX2 and F16C required' in p.stderr or 'requires x86-64 AVX2/F16C' in p.stderr:
            sys.exit(77)
        if reject:
            assert p.returncode in (1, 2) and reject in p.stderr, (args, p.stderr)
        else:
            assert p.returncode == 0, (args, p.stderr, p.stdout)
        return p.stdout

    invoke(ref)
    invoke(ref, '--write-index')
    invoke(ref, '--verify-index')
    tensors = list(payload(ref).items())
    assert len(tensors) == 8 and len(tensors[0][1]) == 6400  # one 128x128 FITQ image
    data, state = out / 'pack-0000.vjdata', out / 'pack.resume'
    # The soft budget guarantees one job even if already expired during setup. No sleep or
    # throughput assumptions: one thread, one claimed slot out of the four in its batch.
    budget = ['--max-seconds', '0.000000001']
    invoke(out, '--max-seconds', 'nan', reject='positive')
    invoke(out, '--resume', '--write-index', reject='pack write')
    invoke(out, '--resume', reject='existing pack.resume')
    assert not data.exists()
    invoke(out, *budget)
    assert state.is_file() and data.read_bytes() == tensors[0][1]
    assert not (out / 'pack.json').exists() and not (out / 'pack.idx').exists()
    saved = state.read_bytes()
    invoke(out, reject='pending checkpoint')
    invoke(out, '--resume', '--fp4-nibble', 'high', reject='checkpoint mismatch')
    assert state.read_bytes() == saved and data.read_bytes() == tensors[0][1]
    state.write_bytes(saved[:-1])
    invoke(out, '--resume', reject='checkpoint mismatch')
    state.write_bytes(saved)
    log = invoke(out, '--resume', '--threads', '3', '--max-seconds', '1500')
    assert 'resuming at tensor 1/8: ' + tensors[1][0] in log
    assert not state.exists()
    invoke(out, '--verify-index')
    invoke(out, *budget, reject='existing manifest')
    for name in ('pack-0000.vjdata', 'pack.json', 'pack.idx'):
        subprocess.run(['cmp', ref / name, out / name], check=True)
        print('cmp OK:', name)

    # Repeated leases advance rather than restart. Never guess a cursor from a short payload.
    broken = root / 'broken'
    invoke(broken, *budget)
    invoke(broken, '--resume', *budget)
    partial = broken / data.name
    assert partial.read_bytes() == tensors[0][1] + tensors[1][1]
    with partial.open('r+b') as f:
        f.truncate(6400)
    invoke(broken, '--resume', reject='checkpoint mismatch')
    assert partial.read_bytes() == tensors[0][1]

    # An equal-size source substitution also invalidates the plan.
    stale = root / 'stale'
    invoke(stale, *budget)
    replacement = root / 'replacement'
    shard(replacement, scales)
    replacement.replace(src / 'b.safetensors')
    invoke(stale, '--resume', reject='checkpoint mismatch')
    assert (stale / data.name).read_bytes() == tensors[0][1]


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        run(Path(tmp).resolve(), sys.argv[1])
