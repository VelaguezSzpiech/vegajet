# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the real packer and CPU WeightStreamer, not a hand-written pack.idx."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def checkpoint(src, duplicate=False):
    header, data = {}, bytearray()

    def add(name, dtype, shape, raw):
        start = len(data)
        data.extend(raw)
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[start, len(data)])

    def expert(name, tag):
        # FP4 0/1 marker, low nibble first; every group contains both endpoints.
        row = bytes(2 * ((tag >> i) & 1) for i in range(16)) + bytes([0x22] * 16)
        add(name + '.weight', 'I8', [4, 32], row * 4)
        add(name + '.scale', 'F8_E8M0', [4, 2], bytes([127] * 8))

    for e in range(8):
        expert(f'layers.0.ffn.experts.{e}.w1', e)
    for stage in range(3):
        p = f'mtp.{stage}.ffn.'
        for e in range(128):
            for w in (1, 2, 3):
                expert(p + f'experts.{e}.w{w}', 1024 * stage + 128 * w + e)
        for leaf, cols, base in [('weight', 64, 0), ('bias', 1, 100000), ('bias_vl', 1, 200000)]:
            raw = b''.join(struct.pack('<f', base + 10000 * stage + 64 * e + c)
                           for e in range(128) for c in range(cols))
            shape = [128, cols] if cols > 1 else [128]
            if stage == 2 and leaf == 'bias':
                add(p + 'gate.e_score_correction_bias', 'F32', shape, raw)
                if not duplicate:
                    continue
            add(p + 'gate.' + leaf, 'F32', shape, raw)
    h = json.dumps(header).encode()
    h += b' ' * (-len(h) % 8)
    (src / 'model.safetensors').write_bytes(struct.pack('<Q', len(h)) + h + data)
    (src / 'config.json').write_text(json.dumps(dict(model_type='x', architectures=['X'], hidden_size=64,
        num_hidden_layers=1, n_routed_experts=8, dspark_n_routed_experts=128)))


with tempfile.TemporaryDirectory() as td:
    src = Path(td) / 'src'
    src.mkdir()
    checkpoint(src)
    keep = Path(td) / 'mtp_keep44_optimal.vjscore'
    layers = [dict(layer=s, keep=[(87 + s * 13 + i * 29) % 128 for i in range(44)]) for s in range(3)]
    keep.write_text(json.dumps(dict(n_expert=128, layers=layers)))
    out = Path(td) / 'out'
    args = [sys.argv[1], src, '--recipe', 'b', '--no-fwht', '--threads', '2', '--keep-experts', '4',
            '--mtp-keep-list', keep]
    for mode in ([], ['--write-index'], ['--verify-index']):
        subprocess.run(args + ['--out', out] + mode, check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.argv[2], out], check=True)

    def reject(reason):
        keep.write_text(json.dumps(dict(n_expert=128, layers=layers)))
        r = subprocess.run(args + ['--plan-only'], capture_output=True, text=True)
        assert r.returncode and reason in r.stderr, r.stderr

    last = layers[2]['keep'].pop()
    reject('equal counts')
    layers[2]['keep'].append(128)
    reject('missing source expert')
    layers[2]['keep'][-1] = last
    checkpoint(src, duplicate=True)
    reject('ambiguous MTP')
