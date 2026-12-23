# SPDX-License-Identifier: AGPL-3.0-only
"""CPU integration test: PACKER DECODER [original checkpoint directory]."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from vj_qronos import dump_hessian

PREFIX = 'layers.2.ffn.experts.0.'


def synthetic(root):
    rng = np.random.default_rng(2026)
    header, data = {}, bytearray()
    for projection in ('w1', 'w2', 'w3'):
        codes = rng.integers(256, size=(128, 64), dtype=np.uint8)
        codes[0] = 0  # degenerate group must stay RTN
        scales = rng.integers(119, 124, size=(128, 4), dtype=np.uint8)
        for suffix, dtype, a in [('weight', 'I8', codes), ('scale', 'F8_E8M0', scales)]:
            header[PREFIX + projection + '.' + suffix] = dict(
                dtype=dtype, shape=a.shape, data_offsets=[len(data), len(data) + a.nbytes])
            data.extend(a.tobytes())
    h = json.dumps(header).encode()
    h += b' ' * (-len(h) % 8)
    (root / 'config.json').write_text(json.dumps(dict(model_type='deepseek_v41', hidden_size=128,
                                                   num_hidden_layers=3, n_routed_experts=1)))
    path = root / 'model.safetensors'
    path.write_bytes(struct.pack('<Q', len(h)) + h + data)
    return path


def fp4(shard, projection):
    with shard.open('rb') as f:
        header = json.loads(f.read(struct.unpack('<Q', f.read(8))[0]))
        start = f.tell()

        def read(suffix, dtype):
            t = header[PREFIX + projection + '.' + suffix]
            assert t['dtype'] == dtype
            lo, hi = t['data_offsets']
            f.seek(start + lo)
            return np.frombuffer(f.read(hi - lo), np.uint8).reshape(t['shape'])

        packed, exps = read('weight', 'I8'), read('scale', 'F8_E8M0')
    rows, half = packed.shape
    assert exps.shape == (rows, half // 16) and exps.max() < 255
    codes = np.stack((packed & 15, packed >> 4), axis=-1).reshape(rows, -1, 32)
    lut = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
    return np.ldexp(np.r_[lut, -lut][codes], exps[..., None].astype(int) - 127).reshape(rows, -1)


def activations(width):
    # Independent calibration and holdout tokens with the same population covariance.
    rng = np.random.default_rng(314159)
    load = rng.uniform(-2, 2, (width // 16, 16)).astype(np.float32)

    def draw(n):
        latent = rng.standard_normal((n, width // 16, 1), dtype=np.float32)
        noise = rng.standard_normal((n, width // 16, 16), dtype=np.float32)
        return (latent * load + .55 * noise).reshape(n, width)

    return draw(2048).astype(np.float16), draw(256)


def decode(raw, shape, decoder):
    count = shape[0] * shape[1]
    end = count * 3 // 8
    assert len(raw) == count // 64 * 28 + 16 and raw[end:end + 16] == bytes(16)
    tiles = np.frombuffer(raw, '<u4', end // 4).reshape(-1, 3)
    codes = np.empty((len(tiles), 32), np.uint8)
    for i in range(32):
        half, j = divmod(i, 16)
        high = (tiles[:, 2] >> (4 * (j // 2) + 2 * half + j % 2)) & 1
        codes[:, i] = ((tiles[:, half] >> (2 * j)) & 3) | high << 2
    d, z = np.frombuffer(raw, '<f2', offset=end + 16).astype(np.float32).reshape(-1, 2).T
    values = (d[:, None] * (codes.reshape(-1, 64) - z[:, None])).reshape(shape)
    engine = subprocess.check_output([decoder], input=struct.pack('<II', *shape) + raw)
    assert engine == values.tobytes(), 'production dequantizer and independent plane oracle disagree'
    return values


def controls(root, cmd, path, raw):
    # Neither a damaged calibration nor an incompatible basis may silently fall back.
    valid = path.read_bytes()
    path.unlink()
    check = [*cmd, '--q3-qronos', root, '--plan-only']

    def reject(*args):
        r = subprocess.run([*check, *args], capture_output=True)
        assert r.returncode in (1, 2) and b'--q3-' in r.stderr, r

    reject()
    for corrupt in [valid[:-1], valid + b'x', b'BAD!' + valid[4:],
                    valid[:4] + struct.pack('<I', 3) + valid[8:],
                    valid[:8] + struct.pack('<I', 64) + valid[12:],
                    valid[:20] + bytes(4) + valid[24:],
                    valid[:24] + struct.pack('<f', np.nan) + valid[28:]]:
        path.write_bytes(corrupt)
        reject()
    path.write_bytes(valid)
    reject('--fwht')
    reject('--fmt', 'q2')
    reject('--group', '128')
    reject('--q3-refit', 'mse')
    damaged = bytearray(raw)
    damaged[-(128 * 128 // 16 + 1)] = 1  # final byte of the guard
    try:
        decode(damaged, (128, 128), sys.argv[2])
    except AssertionError:
        pass
    else:
        raise AssertionError('guard corruption escaped detection')


def run(root, shard, real):
    packer, decoder = sys.argv[1:3]
    cmd = [packer, shard, '--only-prefix', PREFIX, '--fmt', 'q3', '--group', '64',
           '--q3-refit', 'hybrid', '--metrics', 'none', '--threads', '3']
    width = fp4(shard, 'w1').shape[1]
    train, test = activations(width)
    path = dump_hessian(root, 2, train)
    assert path.stat().st_size == 20 + width * 34
    factors = np.zeros((width // 16, 16, 16))
    i, j = np.tril_indices(16)
    factors[:, i, j] = np.fromfile(path, '<f4', offset=20).reshape(-1, 136)
    x = train.astype(np.float64).reshape(len(train), -1, 16).transpose(1, 0, 2)
    h = x.transpose(0, 2, 1) @ x / len(train) + .01 * np.mean(x*x) * np.eye(16)
    # The writer uses FP32 tile products; this independent reference accumulates in FP64.
    np.testing.assert_allclose(factors @ factors.transpose(0, 2, 1), h, rtol=1e-5, atol=4e-6)
    payloads = []
    for name, flags in [('hybrid', []), ('qronos', ['--q3-qronos', root])]:
        out = root / name
        subprocess.check_output([*cmd, *flags, '--out', out])
        subprocess.check_output([*cmd, '--out', out, '--verify-pack', '--stride', '1'])
        payloads.append((out / 'pack-0000.vjdata').read_bytes())
    offset = 0
    for proj in ('w1', 'w2', 'w3'):
        w = fp4(shard, proj)
        size = w.size // 64 * 28 + 16
        a, b = [p[offset:offset+size] for p in payloads]
        offset += size
        if proj == 'w2':
            assert a == b
            continue
        assert a[w.size*3//8:] == b[w.size*3//8:]  # all guard and FP16 metadata bytes
        before, after = [decode(p, w.shape, decoder) for p in (a, b)]
        errors = [w - before, w - after]
        # Every changed block must win under its own stored Cholesky metric.
        costs = [np.square(e.reshape(len(w), -1, 1, 16) @ factors).sum(-1) for e in errors]
        assert np.all(costs[1] <= costs[0] + 1e-14)
        mse = [np.mean(np.square(test @ e.T, dtype=np.float64)) for e in errors]
        assert mse[1] < mse[0], (proj, mse)
        print('real' if real else 'synthetic', proj, w.shape, 'exact decode;',
              'held-out MSE %.10g -> %.10g (%+.3f%%)' % (*mse, 100*(mse[1]/mse[0]-1)))
    assert all(len(p) == offset for p in payloads)
    if not real:
        controls(root, cmd, path, b)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp), synthetic(Path(tmp)), False)
    if len(sys.argv) > 3:
        base = Path(sys.argv[3])
        index = json.loads((base / 'model.safetensors.index.json').read_text())['weight_map']
        shards = {index[PREFIX + p + '.' + k] for p in ('w1', 'w2', 'w3') for k in ('weight', 'scale')}
        assert len(shards) == 1
        with tempfile.TemporaryDirectory() as tmp:
            run(Path(tmp), base / shards.pop(), True)
    print('test_q3_qronos: ok')
