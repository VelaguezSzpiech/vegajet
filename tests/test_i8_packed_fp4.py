#!/usr/bin/env python3
"""ctest: I8-packed FP4 (two E2M1 per byte) under F8_E8M0 block-32 scales, as the real DeepSeek-V4.1-1214 routed bank is
stored. Accept exactly scale.cols*32 == 2*weight.cols with an E8M0 scale; fail loudly on every other I8+scale pairing.
usage: test_i8_packed_fp4.py <vj_fp8_pack>"""
import json, os, struct, subprocess, sys, tempfile
import numpy as np

tool = sys.argv[1]

def write(d, tensors):
    hdr, blobs, off = {}, [], 0
    for name, (dt, shape, raw) in tensors.items():
        hdr[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(raw)]}; blobs.append(raw); off += len(raw)
    h = json.dumps(hdr).encode(); h += b" " * ((8 - len(h) % 8) % 8)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "config.json"), "w") as f:   # the same keys the real checkpoint's config carries
        json.dump({"architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41", "hidden_size": 64,
                   "num_hidden_layers": 1, "n_routed_experts": 1}, f)
    with open(os.path.join(d, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(h))); f.write(h); [f.write(b) for b in blobs]

E2M1 = [0, .5, 1, 1.5, 2, 3, 4, 6]
def run(d, *extra):
    return subprocess.run([tool, d, "--dry-run", *extra], capture_output=True, text=True)

R, C = 4, 64                                      # logical [4, 64]: stored [4, 32] I8 + scale [4, 2]
rng = np.random.default_rng(7)
codes = rng.integers(0, 256, (R, C // 2), dtype=np.uint8)
exps = rng.integers(120, 134, (R, C // 32), dtype=np.uint8)
good = "layers.0.ffn.experts.0.w1"
with tempfile.TemporaryDirectory() as t:
    d = os.path.join(t, "ok")
    write(d, {good + ".weight": ("I8", [R, C // 2], codes.tobytes()), good + ".scale": ("F8_E8M0", [R, C // 32], exps.tobytes())})
    out = os.path.join(t, "ref.f32")
    r = run(d, "--dump-fp32", f"{good}.weight={out}")
    assert r.returncode == 0, r.stdout + r.stderr
    got = np.fromfile(out, "<f4").reshape(R, C)
    exp = np.empty((R, C), np.float32)
    for i in range(R):
        for j in range(C):
            b = int(codes[i, j // 2]); nib = (b >> 4) if (j & 1) else (b & 15)
            v = E2M1[nib & 7] * (-1.0 if nib & 8 else 1.0)
            exp[i, j] = np.float32(v) * np.float32(2.0 ** (int(exps[i, j // 32]) - 127))
    assert got.tobytes() == exp.tobytes(), "decode differs from the hand-written E2M1/UE8M0 reference"
    # Check the production plane decoder against an independent g64 clip/refit oracle.
    w = exp.astype(np.float64)
    lo, hi = w.min(axis=1, keepdims=True), w.max(axis=1, keepdims=True)
    for bits in (2, 3):
        top = (1 << bits) - 1
        candidates = []
        for clip in (.60, .70, .78, .85, .92, 1.):
            x = (w - (lo + hi) / 2) * (top / ((hi - lo) * clip)) + top / 2
            q = np.rint(np.clip(x, 0, top))
            scale = w.std(axis=1, keepdims=True) / q.std(axis=1, keepdims=True)
            zero = q.mean(axis=1, keepdims=True) - w.mean(axis=1, keepdims=True) / scale
            def half(v):
                return v.astype(np.float32).astype(np.float16).astype(np.float32)
            candidates.append(half(scale) * (q.astype(np.float32) - half(zero)))
        errors = ((np.stack(candidates) - w) ** 2).sum(axis=2)
        expected = np.sqrt(errors.min(axis=0).sum() / (w ** 2).sum())
        r = run(d, '--fmt', f'q{bits}', '--energy-refit', '--metrics', 'full')
        assert r.returncode == 0, r.stdout + r.stderr
        actual = float(next(line.split(':')[1] for line in r.stdout.splitlines() if line.startswith('relative L2')))
        assert abs(actual - expected) < 1e-10, (bits, actual, expected)
    assert run(d, '--group', '128', '--energy-refit').returncode == 2
    # --- every other I8 + scale pairing must fail loudly (non-zero exit, names the tensor), never read as integers
    bad = {
        "wrong scale cols": ("F8_E8M0", [R, C // 32 + 1], np.zeros((R, C // 32 + 1), np.uint8).tobytes()),
        "f32 scale": ("F32", [R, C // 32], np.zeros((R, C // 32), np.float32).tobytes()),
        "wrong scale rows": ("F8_E8M0", [R + 1, C // 32], np.zeros((R + 1, C // 32), np.uint8).tobytes()),
        "8-bit-block geometry (cols == cols)": ("F8_E8M0", [R, C // 2], np.zeros((R, C // 2), np.uint8).tobytes()),
    }
    for label, (dt, shp, raw) in bad.items():
        d2 = os.path.join(t, label.split()[0] + str(abs(hash(label))))
        write(d2, {good + ".weight": ("I8", [R, C // 2], codes.tobytes()), good + ".scale": (dt, shp, raw)})
        r = run(d2)
        assert r.returncode != 0 and "I8 tensor" in r.stderr and good in r.stderr, (label, r.returncode, r.stderr)
print("test_i8_packed_fp4: ok")
