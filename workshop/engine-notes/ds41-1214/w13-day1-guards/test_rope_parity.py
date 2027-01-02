#!/usr/bin/env python3
"""Parity test: vj_rope_complex_yarn.hpp (C++, CPU) vs a float32 numpy mirror of DS41 model.py RoPE.

Run:  python3 -I test_rope_parity.py            (offline, CPU only, no GPU)

Reference = model.py precompute_freqs_cis (L369-389) + apply_rotary_emb (L392-407) + Attention.forward
rope usage, mirrored in numpy float32 with the same operation order. torch is NOT installed on this
machine, so the direct torch cross-check is reported as SKIP.

Pass criterion: relL2 < 1e-6 for forward and inverse, and for the YaRN inverse-frequency table.
"""
import json
import math
import os
import random
import subprocess
import sys

import numpy as np

WORK = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = "$MNT/e/models-test/deepseek-v4.1-flash-1214/inference"
CONFIG = os.path.join(MODEL_DIR, "config.json")
MODEL_PY = os.path.join(MODEL_DIR, "model.py")
BUILD = os.path.join(WORK, "build")
DRIVER_SRC = os.path.join(WORK, "rope_parity_driver.cpp")
DRIVER_BIN = os.path.join(BUILD, "rope_parity_driver")
THRESH = 1e-6

f32 = np.float32


def ref_freqs(dim, seqlen, original_seq_len, base, factor, beta_fast, beta_slow):
    """model.py precompute_freqs_cis in float32. Returns (freqs[dim/2], cos[seqlen,dim/2], sin[...])."""
    freqs = f32(1.0) / np.power(f32(base), np.arange(0, dim, 2, dtype=np.float32) / f32(dim))
    if original_seq_len > 0:
        def corrected_dim(rotations):
            return dim * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))
        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        denom = max(high - low, 1e-3)
        ramp = np.clip((np.arange(dim // 2, dtype=np.float32) - f32(low)) / f32(denom), f32(0), f32(1))
        ramp = ramp.astype(np.float32)
        smooth = (f32(1) - ramp).astype(np.float32)
        freqs = ((freqs / f32(factor)) * (f32(1) - smooth) + freqs * smooth).astype(np.float32)
    angles = np.outer(np.arange(seqlen, dtype=np.float32), freqs).astype(np.float32)
    return freqs.astype(np.float32), np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def ref_rotate(x, cos, sin, inverse=False, layout="adjacent"):
    """apply_rotary_emb on the last axis of x (float32). cos/sin broadcast to x[..., :d/2]."""
    s = (-sin if inverse else sin).astype(np.float32)
    out = np.empty_like(x)
    if layout == "adjacent":  # view_as_complex(x.unflatten(-1, (-1, 2)))
        x0 = x[..., 0::2]
        x1 = x[..., 1::2]
        out[..., 0::2] = x0 * cos - x1 * s
        out[..., 1::2] = x0 * s + x1 * cos
    else:  # split-half (negative control only)
        h = x.shape[-1] // 2
        x0 = x[..., :h]
        x1 = x[..., h:]
        out[..., :h] = x0 * cos - x1 * s
        out[..., h:] = x0 * s + x1 * cos
    return out


def ref_apply_tail(x, pos, cos_tab, sin_tab, rope_dim, inverse=False, layout="adjacent"):
    """x: [rows, heads, head_dim]; rotate the last rope_dim entries of each head at pos[row]."""
    c = cos_tab[pos][:, None, :]
    s = sin_tab[pos][:, None, :]
    out = x.copy()
    out[..., -rope_dim:] = ref_rotate(x[..., -rope_dim:], c, s, inverse, layout)
    return out


def relL2(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def build_driver():
    os.makedirs(BUILD, exist_ok=True)
    cmd = ["g++", "-std=c++17", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
           f"-I{WORK}", "-o", DRIVER_BIN, DRIVER_SRC]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout, r.stderr)
        raise SystemExit("driver build failed")


def run_driver(p, max_pos, head_dim, heads, pos, x):
    rows = len(pos)
    lines = [f"{p['dim']} {p['base']:.9g} {p['orig']} {p['factor']:.9g} {p['bf']} {p['bs']} {max_pos} "
             f"{head_dim} {heads} {rows}"]
    per = heads * head_dim
    for r in range(rows):
        lines.append(str(int(pos[r])) + " " + " ".join("%.9g" % float(v) for v in x[r].ravel()))
    r = subprocess.run([DRIVER_BIN], input="\n".join(lines) + "\n", capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"driver failed rc={r.returncode}: {r.stderr}")
    out = r.stdout.splitlines()
    invfreq = np.array([float(v) for v in out[0].split()[1:]], dtype=np.float32)
    fwd = np.zeros((rows, per), dtype=np.float32)
    inv = np.zeros((rows, per), dtype=np.float32)
    for i in range(rows):
        fwd[i] = np.array([float(v) for v in out[1 + 2 * i].split()[1:]], dtype=np.float32)
        inv[i] = np.array([float(v) for v in out[2 + 2 * i].split()[1:]], dtype=np.float32)
    return invfreq, fwd.reshape(rows, heads, head_dim), inv.reshape(rows, heads, head_dim)


def check_config_and_model_source():
    """Drift guard: the constants this test mirrors must still match config.json and model.py."""
    with open(CONFIG, "r", encoding="utf-8") as fh:
        c = json.load(fh)
    expect = {"rope_head_dim": 64, "rope_theta": 10000, "compress_rope_theta": 160000,
              "rope_factor": 16, "original_seq_len": 65536, "beta_fast": 32, "beta_slow": 1}
    ok = True
    for k, v in expect.items():
        good = c.get(k) == v
        ok &= good
        print(f"  config {k}={c.get(k)} expect {v} -> {'OK' if good else 'MISMATCH'}")
    with open(MODEL_PY, "r", encoding="utf-8") as fh:
        src = fh.read()
    for needle in ["view_as_complex(x.float().unflatten(-1, (-1, 2)))", "freqs = freqs / factor * (1 - smooth) + freqs * smooth"]:
        good = needle in src
        ok &= good
        print(f"  model.py contains {needle!r} -> {'OK' if good else 'MISSING'}")
    return ok


def main():
    results = []
    print("== config / model.py drift check")
    results.append(("config+model drift", check_config_and_model_source()))

    try:
        import torch  # noqa: F401
        print("== torch cross-check: available (not wired in this revision)")
    except ImportError:
        print("== torch cross-check: SKIP (torch not installed; reference is the float32 numpy mirror)")

    print("== building C++ driver (g++, -ffp-contract=off, CPU only)")
    build_driver()

    rng = np.random.default_rng(20261214)
    random.seed(20261214)
    cases = []

    # Sliding layers (compress_ratio 0): base 10000, no YaRN. Full 512-wide head, rope on last 64.
    sl = dict(dim=64, base=10000.0, orig=0, factor=16.0, bf=32, bs=1)
    max_pos_sl = 8192
    pos_sl = np.array([0, 1, 7, 8191] + list(rng.integers(0, max_pos_sl, 60)), dtype=np.int64)
    cases.append(("sliding L0-1 (base 10000, no YaRN)", sl, max_pos_sl, pos_sl, 512, 2))

    # Compressed layers (compress_ratio > 0): base 160000, YaRN factor 16 / orig 65536.
    cp = dict(dim=64, base=160000.0, orig=65536, factor=16.0, bf=32, bs=1)
    max_pos_cp = 65536
    # prefill latent groups j*ratio (ratio 2 and 1) plus decode positions near the end and random
    pos_cp = np.array([0, 2, 16, 4094, 65534, 65535] + list(rng.integers(0, max_pos_cp, 58)), dtype=np.int64)
    cases.append(("compressed (YaRN 16 / 65536, base 160000)", cp, max_pos_cp, pos_cp, 512, 2))

    worst = 0.0
    for name, p, max_pos, pos, head_dim, heads in cases:
        print(f"== case: {name}")
        freqs_ref, cos_tab, sin_tab = ref_freqs(p["dim"], max_pos, p["orig"], p["base"], p["factor"], p["bf"], p["bs"])
        x = rng.standard_normal((len(pos), heads, head_dim)).astype(np.float32)
        invfreq_cpp, fwd_cpp, inv_cpp = run_driver(p, max_pos, head_dim, heads, pos, x)

        e_freq = relL2(invfreq_cpp, freqs_ref)
        fwd_ref = ref_apply_tail(x, pos, cos_tab, sin_tab, p["dim"], inverse=False)
        inv_ref = ref_apply_tail(fwd_ref, pos, cos_tab, sin_tab, p["dim"], inverse=True)
        e_fwd = relL2(fwd_cpp, fwd_ref)
        e_inv = relL2(inv_cpp, x)  # C++ inverse(forward(x)) must recover x
        e_inv_ref = relL2(inv_cpp, inv_ref)
        # head prefix (first head_dim - rope_dim entries) must be untouched
        prefix_ok = np.array_equal(fwd_cpp[..., : head_dim - p["dim"]], x[..., : head_dim - p["dim"]])
        worst = max(worst, e_freq, e_fwd, e_inv_ref, e_inv)
        print(f"  inv_freq relL2      = {e_freq:.3e}")
        print(f"  forward relL2       = {e_fwd:.3e}   (threshold {THRESH:g})")
        print(f"  inverse(fwd) vs x   = {e_inv:.3e}")
        print(f"  inverse vs ref inv  = {e_inv_ref:.3e}")
        print(f"  non-rope prefix untouched: {prefix_ok}")
        ok = max(e_freq, e_fwd, e_inv, e_inv_ref) < THRESH and prefix_ok
        results.append((name, ok))

    # YaRN is really active: the compressed table must differ from plain rope at low frequencies.
    print("== YaRN activity check")
    f_plain, _, _ = ref_freqs(64, 4, 0, 160000.0, 16.0, 32, 1)
    f_yarn, _, _ = ref_freqs(64, 4, 65536, 160000.0, 16.0, 32, 1)
    yarn_low = f_yarn[-1] / f_plain[-1]
    print(f"  last-dim freq ratio yarn/plain = {yarn_low:.6f} (expect 1/16 = {1/16:.6f})")
    results.append(("YaRN attenuates lowest frequency by factor 16", abs(yarn_low - 1 / 16) < 1e-3))

    # L10 negative control: the Hy4 split-half layout must NOT match DS41 adjacent-pair output.
    print("== L10 layout negative control")
    rows = 64
    pos = np.arange(rows, dtype=np.int64) * 37 % 4096
    x = rng.standard_normal((rows, 1, 64)).astype(np.float32)
    _, cos_t, sin_t = ref_freqs(64, 4096, 0, 10000.0, 16.0, 32, 1)
    adj = ref_apply_tail(x, pos, cos_t, sin_t, 64, layout="adjacent")
    spl = ref_apply_tail(x, pos, cos_t, sin_t, 64, layout="split")
    e_layout = relL2(spl[..., -64:], adj[..., -64:])
    print(f"  relL2(split-half, adjacent) = {e_layout:.3e} (must be > 0.1 so a layout swap is detectable)")
    results.append(("split-half vs adjacent differs (L10 detectable)", e_layout > 0.1))

    print("== summary")
    all_ok = True
    for name, ok in results:
        all_ok &= bool(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    print(f"  worst parity relL2 = {worst:.3e}")
    print("RESULT:", "ALL PASS" if all_ok else "FAILURES")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
