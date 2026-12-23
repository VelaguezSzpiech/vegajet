#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Offline build + strict gate + CPU parity for ops/kernels/vj_ds41_csa.hip.

Steps:
  1. Build vj_ds41_csa.hsaco for gfx906 with TheRock 7.12 (hipcc --genco + bundler --unbundle).
  2. Run tools/vj_strict_gate.py --skip-manifest --max-vgpr 48 --src <kernel> <hsaco>, plus
     an explicit disassembly check for s_bfe_i64 / buffer_load / flat ops.
  3. Compile tests/test_ds41_csa_cpu.cpp (same .hip under VJ_DS41_CSA_CPU_EMU) with g++.
  4. Run the CPU parity gates:
       Gate 2: all 256 E4M3 / 16 E2M1 codes, 528 B window rows and 288 B compressed rows,
               E8M0-32 ikey/iq rows against independent table-RNE transcriptions of the
               inference/model.py quantisers.
       Gate 3: RoPE tables, forward/inverse identity, and negative controls (split-half and
               first-64-dims variants must disagree with the adjacent-tail reference).
       Gate 4: full csa_attn against the model.py sparse_attn + inverse-RoPE reference at
               positions 0,1,2,127,128,129,1023,1024, all -1 selection, dominant sink,
               distinct source caches, ratio 1 and fail-closed bad-shape cases. Tolerance is
               derived from the reference's own BF16-versus-fp32 difference per case.
       Gate 5: split-KV csa_attn (wph=4) CPU emulation against the single-WG reference at
               positions 5, 64, 256, 512: pre-quant fp32 relL2 < 1e-5, BF16 output bounded,
               plus a deliberate-corruption negative control.
     Plus pool (ratio 1/2), idx_score and idx_select (top-k + L20 2048x8 candidate mask).

Strictly offline: no GPU, no /dev/kfd, no gpuq.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KERNEL_SRC = os.path.join(ROOT, "ops", "kernels", "vj_ds41_csa.hip")
CPU_TEST_SRC = os.path.join(ROOT, "tests", "test_ds41_csa_cpu.cpp")
STRICT_GATE = os.path.join(ROOT, "tools", "vj_strict_gate.py")
THEROCK = os.getenv("VJ_THEROCK") or os.getenv("VEGAJET_ROCM_PATH") or "/opt/therock-7.12"
HIPCC = os.path.join(THEROCK, "bin", "hipcc")
BUNDLER = os.path.join(THEROCK, "lib", "llvm", "bin", "clang-offload-bundler")
LLVM_OBJDUMP = os.path.join(THEROCK, "lib", "llvm", "bin", "llvm-objdump")
LLVM_READELF = "/opt/rocm/llvm/bin/llvm-readelf"

# ---------------------------------------------------------------------------
# Reference quantisers: independent nearest-code tables with RNE ties-to-even
# (the semantics of kernel.py's casts / kernel_cpu.py, verified against torch.float8_e4m3fn).
# ---------------------------------------------------------------------------
def _e4m3_decode(code: int) -> float:
    if (code & 0x7F) == 0x7F:
        return float("nan")
    e = (code >> 3) & 0xF
    m = code & 7
    mag = (m / 512.0) if e == 0 else (1.0 + m / 8.0) * (2.0 ** (e - 7))
    return -mag if (code & 0x80) else mag


E4_CODES = np.arange(256, dtype=np.int32)
E4_VALS = np.array([_e4m3_decode(int(c)) for c in range(256)], dtype=np.float32)
E4_POS_VALS = E4_VALS[:127].copy()  # finite positive codes 0..126 (0x7f is NaN)
E4_POS_CODES = np.arange(127, dtype=np.int32)

E2_VALS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
E8_VALS = np.empty(256, dtype=np.float32)
for _c in range(256):
    E8_VALS[_c] = np.nan if _c == 0xFF else np.ldexp(1.0, -127 if _c == 0 else _c - 127)


def ref_e4m3_enc(v: np.ndarray) -> np.ndarray:
    """float32 -> E4M3FN code with RNE, saturating at +-448 (independent table search)."""
    v = np.asarray(v, dtype=np.float32)
    sign = ((v.view(np.uint32) >> 31) & 1).astype(np.uint8)
    a = np.clip(np.abs(v), 0.0, 448.0)
    flat = a.reshape(-1)
    diffs = np.abs(flat[:, None] - E4_POS_VALS[None, :])
    best = diffs.min(axis=1, keepdims=True)
    is_min = diffs == best
    even = is_min & ((E4_POS_CODES & 1) == 0)[None, :]
    chosen = np.where(even.any(axis=1, keepdims=True), even, is_min)
    code = np.argmax(chosen, axis=1).astype(np.uint8).reshape(a.shape)
    return (code | (sign << 7)).astype(np.uint8)


def ref_e2m1_enc(v: np.ndarray) -> np.ndarray:
    """float32 -> E2M1 code (RNE ties-to-even-code, sign only on nonzero codes)."""
    v = np.asarray(v, dtype=np.float32)
    a = np.clip(np.abs(v), 0.0, 6.0)
    flat = a.reshape(-1)
    diffs = np.abs(flat[:, None] - E2_VALS[None, :])
    best = diffs.min(axis=1, keepdims=True)
    is_min = diffs == best
    even = is_min & ((np.arange(8) & 1) == 0)[None, :]
    chosen = np.where(even.any(axis=1, keepdims=True), even, is_min)
    code = np.argmax(chosen, axis=1).astype(np.uint8).reshape(a.shape)
    neg = (v < 0) & (code != 0)
    return (code | (neg.astype(np.uint8) << 3)).astype(np.uint8)


def fast_log2_ceil_arr(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    bits = x.view(np.uint32)
    exp = ((bits >> 23) & 0xFF).astype(np.int32)
    man = bits & np.uint32(0x7FFFFF)
    return exp - 127 + (man != 0).astype(np.int32)


def fast_round_scale_arr(amax: np.ndarray, inv: float):
    x = (np.asarray(amax, dtype=np.float32) * np.float32(inv)).astype(np.float32)
    ce = fast_log2_ceil_arr(x)
    scale = ((ce + 127).astype(np.uint32) << 23).view(np.float32)
    return scale, (ce + 127).astype(np.uint8)


def bf16_round_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).copy()
    u = x.view(np.uint32)
    nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    r = u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))
    r = r & np.uint32(0xFFFF0000)
    if nan.any():
        r = np.where(nan, (u | np.uint32(0x00400000)), r)
    return r.view(np.float32)


def ref_window_quant(x: np.ndarray):
    """model.py act_quant(block 32, ue8m0, E4M3): returns rows bytes and dequant floats."""
    x = np.asarray(x, dtype=np.float32)
    rows, dim = x.shape
    nb = dim // 32
    xf = x.reshape(-1, 32)
    amax = np.maximum(np.abs(xf).max(axis=1), np.float32(1e-4))
    scale, scbyte = fast_round_scale_arr(amax, 1.0 / 448.0)
    q = np.clip(xf / scale[:, None], np.float32(-448.0), np.float32(448.0)).astype(np.float32)
    codes = ref_e4m3_enc(q)
    deq = E4_VALS[codes.astype(np.int32)].reshape(-1, 32) * scale[:, None]
    packed = np.empty((rows, dim + nb), dtype=np.uint8)
    packed[:, :dim] = codes.reshape(rows, dim)
    packed[:, dim:] = scbyte.reshape(rows, nb)
    return packed, deq.reshape(rows, dim)


def ref_fp4_e4m3_quant(x: np.ndarray):
    """model.py fp4_act_quant(block 16, inplace=True, scale_dtype=float8_e4m3fn)."""
    x = np.asarray(x, dtype=np.float32)
    rows, dim = x.shape
    nib = dim // 16
    xf = x.reshape(-1, 16)
    amax = np.maximum(np.abs(xf).max(axis=1), np.float32(6.0 * 2.0**-9))
    scode = ref_e4m3_enc((amax / np.float32(6.0)).astype(np.float32))
    sval = E4_VALS[scode.astype(np.int32)].astype(np.float32)
    q = np.clip(xf / sval[:, None], np.float32(-6.0), np.float32(6.0)).astype(np.float32)
    codes = ref_e2m1_enc(q)
    deq = E2_VALS[(codes & 7).astype(np.int32)].astype(np.float32)
    deq = np.where((codes & 8) != 0, -deq, deq) * sval[:, None]
    c = codes.reshape(rows, nib, 16)
    packed = (c[:, :, 0::2] | (c[:, :, 1::2] << 4)).reshape(rows, dim // 2).astype(np.uint8)
    scales = scode.reshape(rows, nib)
    rows_bytes = np.concatenate([packed, scales], axis=1)
    return rows_bytes, deq.reshape(rows, dim)


def ref_fp4_e8m0_quant(x: np.ndarray):
    """model.py fp4_act_quant(block 32, inplace=True, scale_dtype=float8_e8m0fnu)."""
    x = np.asarray(x, dtype=np.float32)
    rows, dim = x.shape
    xf = x.reshape(-1, 32)
    amax = np.maximum(np.abs(xf).max(axis=1), np.float32(6.0 * 2.0**-126))
    scale, _ = fast_round_scale_arr(amax, 1.0 / 6.0)
    q = np.clip(xf / scale[:, None], np.float32(-6.0), np.float32(6.0)).astype(np.float32)
    codes = ref_e2m1_enc(q)
    mag = E2_VALS[(codes & 7).astype(np.int32)].astype(np.float32)
    deq = np.where((codes & 8) != 0, -mag, mag) * scale[:, None]
    return deq.reshape(rows, dim)


# ---------------------------------------------------------------------------
# Driver helper
# ---------------------------------------------------------------------------
class Driver:
    def __init__(self, binary: str, workdir: str):
        self.binary = binary
        self.workdir = workdir
        self.count = 0

    def run(self, mode: str, payload: bytes | None) -> bytes:
        self.count += 1
        cin = os.path.join(self.workdir, f"{mode}_{self.count}.in")
        cout = os.path.join(self.workdir, f"{mode}_{self.count}.out")
        if payload is not None:
            with open(cin, "wb") as f:
                f.write(payload)
            arg = cin
        else:
            arg = "-"
        r = subprocess.run([self.binary, mode, arg, cout], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"cpu driver failed mode={mode}: {r.stderr.strip()}")
        with open(cout, "rb") as f:
            return f.read()


def floats_pack(*arrs):
    return b"".join(np.ascontiguousarray(a, dtype=np.float32).tobytes() for a in arrs)


def repo_rel(path):
    return os.path.relpath(path, ROOT)


def _build_one_hsaco(out_path, part):
    bundle = out_path + ".bundle.o"
    cmd = [HIPCC, "--genco", "--offload-arch=gfx906", "-O3", "-fuse-cuid=none",
           "-ffp-contract=off", f"-DVJ_DS41_CSA_PART={part}", "-I", ROOT, "-o", bundle, KERNEL_SRC]
    subprocess.run(cmd, check=True)
    subprocess.run([BUNDLER, "--type=o", "--targets=hipv4-amdgcn-amd-amdhsa--gfx906",
                    f"--input={bundle}", f"--output={out_path}", "--unbundle"], check=True)
    os.remove(bundle)


def split_paths(base_path):
    stem, ext = os.path.splitext(base_path)
    return [base_path, stem + "_attn" + ext]


def build_hsaco(out_path):
    # .text totals 31,088 B at the default full object: split core ops + csa_attn into two objects,
    # each with total .text < 24,576 B and every kernel symbol present across the pair.
    paths = split_paths(out_path)
    _build_one_hsaco(paths[0], 1)
    _build_one_hsaco(paths[1], 2)
    return paths


def build_cpu_driver(out_path):
    cmd = ["g++", "-std=c++20", "-O2", "-ffp-contract=off", "-I", ROOT,
           "-x", "c++", CPU_TEST_SRC, "-o", out_path]
    subprocess.run(cmd, check=True)


def run_strict_gate(hsacos):
    if isinstance(hsacos, str):
        hsacos = [hsacos]
    totals = {"s_bfe_i64": 0, "buffer_load": 0, "buffer_wbinvl1_bare": 0, "flat_ops": 0}
    all_symbols = []
    for hsaco in hsacos:
        cmd = [sys.executable, STRICT_GATE, "--skip-manifest", "--max-vgpr", "48",
               "--src", KERNEL_SRC, hsaco]
        r = subprocess.run(cmd, capture_output=True, text=True)
        print(r.stdout, end="")
        if r.stderr:
            print(r.stderr, end="", file=sys.stderr)
        if r.returncode != 0:
            raise RuntimeError(f"vj_strict_gate failed on {hsaco} (rc={r.returncode})")
        dis = subprocess.check_output([LLVM_OBJDUMP, "-d", "--mcpu=gfx906", hsaco],
                                      text=True, stderr=subprocess.STDOUT)
        checks = {
            "s_bfe_i64": sum(1 for ln in dis.splitlines() if "s_bfe_i64" in ln),
            "buffer_load": sum(1 for ln in dis.splitlines() if "buffer_load" in ln),
            "buffer_wbinvl1_bare": sum(1 for ln in dis.splitlines()
                                       if "buffer_wbinvl1" in ln and "buffer_wbinvl1_vol" not in ln),
            "flat_ops": sum(1 for ln in dis.splitlines() if "flat_load_" in ln or "flat_store_" in ln),
        }
        print(f"{os.path.basename(hsaco)} disasm checks: " +
              " ".join(f"{k}={v}" for k, v in checks.items()))
        for k, v in checks.items():
            totals[k] += v
            if v != 0:
                raise RuntimeError(f"disassembly gate failed on {hsaco}: {k}={v}")
        notes = subprocess.check_output([LLVM_READELF, "--notes", hsaco], text=True, stderr=subprocess.STDOUT)
        for ln in notes.splitlines():
            if ln.strip().startswith(".name:"):
                all_symbols.append(ln.strip().split(":", 1)[1].strip())
        if ".name:           vj_ds41_csa_attn" in notes:
            m = notes.find(".name:           vj_ds41_csa_attn")
            pre = notes[:m]
            idx = pre.rfind("  - .args:")
            seg = pre[idx:m]
            if ".offset:         0" not in seg or ".size:           128" not in seg or ".value_kind:     by_value" not in seg:
                raise RuntimeError("vj_ds41_csa_attn kernarg is not the 128 B by-value MlaLatentArgs")
    expected = {"vj_ds41_rope_tail", "vj_ds41_fp4_row", "vj_ds41_fp4_row_fast", "vj_ds41_pool",
                "vj_ds41_idx_score", "vj_ds41_idx_select", "vj_ds41_idx_select_fast", "vj_ds41_csa_attn"}
    missing = expected - set(all_symbols)
    if missing:
        raise RuntimeError(f"missing kernel symbols across objects: {sorted(missing)}")
    return totals


# ---------------------------------------------------------------------------
# Gate 2: codec
# ---------------------------------------------------------------------------
def check_gate2(drv: Driver, results: dict):
    out = drv.run("codes", None)
    off = 0
    e4dec = np.frombuffer(out, dtype="<f4", count=256, offset=off).copy(); off += 256 * 4
    e4enc = np.frombuffer(out, dtype=np.uint8, count=256, offset=off).copy(); off += 256
    e2dec = np.frombuffer(out, dtype="<f4", count=16, offset=off).copy(); off += 16 * 4
    e2enc = np.frombuffer(out, dtype=np.uint8, count=16, offset=off).copy(); off += 16
    assert off == len(out)

    ref4 = E4_VALS
    nan_mask = np.isnan(ref4)
    assert np.array_equal(np.isnan(e4dec), nan_mask), "E4M3 decode NaN positions differ"
    finite = ~nan_mask
    assert np.array_equal(e4dec[finite].view(np.uint32), ref4[finite].view(np.uint32)), "E4M3 decode values differ"
    assert np.array_equal(e4enc[finite], np.arange(256, dtype=np.uint8)[finite]), "E4M3 finite code round-trip differs"
    assert np.all((e4enc[nan_mask] & 0x7F) == 0x7F), "E4M3 NaN encode is not NaN"

    e2_ref = np.concatenate([E2_VALS, -E2_VALS]).astype(np.float32)
    assert np.array_equal(e2dec.view(np.uint32), e2_ref.view(np.uint32)), "E2M1 decode values differ"
    e2_ref_enc = np.array([c if (c & 7) else 0 for c in range(16)], dtype=np.uint8)
    assert np.array_equal(e2enc, e2_ref_enc), f"E2M1 code round-trip differs: {e2enc.tolist()}"

    # 528 B window rows vs model.py act_quant (32 / ue8m0 / E4M3)
    rng = np.random.default_rng(20261216)
    rows_w = []
    rows_w.append(rng.normal(0.0, 1.0, size=(512,)).astype(np.float32))
    rows_w.append(np.zeros((512,), dtype=np.float32))
    rows_w.append((rng.normal(0.0, 1e-5, size=(512,)) * 1e-4).astype(np.float32))
    rows_w.append((rng.normal(0.0, 1e4, size=(512,))).astype(np.float32))
    adv = np.zeros((512,), dtype=np.float32)
    adv[:32] = np.linspace(-500.0, 500.0, 32, dtype=np.float32)
    adv[32:64] = np.array([448.0, -448.0] * 16, dtype=np.float32)
    adv[64:96] = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0] * 4, dtype=np.float32)
    rows_w.append(adv)
    xw = np.stack(rows_w).astype(np.float32)
    din = struct.pack("<II", xw.shape[0], xw.shape[1]) + floats_pack(xw)
    wout = drv.run("window", din)
    rows_n, dim = xw.shape
    row_bytes = dim + dim // 32
    packed_got = np.frombuffer(wout, dtype=np.uint8, count=rows_n * row_bytes).reshape(rows_n, row_bytes)
    dec_got = np.frombuffer(wout, dtype="<f4", count=rows_n * dim, offset=rows_n * row_bytes).reshape(rows_n, dim)
    packed_ref, dec_ref = ref_window_quant(xw)
    assert np.array_equal(packed_got, packed_ref), "528B window row bytes differ from model.py quantiser"
    assert np.array_equal(dec_got.view(np.uint32), dec_ref.view(np.uint32)), "528B window decode differs"
    # decode raw bytes using the Python reference table too (row layout sanity)
    dec_ref2 = E4_VALS[packed_ref[:, :dim].astype(np.int32)] * E8_VALS[packed_ref[:, dim:].astype(np.int32)].repeat(32, axis=1)
    assert np.array_equal(dec_got.view(np.uint32), dec_ref2.astype(np.float32).view(np.uint32))

    # 288 B compressed rows vs model.py fp4_act_quant (16 / E4M3 scale)
    rows_c = []
    rows_c.append(rng.normal(0.0, 0.5, size=(512,)).astype(np.float32))
    rows_c.append(np.zeros((512,), dtype=np.float32))
    rows_c.append((rng.normal(0.0, 1e-4, size=(512,))).astype(np.float32))
    rows_c.append((rng.normal(0.0, 500.0, size=(512,))).astype(np.float32))
    ties = np.zeros((512,), dtype=np.float32)
    ties[:16] = np.array([6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0,
                          -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, 0.0], dtype=np.float32)
    ties[16:32] = np.array([6.0, -6.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0], dtype=np.float32)
    rows_c.append(ties)
    xc = np.stack(rows_c).astype(np.float32)
    din = struct.pack("<IIII", xc.shape[0], xc.shape[1], 1, 288) + floats_pack(xc)
    cout = drv.run("fp4", din)
    cout_fast = drv.run("fp4_fast", din)
    assert cout_fast == cout, "fp4_row_fast mode 1 differs from fp4_row"
    rows_n, dim = xc.shape
    raw_got = np.frombuffer(cout, dtype=np.uint8, count=rows_n * 288).reshape(rows_n, 288)
    dec_got = np.frombuffer(cout, dtype="<f4", count=rows_n * dim, offset=rows_n * 288).reshape(rows_n, dim)
    raw_ref, dec_ref = ref_fp4_e4m3_quant(xc)
    assert np.array_equal(raw_got, raw_ref), "288B compressed row bytes differ from model.py quantiser"
    assert np.array_equal(dec_got.view(np.uint32), dec_ref.view(np.uint32)), "288B compressed decode differs"
    # negative control: swapping the nibble order must break the row comparison
    swapped = raw_ref.copy()
    sw = ((raw_ref[:, :256] >> 4) | ((raw_ref[:, :256] & 0x0F) << 4)).astype(np.uint8)
    swapped[:, :256] = sw
    assert not np.array_equal(swapped, raw_ref), "negative control did not change nibble order"
    assert not np.array_equal(swapped, raw_got), "nibble-order negative control unexpectedly matches kernel"

    # E8M0-32 dequantised row (ikey / iq)
    rows_e = []
    rows_e.append(rng.normal(0.0, 0.3, size=(128,)).astype(np.float32))
    rows_e.append(np.zeros((128,), dtype=np.float32))
    rows_e.append((rng.normal(0.0, 1e-30, size=(128,))).astype(np.float32))
    rows_e.append((rng.normal(0.0, 1e5, size=(128,))).astype(np.float32))
    e8adv = np.zeros((128,), dtype=np.float32)
    e8adv[:32] = np.array([6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0,
                           -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, 0.0] * 2, dtype=np.float32)
    rows_e.append(e8adv)
    xe = np.stack(rows_e).astype(np.float32)
    din = struct.pack("<IIII", xe.shape[0], xe.shape[1], 0, 0) + floats_pack(xe)
    eout = drv.run("fp4", din)
    eout_fast = drv.run("fp4_fast", din)
    assert eout_fast == eout, "fp4_row_fast mode 0 differs from fp4_row"
    deq_got = np.frombuffer(eout, dtype="<f4", count=xe.shape[0] * xe.shape[1]).reshape(xe.shape)
    deq_ref = ref_fp4_e8m0_quant(xe)
    assert np.array_equal(deq_got.view(np.uint32), deq_ref.view(np.uint32)), "E8M0-32 ikey/iq dequant differs"

    results["gate2_codec"] = {
        "e4m3_codes_256_decode_exact": True,
        "e4m3_finite_roundtrip": True,
        "e2m1_codes_16_decode_exact": True,
        "e2m1_codes_roundtrip_nonzero_sign_exact": True,
        "window_528B_rows": int(xw.shape[0]),
        "window_bytes_and_decode_exact": True,
        "compressed_288B_rows": int(xc.shape[0]),
        "compressed_bytes_and_decode_exact": True,
        "e8m0_32_rows": int(xe.shape[0]),
        "e8m0_32_decode_exact": True,
        "negative_control_nibble_order_rejected": True,
    }
    print(f"PASS gate2 codec: 256 E4M3 + 16 E2M1 codes, {xw.shape[0]}x528B window rows, "
          f"{xc.shape[0]}x288B compressed rows, {xe.shape[0]}x E8M0-32 rows (bit-exact)")


# ---------------------------------------------------------------------------
# Gate 3: RoPE
# ---------------------------------------------------------------------------
def ref_inv_freq(base: float, dim: int, original_seq_len: int, factor: float, beta_fast: int, beta_slow: int):
    freqs = (1.0 / (np.float32(base) ** (np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)))).astype(np.float32)
    if original_seq_len > 0:
        def corrected_dim(rot):
            return dim * math.log(original_seq_len / (rot * 2 * math.pi)) / (2 * math.log(base))
        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = np.clip((np.arange(dim // 2, dtype=np.float32) - np.float32(low)) /
                       np.float32(max(high - low, 1e-3)), 0.0, 1.0)
        smooth = np.float32(1.0) - ramp
        freqs = (freqs / np.float32(factor) * (np.float32(1.0) - smooth) + freqs * smooth).astype(np.float32)
    return freqs


def ref_rope_apply(x, dim, pos, invf, sign, mode="adj_tail"):
    y = x.copy().astype(np.float32)
    rows = y.shape[0]
    cs = []
    for p in range(32):
        angle = np.float32(pos) * invf[p]
        cs.append((np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)))
    for r in range(rows):
        if mode == "adj_tail":
            base = dim - 64
            for p in range(32):
                c, s = cs[p]
                if sign < 0:
                    s = -s
                i0, i1 = base + 2 * p, base + 2 * p + 1
                x0, x1 = y[r, i0], y[r, i1]
                y[r, i0] = x0 * c - x1 * s
                y[r, i1] = x0 * s + x1 * c
        elif mode == "split_tail":
            base = dim - 64
            for p in range(32):
                c, s = cs[p]
                if sign < 0:
                    s = -s
                i0, i1 = base + p, base + p + 32
                x0, x1 = y[r, i0], y[r, i1]
                y[r, i0] = x0 * c - x1 * s
                y[r, i1] = x0 * s + x1 * c
        elif mode == "adj_first":
            for p in range(32):
                c, s = cs[p]
                if sign < 0:
                    s = -s
                i0, i1 = 2 * p, 2 * p + 1
                x0, x1 = y[r, i0], y[r, i1]
                y[r, i0] = x0 * c - x1 * s
                y[r, i1] = x0 * s + x1 * c
    return y


def check_gate3(drv: Driver, results: dict):
    tout = drv.run("tables", None)
    tables = np.frombuffer(tout, dtype="<f4", count=64).reshape(2, 32).copy()
    ref_slide = ref_inv_freq(10000.0, 64, 0, 16.0, 32, 1)
    ref_comp = ref_inv_freq(160000.0, 64, 65536, 16.0, 32, 1)
    assert np.allclose(tables[0], ref_slide, rtol=2e-6, atol=1e-9), "sliding inv_freq table differs"
    assert np.allclose(tables[1], ref_comp, rtol=2e-6, atol=1e-9), "compressed inv_freq table differs"
    assert not np.allclose(ref_slide, ref_comp), "two RoPE tables must differ"

    rng = np.random.default_rng(3030)
    rope_cases = []
    for tname, invf in (("sliding", ref_slide), ("compressed", ref_comp)):
        for dim in (512, 128):
            for pos in (0, 1, 127, 128, 1024):
                rows = 3 if dim == 512 else 2
                x = rng.normal(0.0, 1.0, size=(rows, dim)).astype(np.float32)
                # keep first 448 dims easy to check for wrong-layout controls
                for sign in (1, -1):
                    din = struct.pack("<IIIi", rows, dim, pos, sign) + floats_pack(invf, x)
                    yout = drv.run("rope", din)
                    ygot = np.frombuffer(yout, dtype="<f4", count=rows * dim).reshape(rows, dim).copy()
                    yref = ref_rope_apply(x, dim, pos, invf, sign, "adj_tail")
                    max_abs = float(np.max(np.abs(ygot - yref)))
                    rel = float(np.max(np.abs(ygot - yref)) / max(1e-6, float(np.max(np.abs(yref)))))
                    assert max_abs <= 3e-5 and rel <= 3e-5, (
                        f"rope {tname} dim={dim} pos={pos} sign={sign}: max_abs={max_abs} rel={rel}")
                    assert np.max(np.abs(ygot[:, :dim - 64] - x[:, :dim - 64])) == 0.0, "rope changed non-tail dims"
                    if sign == -1:
                        # inverse after forward identity
                        fin = struct.pack("<IIIi", rows, dim, pos, 1) + floats_pack(invf, x)
                        fwd = np.frombuffer(drv.run("rope", fin), dtype="<f4", count=rows * dim).reshape(rows, dim).copy()
                        iin = struct.pack("<IIIi", rows, dim, pos, -1) + floats_pack(invf, fwd)
                        back = np.frombuffer(drv.run("rope", iin), dtype="<f4", count=rows * dim).reshape(rows, dim).copy()
                        ident_err = float(np.max(np.abs(back - x)))
                        assert ident_err <= 3e-5, f"rope rotate+inverse not identity ({ident_err})"
                    rope_cases.append((tname, dim, pos, sign, max_abs))

            # negative controls: wrong layouts on the same inputs/table must fail the reference check
            x = rng.normal(0.0, 1.0, size=(2, dim)).astype(np.float32)
            for bad_mode in ("split_tail", "adj_first"):
                bad = ref_rope_apply(x, dim, 129, invf, 1, bad_mode)
                good = ref_rope_apply(x, dim, 129, invf, 1, "adj_tail")
                err = float(np.max(np.abs(bad - good)))
                assert err > 0.05, f"negative control {bad_mode} did not differ enough ({err})"
                # wrong forward followed by the correct inverse is not identity
                inv_after = ref_rope_apply(bad, dim, 129, invf, -1, "adj_tail")
                assert float(np.max(np.abs(inv_after - x))) > 0.05, f"{bad_mode}+inverse unexpectedly identity"
    results["gate3_rope"] = {
        "tables_match_model": True,
        "cases": len(rope_cases),
        "max_forward_error": max(c[4] for c in rope_cases),
        "rotate_inverse_identity": True,
        "negative_controls_rejected": ["split_half_tail", "adjacent_first64"],
    }
    print(f"PASS gate3 rope: {len(rope_cases)} rotate/inverse checks across both tables, "
          f"max_abs={max(c[4] for c in rope_cases):.2e}; split-half/first-64 controls rejected")


# ---------------------------------------------------------------------------
# Gate 4: attention reference + cases
# ---------------------------------------------------------------------------
def ref_attn_ob(pos, qh, win_dec, cmp_dec, sel, sink, invf, ratio, softmax_scale, model_bf16):
    """model.py sparse_attn block loop (kernel.py / kernel_cpu semantics) + inverse RoPE."""
    cmp_visible = (pos + 1) // ratio if ratio > 0 else 0
    idxs = []
    for c in range(128):
        slot = (pos + 1 + c) % 128
        idxs.append(slot if slot <= pos else -1)
    for j in range(512):
        v = int(sel[j])
        idxs.append(128 + v if (0 <= v < cmp_visible) else -1)
    assert len(idxs) == 640
    kv_all = np.concatenate([win_dec, cmp_dec], axis=0)  # [128+rows][512]
    h, d = qh.shape
    scale = np.float32(softmax_scale)
    scores_max = np.full((h,), -1e30, dtype=np.float32)
    sum_exp = np.zeros((h,), dtype=np.float32)
    acc_o = np.zeros((h, d), dtype=np.float32)
    for t0 in range(0, 640, 64):
        block = idxs[t0:t0 + 64]
        valid = np.array([v >= 0 for v in block], dtype=bool)
        kvb = np.zeros((64, d), dtype=np.float32)
        for i, v in enumerate(block):
            if v >= 0:
                kvb[i] = kv_all[v]
        s = (qh @ kvb.T).astype(np.float32) * scale
        s[:, ~valid] = -np.inf
        prev = scores_max
        block_max = s.max(axis=1)
        new_max = np.maximum(prev, block_max)
        new_max = np.where(new_max < np.float32(-1e30), np.float32(-1e30), new_max)
        scores_scale = np.exp(prev - new_max).astype(np.float32)
        p = np.exp(s - new_max[:, None]).astype(np.float32)
        p = np.where(valid[None, :], p, np.float32(0.0))
        sum_exp = (sum_exp * scores_scale + p.sum(axis=1)).astype(np.float32)
        p_use = bf16_round_np(p) if model_bf16 else p
        acc_o = (acc_o * scores_scale[:, None] + (p_use @ kvb)).astype(np.float32)
        scores_max = new_max
    sum_exp = (sum_exp + np.exp((sink - scores_max).astype(np.float32))).astype(np.float32)
    o = (acc_o / sum_exp[:, None]).astype(np.float32)
    if model_bf16:
        o = bf16_round_np(o)
    # inverse RoPE on the last 64 dims at pos
    cs = []
    for pc in range(32):
        a = np.float32(pos) * invf[pc]
        cs.append((np.cos(a).astype(np.float32), np.sin(a).astype(np.float32)))
    out = o.copy()
    base = d - 64
    for hh in range(h):
        for pc in range(32):
            c, sn = cs[pc]
            i0, i1 = base + 2 * pc, base + 2 * pc + 1
            x0, x1 = o[hh, i0], o[hh, i1]
            y0 = (x0 * c + x1 * sn).astype(np.float32)
            y1 = (-x0 * sn + x1 * c).astype(np.float32)
            if model_bf16:
                y0 = bf16_round_np(np.array([y0], dtype=np.float32))[0]
                y1 = bf16_round_np(np.array([y1], dtype=np.float32))[0]
            out[hh, i0] = y0
            out[hh, i1] = y1
    return out


def pack_attn_case(pos, qh, win_bytes, win_rows, cmp_bytes, cmp_rows, sel, sink, invf,
                   ratio, flags, window=128, pad=None, heads=64, lat=512, rope_dim=64,
                   win_slots=128, win_stride=528, cmp_stride=288, src_layer=20,
                   softmax_scale=None, cmp_visible=0, n_sel=512):
    if pad is None:
        pad = ratio
    if softmax_scale is None:
        softmax_scale = float(1.0 / math.sqrt(512.0))
    # C++ driver layout: 14 u32 header words, then float softmax_scale, then
    # qh, win bytes, cmp bytes, sel[512], sink, invf[32].
    hdr = struct.pack("<14If",
                      pos, heads, lat, rope_dim, win_slots, n_sel, win_stride, cmp_stride,
                      src_layer, cmp_visible, flags, window, pad, cmp_rows,
                      np.float32(softmax_scale))
    return (hdr + floats_pack(qh) +
            np.ascontiguousarray(win_bytes, dtype=np.uint8).tobytes() +
            np.ascontiguousarray(cmp_bytes, dtype=np.uint8).tobytes() +
            np.ascontiguousarray(sel, dtype="<i4").tobytes() +
            floats_pack(sink, invf))


def unpack_attn_out(out, heads, lat, flags):
    status, rc = struct.unpack_from("<II", out, 0)
    off = 8
    oq_bytes = heads * lat * 2 if (flags & 1) else heads * lat
    oq = np.frombuffer(out, dtype=np.uint8, count=oq_bytes, offset=off).copy(); off += oq_bytes
    osz = 0 if (flags & 1) else heads * 16
    os_ = np.frombuffer(out, dtype=np.uint8, count=osz, offset=off).copy() if osz else None
    if flags & 1:
        vals = np.frombuffer(oq.tobytes(), dtype="<u2").astype(np.uint32)
        ob = (vals << 16).view(np.float32).reshape(heads, lat)
    else:
        ob = None
    return status, rc, ob, oq, os_


def check_gate4(drv: Driver, results: dict):
    rng = np.random.default_rng(414141)
    invf = ref_inv_freq(160000.0, 64, 65536, 16.0, 32, 1)
    scale = float(1.0 / math.sqrt(512.0))
    positions = [0, 1, 2, 127, 128, 129, 1023, 1024]
    cases_out = []
    max_err_all = 0.0
    max_self_all = 0.0
    for idx, pos in enumerate(positions):
        ratio = 2
        cmp_rows = 512
        # Q and both KV caches are BF16-representable values, as in the reference model.
        qh = bf16_round_np(rng.normal(0.0, 0.6, size=(64, 512)).astype(np.float32))
        win_f = rng.normal(0.0, 1.2, size=(128, 512)).astype(np.float32)
        cmp_f = rng.normal(0.0, 1.0, size=(cmp_rows, 512)).astype(np.float32)
        win_bytes, win_dec = ref_window_quant(win_f)
        cmp_bytes, cmp_dec = ref_fp4_e4m3_quant(cmp_f)
        # exact BF16 storage as the model's caches / sparse_attn inputs
        win_dec = bf16_round_np(win_dec)
        cmp_dec = bf16_round_np(cmp_dec)
        cmp_visible = (pos + 1) // ratio
        sel = np.full(512, -1, dtype=np.int32)
        valid = min(512, cmp_visible)
        if valid:
            chosen = np.sort(rng.choice(cmp_visible, size=valid, replace=False)) if cmp_visible > valid else np.arange(valid)
            sel[:valid] = chosen.astype(np.int32)
        sink = rng.normal(0.0, 0.5, size=(64,)).astype(np.float32)
        # also include a few out-of-range selection entries for non-padding slots in one case
        if pos == 129:
            sel[valid] = cmp_visible + 7  # >= cmp_visible: must be skipped like -1
        din = pack_attn_case(pos, qh, win_bytes, 128, cmp_bytes, cmp_rows, sel, sink, invf,
                             ratio, flags=1, pad=ratio)
        out = drv.run("attn", din)
        status, rc, ob_got, _, _ = unpack_attn_out(out, 64, 512, 1)
        assert status == 0 and rc == 0, f"csa_attn failed status={status} rc={rc} pos={pos}"
        ref_model = ref_attn_ob(pos, qh, win_dec, cmp_dec, sel, sink, invf, ratio, scale, True)
        ref_fp32 = ref_attn_ob(pos, qh, win_dec, cmp_dec, sel, sink, invf, ratio, scale, False)
        self_diff = float(np.max(np.abs(ref_model - ref_fp32)))
        err = float(np.max(np.abs(ob_got - ref_model)))
        max_out = float(np.max(np.abs(ref_model)))
        tol = max(2.0 * self_diff, 1e-9)
        assert err <= tol, (f"csa_attn pos={pos}: err={err:.3e} > 2*ref_self={tol:.3e} "
                            f"(self={self_diff:.3e})")
        max_err_all = max(max_err_all, err)
        max_self_all = max(max_self_all, self_diff)
        cases_out.append({"pos": pos, "ratio": ratio, "cmp_visible": cmp_visible,
                          "max_abs_err": err, "ref_bf16_vs_fp32_max": self_diff,
                          "tol": tol, "rows_valid": int(128 if pos >= 128 else pos + 1) + valid})
        print(f"  pos={pos:4d} visible={cmp_visible:3d} err={err:.2e} ref_self={self_diff:.2e} tol={tol:.2e} PASS")

    # all -1 selection, zero window rows -> expect exact zero output
    pos = 129
    ratio = 2
    qh = bf16_round_np(rng.normal(0.0, 1.0, size=(64, 512)).astype(np.float32))
    win_f = np.zeros((128, 512), dtype=np.float32)
    win_bytes, win_dec = ref_window_quant(win_f)
    win_dec = bf16_round_np(win_dec)
    cmp_f = rng.normal(0.0, 1.0, size=(512, 512)).astype(np.float32)
    cmp_bytes, cmp_dec = ref_fp4_e4m3_quant(cmp_f)
    cmp_dec = bf16_round_np(cmp_dec)
    sel = np.full(512, -1, dtype=np.int32)
    sink = rng.normal(0.0, 0.2, size=(64,)).astype(np.float32)
    din = pack_attn_case(pos, qh, win_bytes, 128, cmp_bytes, 512, sel, sink, invf, ratio, flags=1, pad=ratio)
    out = drv.run("attn", din)
    status, rc, ob_got, _, _ = unpack_attn_out(out, 64, 512, 1)
    assert status == 0 and rc == 0
    assert float(np.max(np.abs(ob_got))) == 0.0, "all -1 selection with zero window must give zeros"
    cases_out.append({"case": "all_minus_one_zero_window", "max_abs": 0.0})
    print("  all -1 selection / zero window: max_abs=0.00e+00 PASS")

    # dominant sink: sink increases denominator only -> identical numerator scaled down
    pos = 129
    qh = bf16_round_np(rng.normal(0.0, 0.5, size=(64, 512)).astype(np.float32))
    win_f = rng.normal(0.0, 0.8, size=(128, 512)).astype(np.float32)
    cmp_f = rng.normal(0.0, 0.8, size=(512, 512)).astype(np.float32)
    win_bytes, win_dec = ref_window_quant(win_f); win_dec = bf16_round_np(win_dec)
    cmp_bytes, cmp_dec = ref_fp4_e4m3_quant(cmp_f); cmp_dec = bf16_round_np(cmp_dec)
    cmp_visible = (pos + 1) // ratio
    sel = np.full(512, -1, dtype=np.int32)
    sel[:min(512, cmp_visible)] = np.arange(min(512, cmp_visible), dtype=np.int32)
    qh_dom = qh
    sink_norm = np.zeros((64,), dtype=np.float32)
    din_norm = pack_attn_case(pos, qh_dom, win_bytes, 128, cmp_bytes, 512, sel, sink_norm, invf, ratio, flags=1, pad=ratio)
    ob_norm = unpack_attn_out(drv.run("attn", din_norm), 64, 512, 1)[2]
    sink_dom = np.full((64,), 16.0, dtype=np.float32)
    din = pack_attn_case(pos, qh_dom, win_bytes, 128, cmp_bytes, 512, sel, sink_dom, invf, ratio, flags=1, pad=ratio)
    ob_got = unpack_attn_out(drv.run("attn", din), 64, 512, 1)[2]
    ref_model = ref_attn_ob(pos, qh_dom, win_dec, cmp_dec, sel, sink_dom, invf, ratio, scale, True)
    ref_fp32 = ref_attn_ob(pos, qh_dom, win_dec, cmp_dec, sel, sink_dom, invf, ratio, scale, False)
    self_diff = float(np.max(np.abs(ref_model - ref_fp32)))
    err = float(np.max(np.abs(ob_got - ref_model)))
    tol = max(2.0 * self_diff, 1e-9)
    assert err <= tol, f"dominant sink err={err} tol={tol}"
    norm_mag = float(np.max(np.abs(ob_norm)))
    dom_mag = float(np.max(np.abs(ob_got)))
    assert dom_mag < norm_mag * 1e-3, f"sink not dominant: {dom_mag} vs {norm_mag}"
    cases_out.append({"case": "dominant_sink", "max_abs_err": err, "ref_bf16_vs_fp32_max": self_diff,
                      "tol": tol, "sink_reduction": dom_mag / max(norm_mag, 1e-30)})
    print(f"  dominant sink: err={err:.2e} ref_self={self_diff:.2e} reduction={dom_mag/max(norm_mag,1e-30):.2e} PASS")

    # distinct source caches at the same position (same q/window/selection) must differ
    pos = 129
    outs_src = []
    qh_src = bf16_round_np(rng.normal(0.0, 0.5, size=(64, 512)).astype(np.float32))
    win_f_src = rng.normal(0.0, 0.7, size=(128, 512)).astype(np.float32)
    win_bytes_src, win_dec_src = ref_window_quant(win_f_src); win_dec_src = bf16_round_np(win_dec_src)
    sel_src = np.full(512, -1, dtype=np.int32)
    sel_src[:min(512, (pos + 1) // 2)] = np.arange(min(512, (pos + 1) // 2), dtype=np.int32)
    sink_src = rng.normal(0.0, 0.2, size=(64,)).astype(np.float32)
    for src_id in range(2):
        cmp_f = rng.normal(0.0, 1.4 if src_id == 0 else 0.9, size=(512, 512)).astype(np.float32)
        cmp_bytes, cmp_dec = ref_fp4_e4m3_quant(cmp_f); cmp_dec = bf16_round_np(cmp_dec)
        din = pack_attn_case(pos, qh_src, win_bytes_src, 128, cmp_bytes, 512, sel_src, sink_src, invf, 2,
                             flags=1, pad=2, src_layer=8 + src_id)
        ob_got = unpack_attn_out(drv.run("attn", din), 64, 512, 1)[2]
        ref_model = ref_attn_ob(pos, qh_src, win_dec_src, cmp_dec, sel_src, sink_src, invf, 2, scale, True)
        ref_fp32 = ref_attn_ob(pos, qh_src, win_dec_src, cmp_dec, sel_src, sink_src, invf, 2, scale, False)
        self_diff = float(np.max(np.abs(ref_model - ref_fp32)))
        err = float(np.max(np.abs(ob_got - ref_model)))
        tol = max(2.0 * self_diff, 1e-9)
        assert err <= tol
        outs_src.append(ob_got)
    assert float(np.max(np.abs(outs_src[0] - outs_src[1]))) > 1e-2, "different source caches gave same output"
    # negative control: source-0 output must fail the source-1 reference tolerance
    assert float(np.max(np.abs(outs_src[0] - ref_model))) > tol, "wrong-handoff negative control passed"
    cases_out.append({"case": "distinct_source_caches", "output_diff": float(np.max(np.abs(outs_src[0] - outs_src[1])))})
    print("  distinct source caches: outputs differ and match their own reference PASS")

    # ratio 1 at pos 128 (visible 129)
    pos = 128
    ratio = 1
    cmp_rows = 256
    qh = bf16_round_np(rng.normal(0.0, 0.5, size=(64, 512)).astype(np.float32))
    win_f = rng.normal(0.0, 0.7, size=(128, 512)).astype(np.float32)
    cmp_f = rng.normal(0.0, 0.8, size=(cmp_rows, 512)).astype(np.float32)
    win_bytes, win_dec = ref_window_quant(win_f); win_dec = bf16_round_np(win_dec)
    cmp_bytes, cmp_dec = ref_fp4_e4m3_quant(cmp_f); cmp_dec = bf16_round_np(cmp_dec)
    cmp_visible = (pos + 1) // ratio
    sel = np.full(512, -1, dtype=np.int32)
    v = min(512, cmp_visible)
    sel[:v] = np.arange(v, dtype=np.int32)
    sink = rng.normal(0.0, 0.2, size=(64,)).astype(np.float32)
    din = pack_attn_case(pos, qh, win_bytes, 128, cmp_bytes, cmp_rows, sel, sink, invf, ratio,
                         flags=1, pad=ratio)
    ob_got = unpack_attn_out(drv.run("attn", din), 64, 512, 1)[2]
    ref_model = ref_attn_ob(pos, qh, win_dec, cmp_dec, sel, sink, invf, ratio, scale, True)
    ref_fp32 = ref_attn_ob(pos, qh, win_dec, cmp_dec, sel, sink, invf, ratio, scale, False)
    self_diff = float(np.max(np.abs(ref_model - ref_fp32)))
    err = float(np.max(np.abs(ob_got - ref_model)))
    tol = max(2.0 * self_diff, 1e-9)
    assert err <= tol, f"ratio1 err={err} tol={tol}"
    cases_out.append({"pos": pos, "ratio": 1, "cmp_visible": cmp_visible,
                      "max_abs_err": err, "ref_bf16_vs_fp32_max": self_diff, "tol": tol})
    print(f"  ratio=1 pos=128 visible={cmp_visible} err={err:.2e} ref_self={self_diff:.2e} PASS")

    # fail closed on bad shapes
    bad_cases = []
    pos = 2
    qh = bf16_round_np(rng.normal(0.0, 0.5, size=(64, 512)).astype(np.float32))
    win_f = rng.normal(0.0, 0.5, size=(128, 512)).astype(np.float32)
    win_bytes, _ = ref_window_quant(win_f)
    cmp_f = rng.normal(0.0, 0.5, size=(512, 512)).astype(np.float32)
    cmp_bytes, _ = ref_fp4_e4m3_quant(cmp_f)
    sel = np.full(512, -1, dtype=np.int32)
    sink = rng.normal(0.0, 0.1, size=(64,)).astype(np.float32)
    # bad heads: prepare payload with 64-head outputs anyway by asking driver for bad header? For heads=32 driver allocates 32*512*2; header/arrays use 32 qh rows.
    qh32 = qh[:32].copy()
    din = pack_attn_case(pos, qh32, win_bytes, 128, cmp_bytes, 512, sel, sink[:32], invf, 2,
                         flags=1, pad=2, heads=32)
    out = drv.run("attn", din)
    status, rc, _, _, _ = unpack_attn_out(out, 32, 512, 1)
    assert status == 1 and rc == 1, f"bad heads did not fail closed: status={status} rc={rc}"
    bad_cases.append("heads != 64")
    # bad window stride
    din = pack_attn_case(pos, qh, win_bytes, 128, cmp_bytes, 512, sel, sink, invf, 2,
                         flags=1, pad=2, win_stride=500)
    # driver read win size 128*500 but we pass 128*528 bytes; driver reads only 128*500 from payload -> layout mismatch
    # build compact payload for stride 500
    win_short = np.ascontiguousarray(win_bytes[:, :500])
    hdr = struct.pack("<14If", pos, 64, 512, 64, 128, 512, 500, 288, 20, 0,
                      1, 128, 2, 512, np.float32(scale))
    din = (hdr + floats_pack(qh) + win_short.tobytes() +
           np.ascontiguousarray(cmp_bytes).tobytes() +
           np.ascontiguousarray(sel, dtype="<i4").tobytes() + floats_pack(sink, invf))
    out = drv.run("attn", din)
    status, rc, _, _, _ = unpack_attn_out(out, 64, 512, 1)
    assert status == 1 and rc == 1, f"bad win_stride did not fail closed: status={status} rc={rc}"
    bad_cases.append("win_stride < 528")
    # bad softmax_scale
    din = pack_attn_case(pos, qh, win_bytes, 128, cmp_bytes, 512, sel, sink, invf, 2,
                         flags=1, pad=2, softmax_scale=0.0)
    out = drv.run("attn", din)
    status, rc, _, _, _ = unpack_attn_out(out, 64, 512, 1)
    assert status == 1 and rc == 1, f"bad softmax_scale did not fail closed: status={status} rc={rc}"
    bad_cases.append("softmax_scale <= 0")
    cases_out.append({"case": "fail_closed", "rejected": bad_cases})
    print("  fail closed: " + ", ".join(bad_cases) + " PASS")

    results["gate4_attention"] = {
        "positions": positions,
        "cases": cases_out,
        "max_abs_error": max_err_all,
        "max_ref_bf16_vs_fp32": max_self_all,
        "inverse_rope_bf16_rounding": True,
    }
    print(f"PASS gate4 attention: {len(positions)} positions, max_err={max_err_all:.2e} "
          f"(max ref BF16-vs-fp32={max_self_all:.2e})")


# ---------------------------------------------------------------------------
# Extra ops: pool, idx_score, idx_select
# ---------------------------------------------------------------------------
def unpack_attn_split_out(out, heads, lat, flags):
    status, rc, status_ref, rc_ref = struct.unpack_from("<IIII", out, 0)
    off = 16
    oq_bytes = heads * lat * 2 if (flags & 1) else heads * lat
    split_oq = np.frombuffer(out, dtype=np.uint8, count=oq_bytes, offset=off).copy(); off += oq_bytes
    osz = 0 if (flags & 1) else heads * 16
    split_os = np.frombuffer(out, dtype=np.uint8, count=osz, offset=off).copy() if osz else None
    if osz: off += osz
    ref_oq = np.frombuffer(out, dtype=np.uint8, count=oq_bytes, offset=off).copy(); off += oq_bytes
    ref_os = np.frombuffer(out, dtype=np.uint8, count=osz, offset=off).copy() if osz else None
    if osz: off += osz
    nf = heads * lat
    pre_split = np.frombuffer(out, dtype="<f4", count=nf, offset=off).copy(); off += nf * 4
    pre_ref = np.frombuffer(out, dtype="<f4", count=nf, offset=off).copy(); off += nf * 4
    assert off == len(out), f"split output size mismatch {off} != {len(out)}"
    if flags & 1:
        so = np.frombuffer(split_oq.tobytes(), dtype="<u2").astype(np.uint32) << 16
        ro = np.frombuffer(ref_oq.tobytes(), dtype="<u2").astype(np.uint32) << 16
        ob_split = so.view(np.float32).reshape(heads, lat)
        ob_ref = ro.view(np.float32).reshape(heads, lat)
    else:
        ob_split = ob_ref = None
    return status, rc, status_ref, rc_ref, ob_split, ob_ref, pre_split, pre_ref, split_oq, ref_oq


def rel_l2_split(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))


def check_gate5(drv: Driver, results: dict):
    """Split-KV vj_ds41_csa_attn (wph=4) vs the single-WG reference at pos 5/64/256/512.

    Prequantisation fp32 attention output must match relL2 < 1e-5 (same metric as the verified
    vj_mla_splitkv port); BF16 output must agree up to the per-element BF16 rounding flips that
    the deterministic split reassociation can cause (reported, bounded by 1e-3 relL2).
    """
    rng = np.random.default_rng(515151)
    invf = ref_inv_freq(160000.0, 64, 65536, 16.0, 32, 1)
    scale = float(1.0 / math.sqrt(512.0))
    cases_out = []
    worst_rel = 0.0
    worst_bf_rel = 0.0
    clean_payloads = {}
    for pos in (5, 64, 256, 512):
        ratio = 2
        cmp_rows = 512
        qh = bf16_round_np(rng.normal(0.0, 0.6, size=(64, 512)).astype(np.float32))
        win_f = rng.normal(0.0, 1.2, size=(128, 512)).astype(np.float32)
        cmp_f = rng.normal(0.0, 1.0, size=(cmp_rows, 512)).astype(np.float32)
        win_bytes, _ = ref_window_quant(win_f)
        cmp_bytes, _ = ref_fp4_e4m3_quant(cmp_f)
        cmp_visible = (pos + 1) // ratio
        sel = np.full(512, -1, dtype=np.int32)
        valid = min(512, cmp_visible)
        if valid:
            chosen = np.sort(rng.choice(cmp_visible, size=valid, replace=False)) if cmp_visible > valid else np.arange(valid)
            sel[:valid] = chosen.astype(np.int32)
        sink = rng.normal(0.0, 0.5, size=(64,)).astype(np.float32)
        din = pack_attn_case(pos, qh, win_bytes, 128, cmp_bytes, cmp_rows, sel, sink, invf,
                             ratio, flags=1, pad=ratio)
        clean_payloads[pos] = din
        out = drv.run("attn_split", din)
        status, rc, sref, rref, ob_split, ob_ref, pre_split, pre_ref, _, _ = \
            unpack_attn_split_out(out, 64, 512, 1)
        assert status == 0 and rc == 0 and sref == 0 and rref == 0, \
            f"csa_attn_split pos={pos}: status={status}/{sref} rc={rc}/{rref}"
        rel = rel_l2_split(pre_split, pre_ref)
        bf_rel = rel_l2_split(ob_split, ob_ref)
        ndiff = int((ob_split.view(np.uint32) != ob_ref.view(np.uint32)).sum())
        bf_max = float(np.max(np.abs(ob_split - ob_ref)))
        assert rel < 1e-5, f"csa_attn_split pos={pos}: prequant relL2 {rel:.3e} >= 1e-5"
        assert bf_rel < 1e-3, f"csa_attn_split pos={pos}: BF16 relL2 {bf_rel:.3e} >= 1e-3"
        assert np.isfinite(pre_split).all(), f"csa_attn_split pos={pos}: non-finite prequant output"
        worst_rel = max(worst_rel, rel)
        worst_bf_rel = max(worst_bf_rel, bf_rel)
        cases_out.append({"pos": pos, "prequant_relL2": rel, "bf16_relL2": bf_rel,
                          "bf16_diff_elems": ndiff, "bf16_max_abs": bf_max})
        print(f"  split pos={pos:4d}: prequant relL2={rel:.2e} < 1e-5; "
              f"BF16 relL2={bf_rel:.2e} ({ndiff} elems differ, max {bf_max:.2e}) PASS")

    # Deliberate-corruption negative control: flip one compressed code byte in the pos=64 payload
    # and prove the split output no longer matches the clean reference.
    din = bytearray(clean_payloads[64])
    hdr_bytes = 14 * 4 + 4
    qh_bytes = 64 * 512 * 4
    win_bytes_n = 128 * 528
    corrupt_at = hdr_bytes + qh_bytes + win_bytes_n + 17
    din[corrupt_at] ^= 0x40
    out_bad = drv.run("attn_split", bytes(din))
    _, _, _, _, _, _, pre_bad, _, _, _ = unpack_attn_split_out(out_bad, 64, 512, 1)
    out_clean = drv.run("attn_split", clean_payloads[64])
    _, _, _, _, _, _, _, pre_clean_ref, _, _ = unpack_attn_split_out(out_clean, 64, 512, 1)
    bad_rel = rel_l2_split(pre_bad, pre_clean_ref)
    assert bad_rel > 1e-4, f"negative control: corrupted payload still matched (relL2 {bad_rel:.2e})"
    print(f"  negative control (flipped compressed code byte): relL2={bad_rel:.2e} > 1e-4 PASS")
    results["csa_split_parity"] = {"positions": [5, 64, 256, 512], "worst_prequant_relL2": worst_rel,
                                   "worst_bf16_relL2": worst_bf_rel, "cases": cases_out,
                                   "negative_control_relL2": bad_rel}

def check_pool(drv: Driver, results: dict):
    rng = np.random.default_rng(5050)
    dim = 512
    eps = 1e-20
    nw = rng.normal(0.8, 0.2, size=(dim,)).astype(np.float32)
    # ratio 1
    val = rng.normal(0.0, 1.0, size=(dim,)).astype(np.float32)
    gate = np.zeros(dim, dtype=np.float32)
    pool0 = np.zeros((2 * dim,), dtype=np.float32)
    din = struct.pack("<IIIf", 5, 1, dim, eps) + floats_pack(val, gate, nw, pool0)
    out = drv.run("pool", din)
    lat = np.frombuffer(out, dtype="<f4", offset=pool0.nbytes).copy()
    rstd = np.float32(1.0 / math.sqrt(float(np.mean(val.astype(np.float32) ** 2, dtype=np.float32)) + eps))
    ref = val * rstd * nw
    err = float(np.max(np.abs(lat - ref)))
    assert err <= 2e-5, f"pool ratio1 err={err}"

    # ratio 2 across 4 steps
    pool = np.zeros((2, 2, dim), dtype=np.float32)
    errs = []
    vals = rng.normal(0.0, 1.0, size=(4, dim)).astype(np.float32)
    gates = rng.normal(0.0, 1.0, size=(4, dim)).astype(np.float32)
    stored = {}
    for pos in range(4):
        din = struct.pack("<IIIf", pos, 2, dim, eps) + floats_pack(vals[pos], gates[pos], nw, pool.reshape(-1))
        out = drv.run("pool", din)
        pool = np.frombuffer(out, dtype="<f4", count=pool.size).reshape(2, 2, dim).copy()
        lat = np.frombuffer(out, dtype="<f4", count=dim, offset=pool.size * 4).copy()
        slot = pos % 2
        assert np.array_equal(pool[slot, 0], vals[pos]) and np.array_equal(pool[slot, 1], gates[pos])
        if (pos + 1) % 2 == 0:
            slots = [0, 1]
            gs = np.stack([gates[pos - 1], gates[pos]], axis=0)
            vs = np.stack([vals[pos - 1], vals[pos]], axis=0)
            mx = gs.max(axis=0, keepdims=True)
            w = np.exp(gs - mx)
            w = w / w.sum(axis=0, keepdims=True)
            pv = (w * vs).sum(axis=0).astype(np.float32)
            rstd = np.float32(1.0 / math.sqrt(float(np.mean(pv * pv, dtype=np.float32)) + eps))
            ref = pv * rstd * nw
            e = float(np.max(np.abs(lat - ref)))
            errs.append(e)
            assert e <= 3e-5, f"pool ratio2 pos={pos} err={e}"
    results["pool"] = {"ratio1_max_abs": err, "ratio2_max_abs": max(errs)}
    print(f"PASS pool: ratio1 max_abs={err:.2e}, ratio2 max_abs={max(errs):.2e}")


def check_score(drv: Driver, results: dict):
    rng = np.random.default_rng(6060)
    heads, dim = 32, 128
    n = 17
    iq = rng.normal(0.0, 0.5, size=(heads, dim)).astype(np.float32)
    ikey = rng.normal(0.0, 0.5, size=(n, dim)).astype(np.float32)
    iw = rng.normal(0.0, 0.4, size=(heads,)).astype(np.float32)
    din = struct.pack("<III", n, heads, dim) + floats_pack(iq, ikey, iw)
    out = drv.run("score", din)
    got = np.frombuffer(out, dtype="<f4", count=n).copy()
    dots = iq @ ikey.T  # [heads, n]
    ref = (np.maximum(dots, 0.0) * iw[:, None]).sum(axis=0) * np.float32(1.0 / 64.0)
    max_abs = float(np.max(np.abs(got - ref)))
    rel = max_abs / max(1e-6, float(np.max(np.abs(ref))))
    assert max_abs <= 2e-5 and rel <= 2e-5, f"idx_score max_abs={max_abs} rel={rel}"
    results["idx_score"] = {"max_abs": max_abs, "max_rel": rel}
    print(f"PASS idx_score: max_abs={max_abs:.2e} max_rel={rel:.2e}")


def ref_select(score, mask=None):
    n = len(score)
    if n == 0:
        return np.full(512, -1, dtype=np.int32)
    vals = score.astype(np.float32).copy()
    if mask is not None:
        vals[mask == 0] = -np.inf
    # deterministic tie break: score desc, lower index first
    order = np.lexsort((np.arange(n), -vals))[:min(512, n)]
    order = np.sort(order).astype(np.int32)
    out = np.full(512, -1, dtype=np.int32)
    out[:len(order)] = order
    return out


def ref_candidate_mask(score, bs=8, topk_blocks=2048):
    n = len(score)
    if n == 0:
        return np.zeros(0, dtype=np.uint8)
    nb = (n + bs - 1) // bs
    last = (n - 1) // bs
    bscores = np.empty(nb, dtype=np.float32)
    for b in range(nb):
        if b == last:
            bscores[b] = np.inf
        else:
            lo, hi = b * bs, min(n, (b + 1) * bs)
            bscores[b] = float(np.max(score[lo:hi]))
    k = min(topk_blocks, nb)
    order = sorted(range(nb), key=lambda b: (-float(bscores[b]), b))[:k]
    keep = set(b for b in order if bscores[b] > -np.inf)
    mask = np.zeros(n, dtype=np.uint8)
    for b in keep:
        mask[b * bs:min(n, (b + 1) * bs)] = 1
    return mask


def check_select(drv: Driver, results: dict):
    rng = np.random.default_rng(7070)
    sel_cases = 0
    def run_select(payload):
        out = drv.run("select", payload)
        fast = drv.run("select_fast", payload)
        assert fast == out, "idx_select_fast differs from idx_select"
        return out
    for n in (0, 1, 3, 512, 513, 640, 1024):
        for mode in range(4):
            if mode == 0:
                score = rng.normal(0.0, 1.0, size=(n,)).astype(np.float32)
            elif mode == 1:
                score = np.zeros(n, dtype=np.float32)
            elif mode == 2:
                score = rng.choice(np.array([-1.0, 0.0, 1.0], dtype=np.float32), size=n).astype(np.float32)
                score[::7] = -np.inf
            else:
                score = rng.normal(0.0, 5.0, size=(n,)).astype(np.float32)
            payload = struct.pack("<IIIII", n, 0, 8, 2048, 0) + floats_pack(score)
            out = run_select(payload)
            sel = np.frombuffer(out, dtype="<i4", count=512).copy()
            mask = (np.frombuffer(out, dtype=np.uint8, count=n, offset=512 * 4).copy()
                    if n else np.zeros(0, dtype=np.uint8))
            ref = ref_select(score)
            assert np.array_equal(sel, ref), f"select n={n} mode={mode} mismatch"
            assert not mask.any()
            sel_cases += 1

    # candidate build 2048 blocks of 8, newest block pinned
    n = 16484  # 2061 blocks -> drops 13 non-pinned blocks
    score = rng.normal(0.0, 1.0, size=(n,)).astype(np.float32)
    payload = struct.pack("<IIIII", n, 1, 8, 2048, 0) + floats_pack(score)
    out = run_select(payload)
    sel = np.frombuffer(out, dtype="<i4", count=512).copy()
    mask = np.frombuffer(out, dtype=np.uint8, count=n, offset=512 * 4).copy()
    ref = ref_select(score)
    ref_mask = ref_candidate_mask(score, 8, 2048)
    assert np.array_equal(sel, ref), "candidate-source sel should use unmasked scores"
    assert np.array_equal(mask, ref_mask), "L20 2048x8 candidate mask differs"
    last = (n - 1) // 8
    assert mask[last * 8:(last + 1) * 8].all(), "newest block not pinned"
    # top 2048 blocks include the 4-position tail block + 2047 full 8-position blocks
    expect_kept = 2047 * 8 + (n - last * 8)
    assert int(mask.sum()) == expect_kept, f"kept positions {int(mask.sum())} != {expect_kept}"
    sel_cases += 1

    # small candidate build with few blocks, plus level-two use mask
    n = 80
    score = np.zeros(n, dtype=np.float32)
    for b in range(10):
        score[b * 8] = float(b)  # block b score = b; newest block 9 pinned
    payload = struct.pack("<IIIII", n, 1, 8, 4, 0) + floats_pack(score)
    out = run_select(payload)
    sel = np.frombuffer(out, dtype="<i4", count=512).copy()
    mask = np.frombuffer(out, dtype=np.uint8, count=n, offset=512 * 4).copy()
    assert np.array_equal(mask, ref_candidate_mask(score, 8, 4)), "small candidate mask differs"
    assert np.array_equal(sel, ref_select(score))
    sel_cases += 1

    # level-two candidate mask use
    n = 640
    score = rng.normal(0.0, 1.0, size=(n,)).astype(np.float32)
    mask_in = (rng.random(n) < 0.3).astype(np.uint8)
    payload = struct.pack("<IIIII", n, 2, 8, 2048, 1) + floats_pack(score) + mask_in.tobytes()
    out = run_select(payload)
    sel = np.frombuffer(out, dtype="<i4", count=512).copy()
    assert np.array_equal(sel, ref_select(score, mask_in)), "level-two masked select differs"
    sel_cases += 1

    # all-hidden mask exercises -inf fill/tie ordering
    n = 600
    score = rng.normal(0.0, 1.0, size=(n,)).astype(np.float32)
    mask_zero = np.zeros(n, dtype=np.uint8)
    payload = struct.pack("<IIIII", n, 2, 8, 2048, 1) + floats_pack(score) + mask_zero.tobytes()
    out = run_select(payload)
    sel = np.frombuffer(out, dtype="<i4", count=512).copy()
    assert np.array_equal(sel, ref_select(score, mask_zero)), "all-hidden select differs"
    sel_cases += 1

    results["idx_select"] = {"cases": sel_cases, "candidate_2048x8": True, "level2_mask": True}
    print(f"PASS idx_select: {sel_cases} cases incl. 2048x8 candidate mask + level-2 mask (exact)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hsaco", default=os.path.join(ROOT, "vj_ds41_csa.hsaco"))
    ap.add_argument("--results-json", default="")
    ap.add_argument("--skip-gate", action="store_true", help="skip build/gate (use existing hsaco)")
    args = ap.parse_args()

    hsaco_paths = split_paths(args.hsaco)
    results = {"kernel": "vj_ds41_csa", "hsacos": [os.path.abspath(p) for p in hsaco_paths]}
    if not args.skip_gate:
        hsaco_paths = build_hsaco(args.hsaco)
    gate_info = run_strict_gate(hsaco_paths)
    results["strict_gate_passed"] = True
    results["disasm_checks"] = gate_info

    with tempfile.TemporaryDirectory(prefix="vj_csa_") as td:
        drv_bin = os.path.join(td, "test_ds41_csa_cpu")
        build_cpu_driver(drv_bin)
        drv = Driver(drv_bin, td)
        check_gate2(drv, results)
        check_gate3(drv, results)
        check_gate4(drv, results)
        check_gate5(drv, results)
        check_pool(drv, results)
        check_score(drv, results)
        check_select(drv, results)

    results["passed"] = True
    if args.results_json:
        with open(args.results_json, "w") as f:
            json.dump(results, f, indent=2)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
