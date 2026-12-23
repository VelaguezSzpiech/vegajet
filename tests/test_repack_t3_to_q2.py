#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU tests for tools/repack_t3_to_q2.py (Rung 1 T3 -> VJ_Q2G64 repacker).

* layout: code placement bijection, pack/unpack bit-exact round trip, 2.25 bpw at K=5120;
* quantiser: codes are nearest-level for the stored FP16 scale, Lloyd search beats max/3,
  encode/decode MSE on Gaussian and on synthetic T3 sits at the 4-level scalar floor;
* exact math: Python oracle == float64 dequant within FP32 rounding, and (when the bench binary
  is built) Python T3 decode / Q2 oracle == the C++ device-replica oracle bit-for-bit.
Set VJ_Q2_PACK=<pack dir> to also decode one real T3 expert image (read-only).
"""
import importlib.util
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('repack_t3_to_q2', ROOT / 'tools' / 'repack_t3_to_q2.py')
rq = importlib.util.module_from_spec(spec)
sys.modules['repack_t3_to_q2'] = rq
spec.loader.exec_module(rq)


def bench_binary():
    for d in (os.environ.get('VJ_BUILD_DIR'), ROOT / 'build-gpu', ROOT / 'build-cpu'):
        if d and (pathlib.Path(d) / 'bench_q2_streamer').is_file():
            return pathlib.Path(d) / 'bench_q2_streamer'
    return None


class Layout(unittest.TestCase):
    def test_code_placement_bijection(self):
        bits = sorted(32 * rq.code_dword(j) + rq.code_shift(j) for j in range(64))
        self.assertEqual(bits, list(range(0, 128, 2)))

    def test_bpw_and_block(self):
        self.assertEqual(rq.block_bytes(5120), 92160)
        self.assertEqual(rq.bpw(5120), 2.25)
        self.assertAlmostEqual(rq.bpw(2304), 2.2778, places=4)  # 36 groups -> 5 scale packs (one padded)

    def test_round_trip(self):
        rng = np.random.default_rng(3)
        for k in (5120, 2304, 768):
            codes = rng.integers(0, 4, (128, k)).astype(np.uint8)
            scales = rng.uniform(1e-3, 1, (128, k // 64)).astype(np.float16)
            blob = rq.pack_q2(codes, scales)
            self.assertEqual(len(blob), 2 * rq.block_bytes(k))
            c2, s2 = rq.unpack_q2(blob, 128, k)
            self.assertTrue((c2 == codes).all())
            self.assertTrue((s2.view(np.uint16) == scales.view(np.uint16)).all())

    def test_single_weight_position(self):
        # weight j=16i+4q+b of row 5, group 3 lands in dword i at bit 8b+2q of [g][lane] in block 0
        codes = np.zeros((64, 5120), np.uint8)
        scales = np.ones((64, 80), np.float16)
        for j in (0, 1, 4, 17, 63):
            codes[:] = 0
            codes[5, 3 * 64 + j] = 3
            blob = rq.pack_q2(codes, scales)
            words = np.frombuffer(blob[:80 * 64 * 16], '<u4').reshape(80, 64, 4)
            nz = np.argwhere(words)
            self.assertEqual(nz.tolist(), [[3, 5, j >> 4]])
            self.assertEqual(int(words[3, 5, j >> 4]), 3 << (8 * (j & 3) + 2 * ((j >> 2) & 3)))


class Quantiser(unittest.TestCase):
    def test_codes_nearest_for_stored_scale(self):
        rng = np.random.default_rng(5)
        w = rng.standard_normal((64, 5120)).astype(np.float32)
        codes, scales = rq.quantize_q2(w)
        s = scales.astype(np.float64).repeat(64, 1)
        err = np.abs(w - (2.0 * codes - 3.0) * s)
        for alt in range(4):
            self.assertTrue((err <= np.abs(w - (2.0 * alt - 3.0) * s) + 1e-12).all())

    def test_gaussian_mse_floor(self):
        rng = np.random.default_rng(6)
        w = rng.standard_normal((128, 5120)).astype(np.float32)
        codes, scales = rq.quantize_q2(w)
        mse = float(((rq.dequant_q2(codes, scales) - w) ** 2).mean() / (w ** 2).mean())
        # Uniform 4-level optimum on N(0,1) is 0.1188 (global); per-64 scales do slightly better.
        self.assertGreater(mse, 0.09)
        self.assertLess(mse, 0.12)
        # Naive max/3 scaling is strictly worse.
        g = w.reshape(128, 80, 64)
        naive_s = (np.abs(g).max(-1) / 3).astype(np.float16)
        naive_c = rq._codes(g.astype(np.float64), naive_s.astype(np.float64)).reshape(128, 5120)
        naive = float(((rq.dequant_q2(naive_c, naive_s) - w) ** 2).mean() / (w ** 2).mean())
        self.assertLess(mse, naive)

    def test_synthetic_t3(self):
        raw = rq.synthetic_t3(128, 5120, 9)
        w = rq.t3_rotated(raw, 128, 5120)
        # T3 decode formula for one element, against syav::weight().
        q = rq.t3_unpack(raw[:len(raw) - 256], 128, 5120)
        s = np.frombuffer(raw[len(raw) - 256:], '<f2').astype(np.float32)
        ref = (np.float32(q[7, 1000]) - np.float32(32347 / 256)) * np.float32(0.02089974470436573) * s[7]
        self.assertEqual(np.float32(ref).view(np.uint32), w[7, 1000].view(np.uint32))
        codes, scales = rq.quantize_q2(w)
        rep = rq.evaluate(w, codes, scales, tokens=16)
        self.assertLess(rep['weight_rel_mse'], 0.12)
        self.assertGreater(rep['cosine'], 0.93)

    def test_zero_group(self):
        w = np.zeros((64, 5120), np.float32)
        codes, scales = rq.quantize_q2(w)
        self.assertTrue((scales == 0).all())
        self.assertTrue((rq.dequant_q2(codes, scales) == 0).all())

    def test_kl_proxy(self):
        y = np.random.default_rng(1).standard_normal((4, 100))
        self.assertEqual(rq.kl_proxy(y, y, 1.0), 0.0)
        self.assertGreater(rq.kl_proxy(y, y + 0.1 * np.random.default_rng(2).standard_normal(y.shape), 1.0), 0)
        self.assertAlmostEqual(rq.kl_proxy(y, y + 3.0, 1.0), 0.0, places=12)  # shift invariance


class ExactMath(unittest.TestCase):
    def test_python_oracle_vs_dequant(self):
        rng = np.random.default_rng(8)
        w = rng.standard_normal((64, 5120)).astype(np.float32) * 0.02
        codes, scales = rq.quantize_q2(w)
        x = rng.integers(-127, 128, 5120).astype(np.int8)
        act = rq.make_act(x)
        for r in (0, 17, 63):
            got = rq.q2_row_oracle(codes[r], scales[r], act, np.float32(1 / 127))
            ref = float((rq.dequant_q2(codes, scales)[r].astype(np.float64) * x).sum()) * float(np.float32(1 / 127))
            self.assertLess(abs(float(got) - ref), 1e-5 * max(1.0, abs(ref)))

    def test_round_f32(self):
        from fractions import Fraction
        for v in (1.0, 1 + 2 ** -24, 1 + 3 * 2 ** -25, -2.5e-30, 3.4e38):
            r = Fraction(v)
            self.assertEqual(float(rq._round_f32(r)), float(np.float32(v)))
        # tie to even: 1 + 2^-24 is halfway between 1 and 1 + 2^-23
        self.assertEqual(float(rq._round_f32(Fraction(1) + Fraction(1, 2 ** 24))), 1.0)

    @unittest.skipUnless(bench_binary(), 'bench_q2_streamer not built')
    def test_python_vs_cpp_bit_exact(self):
        with tempfile.TemporaryDirectory() as d:
            fx = pathlib.Path(d) / 'q2_oracle.bin'
            rq.main(['oracle-file', '--out', str(fx), '--blocks', '2', '--tiles', '32'])
            out = subprocess.run([str(bench_binary()), '--oracle', str(fx)], capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn('"oracle":"pass"', out.stdout)

    @unittest.skipUnless(os.environ.get('VJ_Q2_PACK'), 'VJ_Q2_PACK not set')
    def test_real_pack_expert(self):
        pack = rq.Pack(os.environ['VJ_Q2_PACK'])
        name = next(n for n in pack.entries if n.endswith('.ffn.experts.0.w1.weight'))
        raw, rows, cols = pack.t3(name)
        w = rq.t3_rotated(raw, rows, cols)[:256]
        codes, scales = rq.quantize_q2(w)
        rep = rq.evaluate(w, codes, scales, tokens=8)
        self.assertLess(rep['weight_rel_mse'], 0.125)


if __name__ == '__main__':
    unittest.main()
