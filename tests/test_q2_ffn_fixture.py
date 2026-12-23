#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Cross-language bit-exactness of the production Q2 routed FFN path (CPU only).

tools/repack_t3_to_q2.py ffn-fixture writes synthetic signed T3 banks (gate, up, down), the Python
`opt` quantiser's VJ_Q2G64 banks and exact-rational model outputs of vj_ds41_q2_gu_raw rows;
`bench_q2_ffn --fixture` must reproduce every Q2 byte with the C++ load-time repacker
(VJ_DS41_Q2_REPACK_AT_LOAD / vj_q2_overlay) and every GU row bit for bit with the CPU oracle the
silicon probe compares the GPU against. Also checks the Python quantiser invariants.
"""
import importlib.util
import json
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


def bench():
    for d in (os.environ.get('VJ_BUILD_DIR'), ROOT / 'build-gpu', ROOT / 'build-cpu'):
        if d and (pathlib.Path(d) / 'bench_q2_ffn').is_file():
            return pathlib.Path(d) / 'bench_q2_ffn'
    return None


class OptQuantiser(unittest.TestCase):
    def test_nearest_codes_and_not_worse_than_lloyd(self):
        rng = np.random.default_rng(4)
        w = (rng.standard_normal((64, 5120)) * 0.03).astype(np.float32)
        c, s = rq.quantize_q2_opt(w)
        cl, sl = rq.quantize_q2(w)
        e_opt = ((rq.dequant_q2(c, s) - w) ** 2).sum()
        e_lloyd = ((rq.dequant_q2(cl, sl) - w) ** 2).sum()
        self.assertLessEqual(e_opt, e_lloyd * (1 + 1e-9))
        lv = 2.0 * c.astype(np.float64) - 3.0
        sg = np.repeat(s.astype(np.float64), 64, axis=1)
        self.assertTrue(((np.abs(lv) == 3) == (np.abs(w.astype(np.float64)) > 2 * sg)).all())
        self.assertTrue(((lv < 0) == (w < 0)).all())

    def test_zero_group(self):
        c, s = rq.quantize_q2_opt(np.zeros((64, 64), np.float32))
        self.assertTrue((s.view(np.uint16) == 0).all())


class Fixture(unittest.TestCase):
    def test_cpp_matches_python(self):
        b = bench()
        if b is None:
            self.skipTest('bench_q2_ffn not built')
        with tempfile.TemporaryDirectory() as d:
            fx = pathlib.Path(d) / 'ffn.fx'
            rq.main(['ffn-fixture', '--out', str(fx), '--experts', '6', '--seed', '33'])
            out = subprocess.run([str(b), '--fixture', str(fx)], capture_output=True, text=True, timeout=600)
            self.assertEqual(out.returncode, 0, out.stderr)
            rep = json.loads(out.stdout)
            self.assertEqual(rep['fixture'], 'pass')
            self.assertEqual(rep['gu_rows_bit_exact'], 72)


if __name__ == '__main__':
    unittest.main()
