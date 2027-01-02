# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only checks of the attention scorer's Q8_0 row and column cuts."""
from pathlib import Path
import json
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from hy41_chain_score import digest, load_isolated, matrix, view
from hy41_gate_score import position, save_summary, shift, shift_to_qk


class ChainScore(unittest.TestCase):
    def test_packed_shards(self):
        raw = np.random.default_rng(42).integers(256, size=(192, 8, 34), dtype='u1')
        header = SimpleNamespace(data_offset=32)
        tensor = SimpleNamespace(ggml_type=8, offset=64, dims=[256, 192], nbytes=raw.nbytes)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'matrix'
            path.write_bytes(bytes(96) + raw.tobytes())
            for columns in (False, True):
                shard = raw[:, 2:6] if columns else raw[64:]
                rows, blocks, _ = shard.shape
                packed = matrix(path, header, tensor, rows, blocks * 32, 64, columns)
                # Decode the q8s addresses one lane at a time, independently
                # of the vectorized transposes used by the scorer.
                for r in range(rows):
                    for j in range(blocks):
                        rec = ((r // 64) * (blocks // 2) + j // 2) * 4352
                        scale = rec + (r % 64) * 4 + j % 2 * 2
                        data = rec + 256 + j % 2 * 2048 + r % 64 * 16
                        got = np.r_[packed[scale:scale + 2], packed[data:data + 16],
                                    packed[data + 1024:data + 1040]]
                        self.assertTrue(np.array_equal(got, shard[r, j]))

    def test_summary_does_not_replace_complete_sweep_on_error(self):
        ref = dict(version='current', dump='launches', scores=[10, 11, 12])
        scores = {0: [0, 0, 0], 32: [-1, -2, -3]}
        core = {0: [5, 6, 7], 32: [3, 3, 3]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'summary.json'
            save_summary(path, ref, 100, scores, core, 3)
            before = path.read_bytes()
            self.assertEqual(json.loads(before)['core_us']['32'], [3, 3, 3])
            for broken in ({0: [0, 0, 0]}, {0: [0, 0, 0], 32: [-1]}):
                with self.assertRaises(ValueError):
                    save_summary(path, ref, 100, broken, core, 3)
                self.assertEqual(before, path.read_bytes())

    def test_isolated_variant(self):
        def load(path):
            return SimpleNamespace(kd=path.split(','))
        spec = 'values<values_v3=values_v3'
        self.assertEqual(load_isolated([spec], load)['values'][1], 'values_v3')
        for bad in ([spec, spec], [spec + ',other'], ['values<wrong=wrong'], ['values<values_v3=other']):
            with self.assertRaises(ValueError):
                load_isolated(bad, load)

    def test_window_split(self):
        a, b = bytearray(112), bytearray(208)
        struct.pack_into('<QI', a, 0, 4096, 2)
        struct.pack_into('<2I', a, 16, 16, 25)
        struct.pack_into('<II', b, 56, 22, 0)
        struct.pack_into('<3QI', b, 96, 8192, 4096, 16384, 88)
        for n in (1, 12, 28, 79):
            x, y = shift(a, b, n)
            self.assertEqual(struct.unpack_from('<I', x, 8), (3,))
            self.assertEqual(struct.unpack_from('<I', x, 24), (25 + n,))
            self.assertEqual(struct.unpack_from('<Q', x, 48), (8192,))
            self.assertEqual(struct.unpack_from('<Q', x, 80), (16384,))
            self.assertEqual(struct.unpack_from('<3QI', y, 96),
                             (8192 + n * 48 * 4352, 4096, 16384 + n * 256, 88 - n))
        for n in (-1, 80):
            with self.assertRaises(ValueError):
                shift(a, b, n)
        qk, moved = position(bytes(104), b, 1200)
        self.assertEqual(struct.unpack_from('<7I', moved, 64), (689, 512, 32, 2, 16, 6, 96))
        self.assertEqual(struct.unpack_from('<I', qk, 92), (1200,))
        struct.pack_into('<I', b, 60, 1)
        with self.assertRaises(ValueError):
            shift(a, b, 1)

    def test_gate_prefix_to_qk(self):
        for heads, sparse, early in [(22, 0, 32), (21, 0, 32), (11, 1, 0), (10, 1, 0)]:
            qk, core = bytearray(104), bytearray(208)
            struct.pack_into('<3I', qk, 88, heads, 100, sparse)
            struct.pack_into('<2I', core, 56, heads, sparse)
            struct.pack_into('<I', core, 200, 100)
            total = 4 * heads - early
            struct.pack_into('<2I3QI', core, 88, 42, sparse, 8192, 4096, 16384, total)
            for per in (1, 2):
                for n in range(0, total, per):
                    a, b, qg, cg = shift_to_qk(bytes(qk), bytes(core), n, per)
                    self.assertEqual(a[:104], qk)
                    self.assertEqual(struct.unpack_from('<3Q2I', a, 104), (8192, 4096, 16384, n, 0))
                    self.assertEqual(struct.unpack_from('<3QI', b, 96),
                                     (8192 + n * 48 * 4352, 4096, 16384 + n * 256, total - n))
                    self.assertEqual((qg, cg), (heads * 4 + 1 + n // per, 42 + sparse + total - n))
            for n in (-2, 1, total, total + 2):
                with self.assertRaises(ValueError):
                    shift_to_qk(bytes(qk), bytes(core), n)
            struct.pack_into('<I', qk, 92, 99)
            with self.assertRaises(ValueError):
                shift_to_qk(bytes(qk), bytes(core), 2)

    def test_boundary(self):
        memory = {4096: np.zeros(32, 'u1'), 8192: np.zeros(64, 'u1')}
        before = digest(memory)
        view(memory, (4127).to_bytes(8, 'little'), 0)[0] = 1
        self.assertNotEqual(before, digest(memory))
        for address in (0, 4095, 4128, 8256):
            with self.assertRaises(ValueError):
                view(memory, address.to_bytes(8, 'little'), 0)


if __name__ == '__main__':
    unittest.main()
