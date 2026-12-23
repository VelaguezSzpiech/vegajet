"""Exercise the two real bench registries with real X-Ray selectors, without a GPU."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import vj_judge_shapes  # pyright: ignore[reportMissingImports]
import vj_xray_shapes  # pyright: ignore[reportMissingImports]


class BenchShapeFilters(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.binaries = {}
        for op, flags in [('vm_ops', ['-DVJ_TEST_VM_OPS_FILTER']), ('latent_attn', []),
                          ('moe_iq', ['-DVJ_TEST_MOE_IQ_FILTER'])]:
            binary = Path(temp.name) / op
            command = [*shlex.split(os.environ.get('CXX', 'c++')), '-std=c++17', '-Wall', '-Wextra', '-Werror',
                       '-ffunction-sections', '-fdata-sections', '-Wl,--gc-sections', '-I', str(ROOT), *flags,
                       str(ROOT / 'tests/test_bench_shape_filters.cpp'), '-o', str(binary)]
            result = subprocess.run(command, capture_output=True, text=True, timeout=30)
            if result.returncode:
                raise AssertionError(result.stderr)
            cls.binaries[op] = binary

    def bench(self, op, *args):
        return subprocess.run([self.binaries[op], 'fake-code-directory', *args], capture_output=True, text=True,
                              timeout=10)

    def test_xray_exact_selectors_round_trip_to_one_measured_identity(self):
        mla, ffn = 'vj_vm_mla_block', 'vj_vm_ffn_block'
        vm_shapes = [dict(opcode='GemvQ8Dp4a', kernel=mla, rows=rows, cols=cols)
                     for rows, cols in [(4096, 3072), (1536, 3072), (3072, 4096)]]
        vm_shapes += [dict(opcode='RmsF32', weighted=True, kernel=mla, rows=rows, cols=3072, canonical_q8_1=True)
                      for rows in [1, 4]]
        vm_shapes += [dict(opcode='QuantizeF32', dequant=True, kernel=ffn, rows=1, cols=cols, canonical_q8_1=True)
                      for cols in [3072, 1536]]
        vm_shapes += [dict(opcode='HcNorm', weighted=True, kernel=ffn, rows=4, cols=3072, canonical_q8_1=True),
                      dict(opcode='HcPost', kernel=ffn, rows=4, cols=3072, independent=True)]
        latent_shapes = [dict(opcode='LatentAttention', format='f16', kernel=mla, rank=512, rot=64, out_dim=256, heads=h,
                              tokens=t, window=w, ratio=r, sinks=sinks, sel=sel)
                         for h, t, w, r, sinks, sel in [(11, 73, 0, 1, False, False),
                                                       (22, 73, 0, 1, True, False),
                                                       (22, 600, 512, 1, True, False),
                                                       (11, 300, 0, 4, False, True)]]
        iq_shapes = [dict(opcode='GemvIqPacked', kernel=f'vj_vm_moe_iq_{ty}', flags=32768, type=ty,
                          k=k, rows=r, cols=c, experts=32, split_x=s, x_stride=c * 4 if s else 0)
                     for ty in (16, 22) for k, r, c, s in
                     [(16, 512, 1536, False), (16, 512, 1536, True), (8, 37, 768, True)]]
        # Observed rank geometry; expert IDs and input bytes remain synthetic.
        iq_shapes += [dict(M=1, opcode='GemvIqPacked', kernel=f'vj_vm_moe_iq_{ty}', flags=32769, type=ty,
                           k=16, rows=r, cols=c, experts=512, split_x=s, x_stride=c * 4 if s else 0)
                      for ty, r, c, s in [(16, 512, 1536, False), (22, 1536, 512, True)]]
        for shape in vm_shapes + latent_shapes + iq_shapes:
            op, _, _, selector = vj_xray_shapes._coverage(dict(shape=shape, granularity='descriptor'))
            with self.subTest(op=op, shape=shape):
                self.assertIsNotNone(selector)
                with tempfile.TemporaryDirectory() as tmp:
                    report = Path(tmp) / 'xray_shapes.json'
                    ignored = dict(op='moe_iq', shape={'rows': 512}, tier1_filter=None, wasted_ms=3)
                    report.write_text(json.dumps({'shapes': [ignored, dict(op=op, shape=shape, granularity='descriptor', tier1_filter=selector,
                                                                          wasted_ms=1)]}))
                    [(name, flag, expected)] = vj_judge_shapes.xray_shapes(report, {'vm_ops', 'latent_attn', 'moe_iq'})
                    self.assertEqual(name, op)
                run = self.bench(op, flag)
                self.assertEqual(run.returncode, 0, run.stderr)
                row, = [json.loads(line) for line in run.stdout.splitlines()]
                self.assertEqual({key: row[key] for key in selector}, selector)
                self.assertTrue(vj_judge_shapes.measured_shape([row], expected))
                self.assertTrue(vj_judge_shapes.measured_filter([row], flag))
                if op == 'moe_iq':
                    for bad in ([row, row], [dict(row, type=str(row['type']))], [dict(row, experts=511)]):
                        self.assertFalse(vj_judge_shapes.measured_filter(bad, flag, op))
                    self.assertFalse(vj_judge_shapes.measured_filter([row], '--shape=type=16,k=8', op))
                if op == 'latent_attn':
                    for key in ('ratio', 'rank', 'rot', 'out_dim'):
                        self.assertEqual(row[key], shape[key])
                    self.assertFalse(vj_judge_shapes.measured_shape([dict(row, ratio=99)], expected))

    def test_invalid_or_empty_selection_fails_without_emitting_shapes(self):
        for op, flags in [('moe_iq', ['--shape=type=16,k=8']), ('moe_iq', ['--shape=type=16']), ('moe_iq', ['--shape=experts=512']),
                          ('moe_iq', ['--shape=k=8,unknown=1']), ('vm_ops', ['--shape=']), ('vm_ops', ['--unknown=x']),
                          ('vm_ops', ['--shape=bogus=x']), ('vm_ops', ['--shape=case=does_not_exist']),
                          ('vm_ops', ['--shape=case=gemv_q8_4096x3072,kernel=vj_vm_ffn_block']),
                          ('vm_ops', ['--shape=case=gemv_q8_4096x3072,case=gemv_q8_4096x3072']),
                          ('latent_attn', ['--shape=heads=22,']), ('latent_attn', ['--shape=heads=22,,tokens=73']),
                          ('latent_attn', ['--shape=heads=11', '--shape=tokens=73']),
                          ('latent_attn', ['--shape=sinks=False']), ('latent_attn', ['--shape=heads=999'])]:
            with self.subTest(op=op, flags=flags):
                run = self.bench(op, *flags)
                self.assertNotEqual(run.returncode, 0)
                self.assertFalse(run.stdout)
                self.assertIn('shape', run.stderr)

    def test_unfiltered_and_partial_filters_return_all_matching_fixtures(self):
        for op, count in [('vm_ops', 11), ('latent_attn', 4), ('moe_iq', 6)]:
            with self.subTest(op=op):
                run = self.bench(op)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(len(run.stdout.splitlines()), count)
        run = self.bench('latent_attn', '--shape=heads=22')
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual([json.loads(line)['heads'] for line in run.stdout.splitlines()], [22, 22])

    def test_judge_does_not_accept_empty_or_duplicate_exact_evidence(self):
        shape = {'case': 'gemv_q8_4096x3072', 'kernel': 'vj_vm_mla_block'}
        flag = vj_judge_shapes.shape_filter(shape)
        self.assertFalse(vj_judge_shapes.measured_shape([], shape))
        self.assertFalse(vj_judge_shapes.measured_shape([shape, shape], shape))
        self.assertFalse(vj_judge_shapes.measured_filter([], flag))
        self.assertFalse(vj_judge_shapes.measured_filter([shape], '--shape=case=gemv_q8_4096x3072,case=gemv_q8_4096x3072'))
