"""Offline shape synthesis and real task-packer integration."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_vj_xray import run, write_trace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import vj_xray  # pyright: ignore[reportMissingImports]


def m1(step, **fields):
    return dict(type='m1', step=step, wall_us=10000, pre_us=800, gpu_us=9000,
                post_us=200, **fields)


def sample(step, rank, slot, opcode, shape, us, size, **fields):
    return dict(type='m1_shape', step=step, rank=rank, launch=0, slot=slot,
                opcode=opcode, kernel='vj_vm_mla_block', shape=shape,
                time_us=us, bytes=size, **fields)


class ShapeSpecs(unittest.TestCase):
    def test_iq_fixture_identity_requires_matching_descriptor(self):
        import vj_xray_shapes as xr  # pyright: ignore[reportMissingImports]
        for ty in (16, 22):
            for k, rows, cols, split in [(16, 512, 1536, False), (16, 512, 1536, True), (8, 37, 768, True)]:
                identity = dict(type=ty, k=k, rows=rows, cols=cols, experts=32, split_x=split,
                                x_stride=cols * 4 if split else 0)
                shape = dict(identity, opcode='GemvIqPacked', kernel=f'vj_vm_moe_iq_{ty}', flags=32769)
                def selector(raw):
                    return xr._coverage(dict(granularity='descriptor', shape=raw))[3]
                with self.subTest(identity=identity):
                    self.assertEqual(selector(shape), identity)
                    for changes in (dict(experts=511), dict(kernel='vj_vm_moe_iq_17'), dict(flags=0),
                                    dict(x_stride=1), dict(extra=1), dict(split_x=int(split))):
                        self.assertIsNone(selector(dict(shape, **changes)))
                    for key in ('experts', 'x_stride', 'flags'):
                        self.assertIsNone(selector({k: v for k, v in shape.items() if k != key}))

    def setUp(self):
        # Keep writes inside the worktree when verifying the delegated task.
        scratch = tempfile.TemporaryDirectory(dir=os.environ.get('VJ_XRAY_TEST_TMPDIR'))
        self.addCleanup(scratch.cleanup)
        self.tmp = Path(scratch.name)
        self.specs = self.tmp / 'specs'

    def emit(self, records, *flags):
        raw = self.tmp / 'raw.jsonl'
        write_trace(raw, [dict(type='meta', tp=2), *records,
                          dict(type='summary', tokens=[1, 2], completion_tokens=2)])
        return run('analyze', raw, '--out-json', self.tmp / 'report.json',
                   '--emit-specs', self.specs, *flags)

    def pack(self, spec):
        path = self.tmp / 'TASK.md'
        packed = subprocess.run([sys.executable, str(ROOT / 'tools/vj_pack_task.py'),
                                 '--task', str(self.specs / spec), '--state-dir', str(self.tmp),
                                 '--output', str(path)], text=True, capture_output=True)
        self.assertEqual(packed.returncode, 0, packed.stderr)
        self.assertTrue(2048 <= path.stat().st_size <= 4096)
        return path.read_text()

    def test_exact_timing_asymmetric_roofline_and_dependency_pack(self):
        dims = dict(rows=64, cols=256, format='q8')
        attn = dict(heads=11, tokens=73, window=0, ratio=1, sinks=False, sel=False,
                    rank=512, rot=64, out_dim=128)
        result = self.emit([
            m1(0), sample(0, 0, 0, 3, dims, 4000, 800_000_000),
            sample(0, 1, 0, 3, dims, 2000, 900_000_000),
            sample(0, 0, 1, 14, attn, 1000, 80_000_000, producers=[[0, 0]]),
            m1(1, sync=True), sample(1, 0, 0, 3, dims, 8000, 800_000_000),
        ], '--card-bw', 800, 900)
        self.assertEqual(result.returncode, 0, result.stderr)
        gemv, latent = json.loads((self.tmp / 'xray_shapes.json').read_text())['shapes']
        self.assertEqual(gemv['shape'], {'M': 1, 'opcode': 'GemvQ8Dp4a',
                                         'kernel': 'vj_vm_mla_block', **dims})
        self.assertEqual((gemv['op'], gemv['wasted_ms'], gemv['wall_share'], gemv['hbm_fraction']),
                         ('vm_ops', 3.0, .4, .25))
        self.assertEqual(latent['fusion_chains'][0]['opcodes'], ['GemvQ8Dp4a', 'LatentAttention'])
        self.assertEqual(latent['op'], 'latent_attn')
        self.assertRegex(self.pack(latent['spec']), r'ops/kernels/vj_universal_vm.hip:\d+')
        self.assertIn('--op=vm_ops', self.pack(gemv['spec']))

    def test_exact_vm_benchmark_case_packs_a_filter_and_device_helper(self):
        result = self.emit([m1(0), sample(0, 0, 0, 3, dict(rows=4096, cols=3072, format='q8'),
                                         3000, 800_000_000)], '--card-bw', 800, 900)
        self.assertEqual(result.returncode, 0, result.stderr)
        row, = json.loads((self.tmp / 'xray_shapes.json').read_text())['shapes']
        self.assertEqual(row['tier1_filter'], {'case': 'gemv_q8_4096x3072', 'kernel': 'vj_vm_mla_block'})
        packed = self.pack(row['spec'])
        self.assertIn('--op-arg=--shape=case=gemv_q8_4096x3072,kernel=vj_vm_mla_block', packed)
        self.assertRegex(packed, r'ops/kernels/vj_universal_vm_gemv.hiph:\d+')

    def test_latent_selector_uses_the_bench_schema_not_abi_fields(self):
        shape = dict(heads=11, tokens=73, window=0, ratio=1, rank=512, rot=64, out_dim=256,
                     sinks=False, sel=False, format='f16')
        result = self.emit([m1(0), sample(0, 0, 1, 14, shape, 2000, 800_000_000)], '--card-bw', 800, 900)
        self.assertEqual(result.returncode, 0, result.stderr)
        row, = json.loads((self.tmp / 'xray_shapes.json').read_text())['shapes']
        self.assertEqual(row['tier1_filter'], dict(heads=11, tokens=73, window=0, sinks=False, sel=False))
        self.assertIn('--op-arg=--shape=heads=11,sel=false,sinks=false,tokens=73,window=0', self.pack(row['spec']))

    def test_legacy_measured_group_never_claims_descriptor_dimensions(self):
        result = self.emit([
            dict(type='m1_bytes', rank=r, rows=[['Other', 14, 'vj_vm_mla_block', 42, 900_000_000]])
            for r in range(2)
        ] + [m1(0, op_ms={'Other': 4.0}), m1(1, focus=14, op_ms={'Other': 4.0})],
                           '--card-bw', 900, 900)
        self.assertEqual(result.returncode, 0, result.stderr)
        row, = json.loads((self.tmp / 'xray_shapes.json').read_text())['shapes']
        self.assertEqual(row['granularity'], 'aggregate')
        self.assertNotIn('heads', row['shape'])
        self.assertEqual(row['wasted_ms'], 3.0)
        self.assertIn('--op=latent_attn', self.pack(row['spec']))

    def test_missing_evidence_and_bad_links_do_not_create_cards(self):
        dims = dict(rows=64, cols=256)
        invalid = self.emit([m1(0), sample(0, 0, 0, 3, dims, 200, 400, producers=[[0, 1]])])
        self.assertEqual(invalid.returncode, 2, invalid.stderr)
        self.assertIn('producer', invalid.stderr)
        result = self.emit([m1(0)])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads((self.tmp / 'xray_shapes.json').read_text())['shapes'], [])
        self.assertEqual(list(self.specs.glob('*.json')), [])

    def test_exact_shape_reports_split_limits_without_inventing_calibration(self):
        raw = self.tmp / 'raw.jsonl'
        write_trace(raw, [dict(type='meta', tp=1), m1(0),
                          sample(0, 0, 0, 3, dict(rows=4096, cols=3072), 3000, 800_000_000),
                          dict(type='summary', tokens=[1, 2], completion_tokens=2)])
        # Feed known static kernel metadata to exercise both thresholds, without requiring an HSACO toolchain.
        limits = {'vj_vm_mla_block': dict(text_bytes=24500, l1i_headroom_bytes=76,
                                          vgpr_count=61, vgpr_limit=64)}
        with patch.object(vj_xray, 'm1_kernel_limits', return_value=limits):
            report = vj_xray.analyze_trace(raw, self.tmp, self.tmp / 'gate',
                                           self.tmp / 'objdump', [])
        row, = report['executed_shapes']
        self.assertEqual(row['split_boundaries'][0]['flags'], ['L1I_BOXED', 'VGPR_CAPPED'])
        self.assertEqual(row['ceilings'], {'text_bytes': 24575, 'vgpr': 64})
        self.assertIsNone(row['hbm_fraction'])
        self.assertEqual(row['wasted_ms'], 0)
        vj_xray.write_shape_specs(report, self.specs, self.tmp)
        self.assertEqual(list(self.specs.glob('*.json')), [])

    def test_device_bucket_sample_uses_plain_wall_and_retains_untimed_descriptors(self):
        measured = dict(rows=4096, cols=3072, format='q8')
        untimed = dict(rows=17, cols=3072, format='q8')
        result = self.emit([
            m1(0), m1(1, sync=True, shape_sample=True), m1(2),
            sample(1, 0, 0, 3, measured, 4000, 800_000_000, timing='device_bucket'),
            sample(1, 0, 1, 3, untimed, None, 1000, timing=None),
            sample(1, 1, 0, 3, measured, 2000, 900_000_000, timing='device_bucket'),
        ], '--card-bw', 800, 900)
        self.assertEqual(result.returncode, 0, result.stderr)
        timed, inventory = json.loads((self.tmp / 'xray_shapes.json').read_text())['shapes']
        self.assertEqual((timed['wall_share'], timed['wasted_ms']), (.4, 3.0))
        self.assertIsNone(inventory['measured_ms'])
        self.assertIsNone(inventory['spec'])
