#!/usr/bin/env python3
"""Offline tests for the Iron Rule host CPU/DDR4/PCIe/NVMe offload simulator."""
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import offload_model as om, registry

H, M = '3x_mi50_gfx906', 'ds41_giga_fitq_tp3'
MODEL_ID = 'ds41_giga_fitq_tp3'
HOST = registry.load_host_bundle(MODEL_ID, H)
HW, HOST_SPEC, MODEL = HOST.hw, HOST.host, HOST.model


def run_offload(*args, root=ROOT):
    proc = subprocess.run([sys.executable, '-B', root/'iron-rule', 'offload', *args],
                          capture_output=True, text=True, timeout=20)
    if proc.stderr:
        raise AssertionError(proc.stderr)
    return proc.returncode, json.loads(proc.stdout)


def sim(mode, frac, batch=1, overlap=False):
    return om.simulate_offload(HW, HOST_SPEC, MODEL, mode, frac, batch, overlap)


class ZeroOffload(unittest.TestCase):
    def test_0pct_matches_pure_gpu_all_modes(self):
        prof = om.active_profile(MODEL, 1)
        pure = om.pure_gpu_time_ms(HW, prof)
        expected_bytes = prof['routed_active'] + prof['dense_active_full']
        expected_ms = expected_bytes / (HW['aggregate_hbm_bw_gbs'] * 1e6)
        self.assertAlmostEqual(pure, expected_ms, places=9)
        for mode in om.MODES:
            for overlap in (False, True):
                with self.subTest(mode=mode, overlap=overlap):
                    out = sim(mode, 0.0, 1, overlap)
                    self.assertTrue(out['ok'])
                    self.assertEqual(out['status'], 'OK')
                    self.assertEqual(out['bottleneck'], 'HBM2_BOUND')
                    self.assertAlmostEqual(out['step_ms'], pure, places=12)
                    self.assertAlmostEqual(out['pure_gpu_ms'], pure, places=12)
                    self.assertAlmostEqual(out['speedup_vs_pure_gpu'], 1.0, places=12)
                    self.assertAlmostEqual(out['tok_s'], 1000.0 / pure, places=9)
                    t = out['times_ms']
                    self.assertEqual(t['cpu_offload_ms'], 0.0)
                    self.assertEqual(t['cpu_ddr4_bw_ms'], 0.0)
                    self.assertEqual(t['cpu_avx2_ms'], 0.0)
                    self.assertEqual(t['pcie_stream_ms'], 0.0)
                    self.assertEqual(t['nvme_ms'], 0.0)
                    self.assertEqual(t['sync_ms'], 0.0)
                    self.assertEqual(t['pipeline_fill_ms'], 0.0)
                    mem = out['memory']
                    self.assertEqual(mem['ram_used_bytes'], 0)
                    self.assertEqual(mem['nvme_used_bytes'], 0)
                    self.assertEqual(mem['tier_weights_placement_bytes']['ddr4_ram_bytes'], 0)
                    self.assertEqual(mem['tier_weights_placement_bytes']['nvme_bytes'], 0)
                    self.assertFalse(any(out['bottleneck_resources_ms'][k] > 0
                                         for k in ('DDR4_BW_BOUND', 'CPU_AVX2_BOUND',
                                                   'PCIE_H2D_BOUND', 'NVME_IO_BOUND')))

    def test_cli_zero_offload(self):
        rc, data = run_offload('--model', MODEL_ID, '--mode', 'cpu_moe',
                               '--offload-frac', '0', '--batch', '1')
        self.assertEqual(rc, 0)
        self.assertTrue(data['ok'])
        self.assertEqual(data['bottleneck'], 'HBM2_BOUND')
        self.assertAlmostEqual(data['tok_s'], 1000.0 / data['pure_gpu_ms'], places=9)
        self.assertAlmostEqual(data['step_ms'], data['pure_gpu_ms'], places=12)
        self.assertEqual(data['host_id'], 'host_cpu_ram_pcie')
        self.assertTrue(data['lock_verified'])
        self.assertEqual(len(data['summary_lines']), 5)


class CpuOffload(unittest.TestCase):
    def test_50pct_moe_cpu_ram_offload(self):
        prof = om.active_profile(MODEL, 1)
        R_total = prof['routed_total']
        R_active = prof['routed_active']
        out = sim('cpu_moe', 0.5, 1, overlap=False)
        self.assertTrue(out['ok'])
        self.assertEqual(out['bottleneck'], 'DDR4_BW_BOUND')
        mem = out['memory']
        self.assertEqual(mem['ram_used_bytes'], int(0.5 * R_total))
        self.assertEqual(mem['nvme_used_bytes'], 0)
        self.assertEqual(mem['tier_weights_placement_bytes']['hbm2_bytes'],
                         int(prof['backbone_bytes'] - 0.5 * R_total))
        self.assertEqual(mem['tier_weights_placement_bytes']['ddr4_ram_bytes'],
                         int(0.5 * R_total))
        # Each rank frees 0.5 * routed_total / 3 bytes of resident weights.
        base_used = [r['used'] for r in sorted(MODEL['resident_ledger']['ranks'],
                                                key=lambda r: r['rank'])]
        freed = 0.5 * R_total / 3
        for used, got in zip(base_used, mem['vram_used_bytes_per_rank']):
            self.assertAlmostEqual(got, used - freed, delta=1.0)
        self.assertTrue(all(got <= mem['vram_ceiling_bytes_per_gpu']
                            for got in mem['vram_used_bytes_per_rank']))
        t = out['times_ms']
        ddr4_ms = (0.5 * R_active) / (HOST_SPEC['host_cpu']['effective_ddr4_bw_gbs'] * 1e6)
        self.assertAlmostEqual(t['cpu_ddr4_bw_ms'], ddr4_ms, places=12)
        flops = 0.5 * prof['routed_flops']
        self.assertAlmostEqual(t['cpu_avx2_ms'],
                               flops / (HOST_SPEC['host_cpu']['effective_avx2_int8_gops'] * 1e6),
                               places=12)
        self.assertAlmostEqual(t['cpu_offload_ms'],
                               max(t['cpu_ddr4_bw_ms'], t['cpu_avx2_ms']) +
                               (t['pcie_d2h_act_us'] + t['pcie_h2d_out_us']) / 1000.0,
                               places=12)
        # GPU only holds 50% of routed active bytes + all dense bytes.
        self.assertAlmostEqual(out['physics']['gpu_resident_hbm_bytes'],
                               0.5 * R_active + prof['dense_active_full'], places=6)
        self.assertAlmostEqual(out['step_ms'],
                               t['gpu_work_ms'] + t['cpu_offload_ms'] + t['sync_ms'], places=12)
        self.assertAlmostEqual(out['tok_s'], 1000.0 / out['step_ms'], places=9)

    def test_cpu_overlap_overlaps_gpu_and_cpu(self):
        serial = sim('cpu_moe', 0.5, 1, overlap=False)
        overlap = sim('cpu_moe', 0.5, 1, overlap=True)
        self.assertEqual(overlap['bottleneck'], 'DDR4_BW_BOUND')
        self.assertAlmostEqual(
            overlap['step_ms'],
            max(serial['times_ms']['gpu_work_ms'], serial['times_ms']['cpu_offload_ms']) +
            serial['times_ms']['sync_ms'], places=12)
        self.assertLess(overlap['step_ms'], serial['step_ms'])
        self.assertGreater(overlap['tok_s'], serial['tok_s'])
        # At 70% offload (fits the 54.67 GiB budget) CPU runs that share of experts.
        prof = om.active_profile(MODEL, 1)
        full = sim('cpu_moe', 0.7, 1, overlap=True)
        self.assertTrue(full['ok'])
        self.assertAlmostEqual(full['physics']['cpu_flops'], 0.7 * prof['routed_flops'], places=6)
        self.assertAlmostEqual(full['physics']['gpu_flops'],
                               0.3 * prof['routed_flops'] + prof['dense_flops'], places=6)


class PcieStream(unittest.TestCase):
    def test_pcie_stream_to_gpu(self):
        prof = om.active_profile(MODEL, 1)
        out = sim('pcie_stream', 0.5, 1, overlap=False)
        self.assertTrue(out['ok'])
        self.assertEqual(out['bottleneck'], 'PCIE_H2D_BOUND')
        stream_bytes = 0.5 * prof['routed_active']
        h2d_ms = stream_bytes / (HOST_SPEC['pcie']['h2d_gbs_per_card'] * 1e6)
        t = out['times_ms']
        self.assertAlmostEqual(t['pcie_stream_ms'], h2d_ms, places=12)
        self.assertAlmostEqual(t['cpu_offload_ms'], 0.0)
        expected_gpu_hbm = 0.5 * prof['routed_active'] + prof['dense_active_full']
        expected_gpu = max(expected_gpu_hbm / (HW['aggregate_hbm_bw_gbs'] * 1e6),
                           (prof['routed_flops'] + prof['dense_flops']) /
                           (HW['compute_peaks_per_gpu']['dp4a_int8_tops'] * 1e12 * prof['tp']) * 1000.0)
        self.assertAlmostEqual(t['gpu_work_ms'], expected_gpu, places=12)
        self.assertAlmostEqual(out['physics']['gpu_resident_hbm_bytes'], expected_gpu_hbm, places=6)
        self.assertAlmostEqual(out['step_ms'],
                               t['gpu_work_ms'] + h2d_ms + t['sync_ms'], places=12)
        self.assertAlmostEqual(out['memory']['ram_used_bytes'],
                               0.5 * prof['routed_total'] +
                               out['memory']['host_staging_bytes'], delta=1.0)
        # Double buffer adds 2 chunks per GPU; chunks scale with active experts.
        self.assertGreater(out['memory']['gpu_buffer_bytes_per_rank'], 0)
        self.assertLess(out['memory']['gpu_buffer_bytes_per_rank'], 64 * 1024 * 1024)
        self.assertEqual(out['physics']['n_chunks'], math.ceil(prof['unique_experts'] * 0.5))

    def test_pcie_stream_overlap_double_buffer_formula(self):
        serial = sim('pcie_stream', 0.5, 1, overlap=False)
        over = sim('pcie_stream', 0.5, 1, overlap=True)
        self.assertEqual(over['bottleneck'], 'PCIE_H2D_BOUND')
        gpu = serial['times_ms']['gpu_work_ms']
        h2d = serial['times_ms']['pcie_stream_ms']
        n = over['physics']['n_chunks']
        expected_fill = min(h2d, gpu) / n
        self.assertAlmostEqual(over['times_ms']['pipeline_fill_ms'], expected_fill, places=12)
        self.assertAlmostEqual(over['step_ms'],
                               max(gpu, h2d) + expected_fill + over['times_ms']['sync_ms'],
                               places=12)
        self.assertLess(over['step_ms'], serial['step_ms'])
        self.assertGreater(over['tok_s'], serial['tok_s'])

    def test_hybrid_and_layer_split(self):
        prof = om.active_profile(MODEL, 1)
        hyb = sim('hybrid', 0.5, 1, overlap=True)
        self.assertTrue(hyb['ok'])
        self.assertEqual(hyb['mode'], 'hybrid')
        # Half of the 50% offload is CPU, half is PCIe stream.
        self.assertAlmostEqual(hyb['physics']['cpu_ddr4_bytes'], 0.25 * prof['routed_active'], places=3)
        self.assertAlmostEqual(hyb['physics']['streamed_bytes_per_step'],
                               0.25 * prof['routed_active'], places=3)
        self.assertIn(hyb['bottleneck'], ('DDR4_BW_BOUND', 'PCIE_H2D_BOUND'))
        self.assertAlmostEqual(
            hyb['step_ms'],
            max(hyb['times_ms']['gpu_work_ms'], hyb['times_ms']['pcie_stream_ms'],
                hyb['times_ms']['cpu_offload_ms']) + hyb['times_ms']['pipeline_fill_ms'] +
            hyb['times_ms']['sync_ms'], places=12)
        serial_hyb = sim('hybrid', 0.5, 1, overlap=False)
        self.assertLess(hyb['step_ms'], serial_hyb['step_ms'])

        split = sim('layer_split', 0.5, 1, overlap=True)
        self.assertTrue(split['ok'])
        self.assertEqual(split['memory']['ram_used_bytes'], int(0.5 * prof['backbone_bytes']))
        self.assertAlmostEqual(split['physics']['activation_bytes_per_step'],
                               0.5 * prof['n_layer'] * 1 * prof['d_model'] * 2, places=3)
        self.assertEqual(split['bottleneck'], 'DDR4_BW_BOUND')
        self.assertAlmostEqual(split['step_ms'],
                               max(split['times_ms']['gpu_work_ms'],
                                   split['times_ms']['cpu_offload_ms']) + split['times_ms']['sync_ms'],
                               places=12)


class NvmeAndCapacity(unittest.TestCase):
    def test_nvme_tier_physics_and_bottleneck(self):
        prof = om.active_profile(MODEL, 1)
        out = sim('nvme_tier', 0.5, 1, overlap=True)
        self.assertTrue(out['ok'])
        self.assertEqual(out['bottleneck'], 'NVME_IO_BOUND')
        t = out['times_ms']
        nvme_bytes = 0.5 * prof['routed_active']
        bw_ms = nvme_bytes / (HOST_SPEC['nvme']['effective_bw_gbs'] * 1e6)
        n_io = math.ceil(nvme_bytes / HOST_SPEC['nvme']['io_block_bytes'])
        iops_ms = n_io / HOST_SPEC['nvme']['effective_iops'] * 1000.0
        self.assertAlmostEqual(t['nvme_bw_ms'], bw_ms, places=9)
        self.assertAlmostEqual(t['nvme_iops_ms'], iops_ms, places=9)
        nvme_io_ms = max(bw_ms, iops_ms) + HOST_SPEC['nvme']['sync_4k_latency_us'] / 1000.0
        self.assertAlmostEqual(t['nvme_ms'], nvme_io_ms + nvme_bytes / (24.0 * 1e6), places=9)
        self.assertEqual(out['memory']['nvme_used_bytes'], int(0.5 * prof['routed_total']))
        self.assertEqual(out['memory']['tier_weights_placement_bytes']['ddr4_ram_bytes'], 0)
        self.assertGreater(t['nvme_ms'], 400.0)  # ~496 ms for 1.6 GB at 3.2 GB/s
        self.assertLess(out['tok_s'], 5.0)
        self.assertLess(out['speedup_vs_pure_gpu'], 1.0)
        # Overlap beats serial on the NVMe tier as well.
        serial = sim('nvme_tier', 0.5, 1, overlap=False)
        self.assertLess(out['step_ms'], serial['step_ms'])

    def test_ram_oom_rejection(self):
        usable = HOST_SPEC['system_ram']['usable_offload_bytes']
        R_total = om.active_profile(MODEL, 1)['routed_total']
        self.assertGreater(int(0.95 * R_total), usable)
        out = sim('cpu_moe', 0.95, 1, overlap=True)
        self.assertFalse(out['ok'])
        self.assertEqual(out['status'], 'REJECTED')
        self.assertEqual(out['bottleneck'], 'RAM_OOM')
        self.assertIn('exceeds usable offload budget', out['reject_reason'])
        self.assertIsNone(out['tok_s'])
        self.assertGreater(out['memory']['ram_used_bytes'], usable)
        # Boundary just below the budget succeeds; just above rejects.
        fit_frac = (usable * 0.999) / R_total
        self.assertTrue(sim('cpu_moe', fit_frac, 1, overlap=True)['ok'])
        over_frac = (usable + 1024) / R_total
        self.assertEqual(sim('cpu_moe', over_frac, 1, overlap=True)['bottleneck'], 'RAM_OOM')
        # Layer split at 100% needs the full backbone in RAM (> usable budget).
        self.assertEqual(sim('layer_split', 1.0)['bottleneck'], 'RAM_OOM')
        # CLI rejects with exit code 2 and crisp JSON.
        rc, data = run_offload('--model', MODEL_ID, '--mode', 'cpu_moe',
                               '--offload-frac', '0.95', '--batch', '1', '--overlap')
        self.assertEqual(rc, 2)
        self.assertFalse(data['ok'])
        self.assertEqual(data['status'], 'REJECTED')
        self.assertEqual(data['bottleneck'], 'RAM_OOM')
        self.assertIsNone(data['tok_s'])

    def test_vram_oom_rejection(self):
        # Corrupting the sealed model is not allowed; instead verify the VRAM ledger
        # catches a model copy whose resident high-water is already above ceiling.
        hw2 = json.loads((ROOT/'specs/hw'/f'{H}.json').read_text())
        for gpu in hw2['gpus']:
            gpu['vram_ceiling_bytes'] = 1_000_000_000  # 1 GB ceiling
        hw2['isa_constants']['vram_ceiling_bytes_per_gpu'] = 1_000_000_000
        out = om.simulate_offload(hw2, HOST_SPEC, MODEL, 'cpu_moe', 0.0, 1, False)
        self.assertFalse(out['ok'])
        self.assertEqual(out['bottleneck'], 'VRAM_OOM')
        self.assertEqual(out['status'], 'REJECTED')

    def test_cli_modes_batch_and_validation(self):
        for mode in ('cpu_moe', 'pcie_stream', 'hybrid', 'layer_split', 'nvme_tier'):
            rc, data = run_offload('--model', MODEL_ID, '--mode', mode,
                                   '--offload-frac', '0.5', '--batch', '12', '--overlap')
            self.assertEqual(rc, 0, data)
            self.assertTrue(data['ok'])
            self.assertEqual(data['batch'], 12)
            self.assertIsNotNone(data['bottleneck'])
            self.assertIn(data['bottleneck'], om.BOTTLENECK_TAGS + ('RAM_OOM', 'VRAM_OOM'))
            self.assertEqual(data['step_ms'], data['times_ms']['overlap_adjusted_total_ms'])
            self.assertEqual(data['tok_s'], data['batch'] * 1000.0 / data['step_ms'])
        rc, data = run_offload('--model', MODEL_ID, '--mode', 'cpu_moe',
                               '--offload-frac', '1.5', '--batch', '1')
        self.assertEqual((rc, data['status']), (1, 'INPUT_ERROR'))
        rc, data = run_offload('--model', MODEL_ID, '--mode', 'cpu_moe',
                               '--offload-frac', '0.5', '--batch', '0')
        self.assertEqual((rc, data['status']), (1, 'INPUT_ERROR'))
        with self.assertRaises(ValueError):
            sim('bogus', 0.5, 1)
        with self.assertRaises(ValueError):
            sim('cpu_moe', -0.01, 1)
        with self.assertRaises(ValueError):
            sim('cpu_moe', 0.5, 0)


class HostIntegrity(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(temp.cleanup)
        self.mirror = Path(temp.name)
        self.specs = self.mirror/'specs'
        shutil.copytree(ROOT/'specs', self.specs)
        for name in ('cli', 'engine'):
            shutil.copytree(ROOT/name, self.mirror/name, ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copyfile(ROOT/'vj-math', self.mirror/'iron-rule')

    def test_host_spec_tamper_rejected(self):
        path = self.specs/'hw'/'host_cpu_ram_pcie.json'
        doc = json.loads(path.read_text())
        doc['system_ram']['total_bytes'] = 10**15
        path.write_text(json.dumps(doc))
        rc, data = run_offload('--model', MODEL_ID, '--mode', 'cpu_moe',
                               '--offload-frac', '0.5', '--batch', '1', root=self.mirror)
        self.assertEqual((rc, data['status']), (3, 'TAMPERED_SPEC'))

    def test_host_spec_schema_validation(self):
        rc, data = run_offload('--model', MODEL_ID, '--mode', 'cpu_moe',
                               '--offload-frac', '0.0', '--batch', '1', root=self.mirror)
        self.assertEqual(rc, 0)
        lock = json.loads((self.specs/'LOCKFILE.json').read_text())
        self.assertIn('hw/host_cpu_ram_pcie.json', lock['files'])
        self.assertEqual(lock['file_count'], 19)

    def test_list_exposes_host_separately(self):
        rc, data = run_offload('--model', MODEL_ID, '--mode', 'cpu_moe',
                               '--offload-frac', '0.0', '--batch', '1')
        self.assertEqual(rc, 0)
        proc = subprocess.run([sys.executable, '-B', ROOT/'iron-rule', 'list'],
                              capture_output=True, text=True, timeout=20)
        listing = json.loads(proc.stdout)
        self.assertEqual(listing['hardware'], ['3x_mi50_gfx906'])
        self.assertEqual(listing['host'], ['host_cpu_ram_pcie'])
        self.assertEqual(listing['models'], [MODEL_ID, 'ds41_iq1m_tp3', 'nemochonk_nano_tp3',
                                          'qwen4_35b_a3b_udq4kxl_replica', 'qwen4_35b_a3b_udq4kxl_tp3'])


if __name__ == '__main__':
    unittest.main()
