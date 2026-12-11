"""Exercise the v4 offline CLI with deliberately uneven and incomplete traces."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / 'tools/vj_xray.py'


def trace(directory, *, bad=False):
    dims = [dict(rank=r, ff_local=ff, vocab_local=100 * (r + 1))
            for r, ff in enumerate((160, 160, 192))]
    meta = dict(type='meta', tp=3, d=1024, hc=2, hc_rank=64, experts=16, sh_ff=128,
                n_gdn=0, n_gqa=0, n_moe=1, dense_w4=True, expert_w4=True, ranks=dims)
    ranks = []
    for r in range(3):
        wait = 101 if bad else 50
        ranks.append(dict(rank=r, aql_gap_sum_us=20, aql_gap_cnt=1, gpu_span_us=500,
                          bar_wait_sum_us=0, pcie_wait_sum_us=wait,
                          gdn=dict(total=0, ar_hcpost=0, ar_wait=0, bar_wait=0),
                          gqa=dict(total=0, ar_hcpost=0, ar_wait=0, bar_wait=0),
                          moe=dict(total=300, p23_topk_gu=100 + r * 25, p4_down=100 - r * 25,
                                   p5_ar_hcpost=100, ar_wait=wait, bar_wait=0),
                          head=dict(total=100, lm_gemv=100, bar_wait=0), bar_phases={}, moe_u=[4]))
    step = dict(type='step', M=1, accepted=0, wall_us=800, gpu_us=600, other_host_us=200, ranks=ranks)
    path = directory / 'raw.jsonl'
    write_trace(path, [meta, step, dict(type='summary', tokens=[1, 2], completion_tokens=2, tok_s=20)])
    return path


def write_trace(path, rows):
    path.write_text('\n'.join(map(json.dumps, rows)))


def run(*args):
    return subprocess.run([sys.executable, str(TOOL), *map(str, args)], text=True, capture_output=True)


class Xray(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.output = self.path / 'report.json'

    def analyze(self, raw, *opts):
        result = run('analyze', raw, '--out-json', self.output, *opts)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(self.output.read_text())

    def test_uneven_shards_use_their_own_bandwidth_and_preserve_residual(self):
        brief = self.path / 'brief.md'
        d = self.analyze(trace(self.path), '--out-brief', brief, '--card-bw', 800, 700, 800)
        phases = {x['phase']: x for x in d['phases']}
        p = phases['moe.p23_topk_gu']['per_rank']
        self.assertEqual([x['bytes'] for x in p], [737280, 737280, 884736])
        for rank in p:
            self.assertEqual(rank['achieved_gbps'], round(rank['bytes'] / (rank['time_us'] * 1000), 3))
        self.assertEqual(d['summary']['inside_span_residual_ms'], 0.08)
        self.assertEqual(d['summary']['outside_span_unassigned_ms'], 0.1)
        self.assertIsNone(d['summary']['l0_bytecode_ms'])
        self.assertIsNone(phases['gqa.qkv']['bytes_mb'])
        self.assertLess(brief.stat().st_size, 2048)
        self.assertRegex(brief.read_text(), r'BAR0_WAIT .*target ops/kernels/vj_vm_verify_straight.hip:\d+')

    def test_peer_wait_cannot_exceed_its_enclosing_phase(self):
        result = run('analyze', trace(self.path, bad=True))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('peer wait exceeds enclosing phase', result.stderr)
        observed = self.analyze(trace(self.path))
        bad = self.path / 'bad.json'
        row = next(x for x in observed['phases'] if x['phase'] == 'moe.p5_ar_hcpost')['per_rank'][0]
        row['peer_wait_us'] = row['time_us'] + 10
        bad.write_text(json.dumps(observed))
        diff = run('diff', self.output, bad)
        self.assertNotEqual(diff.returncode, 0)
        self.assertIn('exceeds enclosing phase', diff.stderr)

    def test_partition_cannot_exceed_group_total(self):
        raw = trace(self.path)
        rows = [json.loads(line) for line in raw.read_text().splitlines()]
        group = rows[1]['ranks'][0]['moe']
        group.update(p23_topk_gu=200, p4_down=200)
        write_trace(raw, rows)
        result = run('analyze', raw)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('exceeds enclosing group', result.stderr)

    def test_diff_rejects_rank_bandwidth_inconsistent_with_bytes(self):
        observed = self.analyze(trace(self.path))
        phase = next(x for x in observed['phases'] if x['phase'] == 'moe.p23_topk_gu')
        phase['per_rank'][1]['bytes'] = 1
        bad = self.path / 'bad.json'
        bad.write_text(json.dumps(observed))
        result = run('diff', self.output, bad)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('bandwidth is inconsistent', result.stderr)

    def test_missing_expert_layout_is_not_estimated(self):
        raw = trace(self.path)
        rows = [json.loads(line) for line in raw.read_text().splitlines()]
        del rows[0]['expert_w4']
        write_trace(raw, rows)
        phase = next(x for x in self.analyze(raw)['phases'] if x['phase'] == 'moe.p23_topk_gu')
        self.assertTrue(all(r['bytes'] is None and r['roofline_ms'] is None for r in phase['per_rank']))

    def test_summary_only_raw_decode_preserves_tokens_but_has_no_phase_samples(self):
        raw = trace(self.path)
        meta, _, summary = [json.loads(line) for line in raw.read_text().splitlines()]
        write_trace(raw, [meta, summary])
        report = self.analyze(raw)
        self.assertEqual(report['tokens'], [1, 2])
        self.assertEqual(report['summary']['steps_warm'], 0)
        self.assertIsNone(report['summary']['wall_step_ms'])
        self.assertIn('N/A', run('diff', self.output, self.output).stdout)

    def test_raw_m1_records_give_a_measured_amdahl_ranking(self):
        raw = trace(self.path)
        meta, _, summary = [json.loads(line) for line in raw.read_text().splitlines()]
        op = {'GridBar': 2.2, 'GemvQ8': 11.9, 'GemvQ4': 0.0, 'GemvSub4/IQ': 0.0, 'RouterTopK': 2.3, 'ActMul': 0.2,
              'MoeComb': 0.3, 'ArTile': 3.8, 'Norm/HC/Q': 12.9, 'Other': 23.5}
        def step(i, focus=0, sync=False, other=None, kinds=None):
            o = dict(op, Other=other if other is not None else op['Other'])
            return dict(type='m1', step=i, pos=5 + i, wall_us=90000.0 + (40000 if sync else 0), pre_us=1100.0,
                        gpu_us=88900.0 + (40000 if sync else 0), post_us=0.0 + 0 * i, launches=294,
                        moe_iq_launches=123, focus=focus, sync=sync, op_ms=o, kinds=kinds)
        steps = [step(0)]
        for i in range(1, 25):  # cycle: plain, GatedDelta (13), FlashDecodeGqa (5)
            slot = i % 3
            steps.append(step(i) if slot == 0 else
                         step(i, focus=13, other=15.0) if slot == 1 else step(i, focus=5, other=6.0))
        write_trace(raw, [meta, *steps, summary])
        brief = self.path / 'brief.md'
        report = self.analyze(raw, '--out-brief', brief)
        s = report['summary']
        m1 = s['raw_m1']
        self.assertEqual(s['wall_step_ms'], 90.0)
        self.assertEqual(m1['in_program_ms'], 57.1)
        self.assertEqual(m1['outside_program_ms'], 31.8)
        self.assertEqual(m1['other_ops_ms'], {'FlashDecodeGqa': 6.0, 'GatedDelta': 15.0})
        tags = {f['phase']: (f['tag'], f['evidence_ms']) for f in report['findings']}
        self.assertEqual(tags['m1.gpu_outside_program'], ('LAUNCH_BOUND', 31.8))
        self.assertEqual(tags['m1.op.Other.GatedDelta'], ('GDN_MIXER', 15.0))
        self.assertEqual(tags['m1.op.Other.FlashDecodeGqa'], ('ATTN_MIXER', 6.0))
        self.assertEqual(tags['m1.op.Other.unsplit'], ('UNTAGGED', 2.5))
        self.assertEqual(tags['m1.op.Gemv'], ('GEMV_STREAM', 11.9))
        self.assertEqual(tags['m1.op.Norm/HC/Q'], ('HC_EPILOGUE', 12.9))
        self.assertEqual(tags['m1.op.ArTile'], ('ALLREDUCE', 3.8))
        self.assertEqual(tags['m1.op.RouterTopK'], ('ROUTER', 2.3))
        self.assertEqual(tags['m1.op.GridBar'], ('LOW_WG_STALL', 2.2))
        self.assertLess(brief.stat().st_size, 2048)
        self.assertIn('Raw M=1: host pre 1.1 ms', brief.read_text())
        sys.path.insert(0, str(TOOL.parent))
        from vj_orchestrate import read_xray, select_next
        picked = select_next(TOOL.parents[1] / 'docs/specs', TOOL.parents[1], read_xray(self.output),
                             ['00_unblock_hy4_sub4_alignment'], 2.0)
        self.assertEqual((picked['task_id'], picked['tag'], picked['evidence_ms']),
                         ('08_moe_iq_fused_expert_launches', 'LAUNCH_BOUND', 31.8))
        self.assertAlmostEqual(picked['fraction'], 31.8 / 90.0, places=6)

    def test_serialized_steps_split_standalone_kernels_and_stay_out_of_the_wall(self):
        raw = trace(self.path)
        meta, _, summary = [json.loads(line) for line in raw.read_text().splitlines()]
        op = {'GemvQ8': 10.0, 'Other': 5.0}
        rows = [dict(type='m1', step=i, wall_us=50000.0, pre_us=1000.0, gpu_us=48000.0, post_us=1000.0, launches=10,
                     moe_iq_launches=4, focus=0, sync=False, op_ms=op, kinds=None) for i in range(6)]
        rows.append(dict(rows[0], step=6, wall_us=90000.0, gpu_us=88000.0, sync=True,
                         kinds={'vj_vm_moe_iq': [4, 25.0], 'vj_vm_ffn_block': [2, 40.0]}))
        write_trace(raw, [meta, *rows, summary])
        report = self.analyze(raw)
        self.assertEqual(report['summary']['wall_step_ms'], 50.0)
        tags = {f['phase']: (f['tag'], f['evidence_ms']) for f in report['findings']}
        self.assertEqual(tags['m1.launch.vj_vm_moe_iq'], ('LAUNCH_BOUND', 25.0))
        self.assertEqual(tags['m1.gpu_outside_rest'], ('AQL_GAP', 8.0))

    def test_raw_m1_host_time_cannot_exceed_wall(self):
        raw = trace(self.path)
        meta, _, summary = [json.loads(line) for line in raw.read_text().splitlines()]
        write_trace(raw, [meta, dict(type='m1', wall_us=10.0, pre_us=8.0, gpu_us=8.0, post_us=0.0), summary])
        result = run('analyze', raw)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('exceeds step wall time', result.stderr)


if __name__ == '__main__':
    unittest.main()
