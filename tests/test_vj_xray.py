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


if __name__ == '__main__':
    unittest.main()
