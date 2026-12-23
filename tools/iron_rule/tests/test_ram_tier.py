#!/usr/bin/env python3
"""Offline tests of the RAM tier model: exact counts, independent simulation, measured data, refusals."""
import copy, json, math, random, subprocess, sys, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import ram_tier as rt, registry
M = 'ds41_iq1m_tp3'
S, _ = registry.load_ram(M)
CSV = ROOT.parents[1]/'main/work/iron/calib.csv'


def cli(*a, text=None):
    p = subprocess.run([sys.executable, '-B', ROOT/'iron-rule', *a], capture_output=True, text=True, input=text, timeout=60)
    return p.returncode, json.loads(p.stdout)


def prop(**k):
    return {**dict(id='x', before={'miss_rate': None}, after={'miss_rate': None}, evidence={}, refuted_if='gain below 100 us'), **k}


class Ram(unittest.TestCase):
    def test_probabilities_and_mean(self):
        for ch in ({}, {'miss_rate': .06}, {'cards_experts_per_layer': 0}, {'rows': 6}, {'rows': 128, 'miss_rate': .1}):
            c = rt.config(S, ch); d, u = rt.misses(S, c)
            self.assertAlmostEqual(math.fsum(d.values()), 1, places=9)
            miss = c['miss_rate'] if c['miss_rate'] is not None else 1-c['cards_experts_per_layer']/384
            self.assertAlmostEqual(math.fsum((a+b)*p for (a, b), p in d.items()), u*miss, places=5)

    def test_independent_simulation(self):
        """Draw six of 384 experts per layer and time every card by hand; must meet the closed form."""
        rnd = random.Random(7); n = 4000; total = 0.0
        c = S['defaults']; eps = S['fetch']
        for _ in range(n):
            for l in range(40):
                size = S['expert_bytes_by_layer'][l]; hot = [0.0]*3; cold = [0.0]*3; k = 0
                for e in rnd.sample(range(384), 6):
                    if e < 275:
                        for r in range(3): hot[r] += size/3
                    else:
                        k += 1
                        for r in range(3): cold[r] += size/9*((4, 2, 3) if e % 2 == 0 else (3, 2, 4))[r]
                dense = max(c['dense_bytes'][r]/40/(862e3, 863e3, 862e3)[r] for r in range(3))
                sp = (787e3, 811e3, 788e3) if k else (862e3, 863e3, 862e3)
                copy_t = eps['fixed_us']+eps['per_expert_us']*k+max(cold[r]/(14060, 7160, 14070)[r] for r in range(3)) if k else 0
                total += dense+max(copy_t, max(hot[r]/sp[r] for r in range(3)))+max(cold[r]/(862e3, 863e3, 862e3)[r] for r in range(3))+c['layer_overhead_us']
        self.assertAlmostEqual(total/n/rt.simulate(S, {'miss_rate': None})['step_us'], 1, delta=.004)

    def test_measured_fetches_held_out(self):
        if not CSV.exists(): self.skipTest('measurement not here')
        got = {}
        for line in CSV.read_text().splitlines():
            _, l, k, ev, _, *_, t = map(float, line.split(','))
            if int(l) % 2:
                a = got.setdefault(int(k), [0, 0]); a[0] += t
                a[1] += rt.fetch_us(S, S['expert_bytes_by_layer'][int(l)], int(ev), int(k-ev))
        self.assertEqual(sorted(got), [1, 2, 3, 4, 5, 6, 8, 12])
        for k, (real, model) in got.items():
            self.assertLess(abs(model/real-1), S['fetch']['max_error'], k)

    def test_old_average_was_too_fast(self):
        out = rt.simulate(S, {'layer_overhead_us': 0})
        self.assertGreater(out['parts_us']['waiting_for_ram'], .9*out['copied_bytes_per_step']/35.29e3)

    def test_monotone_and_limits(self):
        t = [rt.simulate(S, {'miss_rate': m})['step_us'] for m in (0, .05, .1, .3, 1)]
        self.assertEqual(t, sorted(t))
        self.assertEqual(rt.simulate(S, {'miss_rate': 0})['parts_us']['waiting_for_ram'], 0)
        self.assertLessEqual(rt.simulate(S)['step_us'], rt.simulate(S, {'overlap': False})['step_us'])

    def test_whole_steps_held_out(self):
        """Two texts neither the placement nor the overhead was made from; misses from ram-replay, times from the cards."""
        base = ROOT.parents[1]/'main/work/t28'
        if not base.exists(): self.skipTest('measurement not here')
        for text in ('test-code', 'test-prose'):
            miss = json.loads((base/f'late-{text}.json').read_text())['miss_rate']
            real = S['measured_parts']['whole_step_us'][text]
            self.assertLess(abs(rt.simulate(S, {'miss_rate': miss})['step_us']/real-1), .03, text)

    def test_memory(self):
        self.assertTrue(rt.simulate(S)['ok'])
        full = rt.simulate(S, {'cards_experts_per_layer': 290})
        self.assertFalse(full['ok']); self.assertIsNone(full['tok_s_upper_bound'])
        self.assertIn('RAM store', rt.simulate(S, {'cards_experts_per_layer': 230})['reject_reasons'][0])
        self.assertFalse(rt.simulate(S, {'extra_bytes': [3e9]*3})['ok'])

    def test_prove(self):
        ev = {'miss_rate': dict(label='MEASURED', source='routes')}
        good = rt.prove(S, prop(after={'miss_rate': .06}, evidence=ev))
        self.assertEqual(good['verdict'], 'PROVED'); self.assertFalse(good['promotion_authorized'])
        self.assertEqual(rt.prove(S, prop(after={'miss_rate': .06}))['verdict'], 'DISPROVED')
        self.assertEqual(rt.prove(S, prop(after={'miss_rate': .06}, evidence={'miss_rate': dict(label='ESTIMATE', source='x')}))['verdict'], 'HYPOTHESIS')
        self.assertEqual(rt.prove(S, prop())['verdict'], 'DISPROVED')
        self.assertEqual(rt.prove(S, prop(before={'miss_rate': .06}, after={'miss_rate': .0599}, evidence=ev))['verdict'], 'DISPROVED')
        self.assertEqual(rt.prove(S, prop(after={'miss_rate': None, 'rows': 6}, evidence={'rows': dict(label='MEASURED', source='x')}))['verdict'], 'DISPROVED')
        self.assertEqual(rt.prove(S, prop(after={'miss_rate': None, 'cards_experts_per_layer': 300}, evidence={'cards_experts_per_layer': dict(label='DERIVED', source='x')}))['verdict'], 'DISPROVED')

    def test_replay(self):
        place = [list(range(275)) for _ in range(40)]
        hit = rt.replay(S, dict(placement=place, routes=[[[0, 1, 2, 3, 4, 5]]*40]))
        self.assertEqual((hit['miss_rate'], hit['copy_us_mean']), (0, 0)); self.assertTrue(hit['ok'])
        one = rt.replay(S, dict(placement=place, routes=[[[0, 1, 2, 3, 4, 300]]*40]))
        self.assertAlmostEqual(one['copy_us_mean'], sum(rt.fetch_us(S, b, 1, 0) for b in S['expert_bytes_by_layer']))
        for bad in ([[[0, 1, 2, 3, 4, 4]]*40], [[[0, 1, 2, 3, 4, 384]]*40], [[[0, 1, 2, 3, 4, 5]]*39], []):
            with self.assertRaises(ValueError): rt.replay(S, dict(placement=place, routes=bad))

    def test_real_tokens(self):
        """T1 on the cards, never used for the fit: copied bytes must be exact, waits close."""
        base = ROOT.parents[1]/'main/work'
        if not (base/'iron/t1_trace.json').exists(): self.skipTest('measurement not here')
        import re
        real = [(int(b), int(w)/1e3) for b, w in re.findall(r'pos=\d+ greedy=\d+ requests=\d+ bytes=(\d+) wait_ns=(\d+)', (base/'t1/t1.log').read_text())]
        out = rt.replay(S, json.loads((base/'iron/t1_trace.json').read_text()), 0)
        self.assertEqual(out['copied_bytes_by_token'][1:], [b for b, _ in real][1:])
        # The first token also carries one expert that the start-up check copies.
        self.assertIn(real[0][0]-out['copied_bytes_by_token'][0], S['expert_bytes_by_layer'])
        # The engine's wait counter starts after it has launched the resident work (about 32 us per layer later),
        # the rule counts from the start of the copies: it must be above the counter, by no more than that.
        for (_, wait), t in zip(real, out['copy_us_by_token']):
            self.assertTrue(0 < t-wait < 45*40, (t, wait))
        self.assertLess(sum(out['copy_us_by_token'])/sum(w for _, w in real), 1.10)

    def test_reuse(self):
        place = [list(range(275)) for _ in range(40)]
        same = dict(placement=place, routes=[[[0, 1, 2, 3, 4, 300]]*40]*3)
        self.assertEqual([x > 0 for x in rt.replay(S, same, 0)['copied_bytes_by_token']], [True, False, False])
        full = rt.replay(S, same)  # 40 experts a token do not fit 36 slots: oldest-first never hits
        self.assertEqual(len(set(full['copied_bytes_by_token'])), 1); self.assertGreater(full['copied_bytes_by_token'][0], 0)
        self.assertEqual(full['context_tokens'], 1 << 20)
        for r, safe in enumerate(rt.lent_slots(S)):
            self.assertGreater(len(safe)*S['cache']['slot_bytes'][r], .9*S['memory']['context_bytes'][r])
        for bad in (-1, 1 << 21, 1.5):
            with self.assertRaises(ValueError): rt.replay(S, same, bad)

    def test_bad_input(self):
        for ch in ({'bandwidth': 99}, {'miss_rate': 1.1}, {'miss_rate': float('nan')}, {'rows': 0}, {'rows': True}, {'overlap': 1},
                   {'cards_experts_per_layer': 384, 'miss_rate': .1}, {'dense_bytes': [1, 2]}, {'layer_overhead_us': -1}):
            with self.assertRaises(ValueError, msg=ch): rt.simulate(S, ch)
        for k, v in (('resident_cut', [4, 3, 3]), ('h2d_gbs', [14, 0, 14]), ('expert_bytes_by_layer', [10]*40)):
            bad = copy.deepcopy(S); bad[k] = v
            with self.assertRaises(ValueError): rt.validate(bad)

    def test_commands(self):
        rc, out = cli('ram', '--model', M); self.assertEqual((rc, out['status'], out['lock_verified']), (0, 'BOUND', True))
        self.assertEqual(cli('ram', '--model', M, '--config', '-', text='{"cards_experts_per_layer":290}')[0], 2)
        rc, out = cli('offload', '--model', M, '--mode', 'pcie_stream', '--offload-frac', '0.28'); self.assertEqual(rc, 1); self.assertIn('ram-prove', out['error'])
        rc, out = cli('what-if', '--hw', '3x_mi50_gfx906', '--model', M, '--workload', 'raw_m1'); self.assertEqual((rc, out['status']), (2, 'NO_MEASURED_BASELINE'))
        self.assertNotEqual(cli('ram', '--model', 'ds41_giga_fitq_tp3')[0], 0)


if __name__ == '__main__':
    unittest.main()
