"""Offline tests: every command and hardware read is faked; nothing touches the real latch."""
import contextlib, io, json, subprocess, sys, time, unittest
from unittest import mock
import hold_diagnose as h

class T(unittest.TestCase):
    def run_it(self, *args, verdict='refused-unknown', problems=(), kernel='', monitor='Main process exited', cleared=0, mode='managed', tripped=False, swapped=False):
        self.moves = []; stats = [0]
        def fake(cmd, **k):
            c = list(cmd[2:] if cmd[0] == 'sudo' else cmd); o = ''; rc = 0
            if c[0] == 'stat': stats[0] += 1; o = '1000 8' if swapped and stats[0] > 1 else '1000 7'
            elif c[0] == 'cat': o = ''
            elif c[0] == 'ls': o = '\n'.join(f'HOLD.cleared-{int(time.time())-60*i}' for i in range(cleared))
            elif c[0] == 'mv': self.moves.append(c[-2:])
            elif c[:2] == ['gpuq', 'recover']: o = json.dumps(dict(verdict=verdict)); rc = 3; self.moves += [['recover']] if '--dry-run' not in c else []
            elif c[0] == 'gpuq': o = json.dumps(dict(mode=mode))
            elif c[0] == 'journalctl': o = (kernel or 'ok line') if '-k' in c else monitor
            return subprocess.CompletedProcess(cmd, rc, o, '')
        real = h.os.path.lexists
        with mock.patch.object(h.sp, 'run', fake), mock.patch.object(h, 'sample', lambda: list(problems)), mock.patch.object(h.time, 'sleep'), \
             mock.patch.object(h.os.path, 'lexists', lambda p: tripped if p == h.FLAGS[0] else real(p)), \
             mock.patch.object(sys, 'argv', ['x', *args]), contextlib.redirect_stdout(io.StringIO()) as o, contextlib.redirect_stderr(io.StringIO()):
            rc = h.main()
        return rc, json.loads(o.getvalue())
    def test_unknown_cause_healthy_releases(self):
        rc, r = self.run_it('--release'); self.assertEqual((rc, r['verdict'], r['reason']), (0, 'released', '(none given)')); self.assertEqual(len(self.moves), 1)
    def test_diagnose_only_never_moves(self):
        self.assertEqual(self.run_it()[0], 0); self.assertEqual(self.moves, [])
    def test_failures_block(self):
        for k in (dict(problems=['card 48 hot']), dict(kernel='amdgpu <pci-48>: ring comp timeout'), dict(kernel='x amdgpu: GPU reset begin!'), dict(monitor='quiet'), dict(cleared=3), dict(verdict='refused-unsafe')):
            with self.subTest(k): self.assertEqual(self.run_it('--release', **k)[0], 2); self.assertEqual(self.moves, [])
    def test_owner_yes_releases_after_failure(self):
        rc, r = self.run_it('--owner-approved', 'yes release it', verdict='refused-unsafe', problems=['stop flag'], tripped=True)
        self.assertEqual((rc, r['owner_approved'], r['verdict']), (0, 'yes release it', 'released')); self.assertEqual(len(self.moves), 2)
    def test_owner_yes_but_fault_still_live(self):
        self.assertEqual(self.run_it('--owner-approved', 'yes', problems=['hot'], mode='closed')[0], 2)
    def test_clearable_uses_audited_helper(self):
        self.assertEqual(self.run_it('--release', verdict='clearable')[0], 0); self.assertEqual(self.moves, [['recover']])
    def test_changed_hold_not_moved(self):
        with self.assertRaises(RuntimeError): self.run_it('--release', swapped=True)
        self.assertEqual(self.moves, [])
    def test_suspend_reset_is_not_a_fault(self):
        self.assertIsNone(h.KERNEL_BAD.search('kernel: amdgpu <pci-48>: GPU mode1 reset'))
if __name__ == '__main__': unittest.main()
