"""Worker-loss safety: a failed worker with living descendants must never release a lease or count as success.
CPU only. Real child processes stand in for the engine; sysfs KFD and the kernel journal are mocked."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import vj_judge_rig as rig
from vj_judge import Reject

# Leader spawns a descendant. mode: 'group' stays in the leader's group and ignores SIGINT; 'escape' calls setsid.
CHILD = textwrap.dedent('''
    import os, signal, subprocess, sys, time
    mode, marker, leader_exit = sys.argv[1:4]
    code = "import os,signal,time,sys;signal.signal(signal.SIGINT,signal.SIG_IGN)\\n" \\
           "os.setsid() if sys.argv[1]=='escape' else None\\n" \\
           "open(sys.argv[2],'w').write(str(os.getpid()))\\n" \\
           "for _ in range(600):\\n" \
           "    if not os.path.exists(sys.argv[2]): break\\n" \
           "    time.sleep(.05)"
    subprocess.Popen([sys.executable, "-c", code, mode, marker])
    while not os.path.exists(marker): time.sleep(0.01)
    time.sleep(0.2)
    sys.exit(int(leader_exit))
''')


class Mocked(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.kfd = self.dir / 'kfd'
        self.kfd.mkdir()

        health = type('H', (), {'check': lambda s: None, 'journal_since': '@1', 'cards': [0]})()
        self.health = health
        for p in (patch.object(rig, 'KFD_PROC', self.kfd), patch.object(rig, 'kernel_log', return_value=False),
                  patch.object(rig, 'RELEASE_TIMEOUT', 0.5), patch.object(rig, 'DRAIN_SECONDS', 1),
                  patch.object(rig, 'journal_now', return_value='@1'), patch.object(rig, '_supervision', ())):
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        # Detached mock descendants exit when the private marker disappears.
        self.tmp.cleanup()

    def run_arm(self, mode, leader_exit=0):
        marker = self.dir / 'child.pid'
        cmd = [sys.executable, '-c', CHILD, mode, str(marker), str(leader_exit)]
        return rig.monitored(cmd, dict(os.environ), self.dir / 'arm', self.health, time.monotonic() + 30)

    def alive(self):
        pid = int((self.dir / 'child.pid').read_text())
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return Path(f'/proc/{pid}/stat').read_text().rsplit(') ', 1)[-1][0] != 'Z'


class MonitoredDescendants(Mocked):
    def test_same_group_descendant_is_killed_and_arm_rejected(self):
        with self.assertRaises(Reject):
            self.run_arm('group')
        time.sleep(0.2)
        self.assertFalse(self.alive())

    def test_escaped_descendant_holding_kfd_is_rejected(self):
        marker = self.dir / 'child.pid'
        orig = rig.wait_kfd_release

        def release(pid):
            while not marker.exists():
                time.sleep(0.01)
            (self.kfd / marker.read_text()).mkdir(exist_ok=True)  # escaped child registers with KFD
            return orig(pid)
        with patch.object(rig, 'wait_kfd_release', release), self.assertRaises(Reject) as cm:
            self.run_arm('escape')
        self.assertIn('KFD teardown unverified', str(cm.exception))

    def test_nonzero_leader_with_descendant_never_returns_success(self):
        with self.assertRaises(Reject):
            self.run_arm('group', leader_exit=3)
        self.assertFalse(self.alive())


class WorkerMain(Mocked):
    def worker(self, run_window):
        config = self.dir / 'config.json'
        config.write_text(json.dumps(dict(lease_deadline=time.monotonic() + 100)))
        with patch.object(rig, 'require_parent_window'), patch.object(rig, 'run_window', run_window):
            return rig.worker_main(config), config.parent / 'result.json'

    def test_unexpected_exception_is_reported_not_propagated(self):
        def boom(spec, out):
            raise RuntimeError('boom after launch')
        rc, result = self.worker(boom)  # hole: RuntimeError escapes worker_main, no result.json, no status
        self.assertNotEqual(rc, 0)
        self.assertEqual(json.loads(result.read_text())['status'], rig.ENV_BLOCKER)

    def test_cleanup_failure_after_primary_error_is_not_success(self):
        def run(spec, out):
            return rig.monitored([sys.executable, '-c', 'import time; time.sleep(60)'], dict(os.environ),
                                 out / 'x', type('H', (), {'check': lambda s: (_ for _ in ()).throw(Reject(rig.ENV_BLOCKER, 'hot')),
                                                            'journal_since': '@1', 'cards': [0]})(), time.monotonic() + 30)
        rc, result = self.worker(run)
        self.assertNotEqual(rc, 0)
        self.assertNotEqual(json.loads(result.read_text())['status'], 0)


class ParentSettle(Mocked):
    """finish_window: the parent's view after gpuq returns (the lease is already gone)."""

    def finish(self, rc, result=None):
        out = self.dir / 'rig'
        out.mkdir(exist_ok=True)
        if result is not None:
            (out / 'result.json').write_text(json.dumps(result))
        with patch.object(rig, 'check_journal'):
            return rig.finish_window(rc, out, '@1')

    def test_worker_killed_with_kfd_client_alive_is_blocker(self):
        (self.kfd / '4242').mkdir()
        with self.assertRaises(Reject) as cm:
            self.finish(-9)
        self.assertEqual(cm.exception.status, rig.ENV_BLOCKER)
        self.assertIn('KFD', str(cm.exception))

    def test_reported_success_with_kfd_client_alive_is_not_counted(self):
        (self.kfd / '4242').mkdir()
        with self.assertRaises(Reject):
            self.finish(0, dict(status=0, metrics=[1.0, 0.9, 1.0]))

    def test_worker_killed_after_result_is_not_counted(self):
        with self.assertRaises(Reject):
            self.finish(-9, dict(status=0, metrics=[1.0, 0.9, 1.0]))

    def test_unavailable_kfd_telemetry_fails_closed(self):
        with patch.object(rig, 'KFD_PROC', self.dir / 'missing'), self.assertRaises(Reject):
            self.finish(0, dict(status=0, metrics=[1.0, 0.9, 1.0]))

    def test_clean_success_passes_and_records_rc(self):
        result = self.finish(0, dict(status=0, metrics=[1.0, 0.9, 1.0]))
        self.assertEqual((result['status'], result['_rc']), (0, 0))


class LeaseBoundary(unittest.TestCase):
    def test_worker_loss_before_lease_return(self):
        # A detached grandchild must be gone before the queue command returns.
        # Use a private process so subreaper state never touches unittest itself.
        script = textwrap.dedent('''
            import os, sys, subprocess, signal
            from pathlib import Path
            import vj_judge, vj_judge_rig as rig
            root = Path(sys.argv[1])
            rig.KFD_PROC = root / 'clients'
            rig.RELEASE_TIMEOUT = 0.1
            rig.KFD_PROC.mkdir()
            def window(path):
                if sys.argv[3] == 'ok':
                    print('operator summary')
                    return 0
                if sys.argv[3] == 'drain':
                    subprocess.Popen([sys.executable, '-c',
                        'import time,pathlib,signal,sys; signal.signal(signal.SIGINT, lambda *_: sys.exit(0)); pathlib.Path("ready").touch(); time.sleep(3); pathlib.Path("undrained").touch()'],
                        start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    import time
                    while not (root / 'ready').exists(): time.sleep(.01)
                    return 0
                if sys.argv[3] == 'busy':
                    (rig.KFD_PROC / '51').mkdir()
                    return 0
                subprocess.Popen([sys.executable, '-c',
                    'import time,pathlib; time.sleep(.15); pathlib.Path("done").touch()'],
                    start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if sys.argv[3] == 'loss': os.kill(os.getpid(), signal.SIGKILL)
                return 0
            rig.worker_main = rig.operator_worker = window
            code = vj_judge.main([sys.argv[2], str(root / 'config.json')])
            if sys.argv[3] in ('loss', 'orphan') and not (root / 'done').exists(): sys.exit(71)
            sys.exit(code)
        ''')
        for flag in ('--_rig-window', '--_op-window'):
            for mode in ('orphan', 'loss', 'busy', 'ok', 'drain'):
                with self.subTest(flag=flag, mode=mode), tempfile.TemporaryDirectory() as tmp:
                    proc = subprocess.run([sys.executable, '-B', '-c', script, tmp, flag, mode],
                                          env=dict(os.environ, PYTHONPATH=str(Path(rig.__file__).parent)),
                                          cwd=tmp, timeout=6, stdout=subprocess.PIPE)
                    self.assertEqual(proc.returncode, 0 if mode == 'ok' else rig.ENV_BLOCKER)
                    if mode == 'ok':
                        self.assertEqual(proc.stdout, b'operator summary\n')
                    self.assertFalse((Path(tmp) / 'undrained').exists())


if __name__ == '__main__':
    unittest.main()