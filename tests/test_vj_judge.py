#!/usr/bin/env python3
"""CPU-only tests for the evaluation plane; no GPU or external service."""

import csv
import os
import json
from contextlib import chdir, closing
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))


class JudgeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.kfd_proc = Path(tmp.name)
        root = patch('vj_judge_rig.KFD_PROC', self.kfd_proc)
        root.start()
        self.addCleanup(root.stop)

    def test_foreign_client_or_missing_root_blocks_launch(self):
        import vj_judge_rig as rig
        from vj_judge import Reject
        client = self.kfd_proc / '789'
        client.mkdir()
        with tempfile.TemporaryDirectory() as tmp, patch.object(rig.subprocess, 'Popen') as launch:
            for reason in ('other KFD', 'process check unavailable'):
                with self.assertRaisesRegex(Reject, reason):
                    rig.monitored(['mock'], {}, Path(tmp) / 'arm', SimpleNamespace(check=lambda: None), float('inf'))
                if client.exists():
                    client.rmdir()
                    self.kfd_proc.rmdir()
            launch.assert_not_called()

    def test_wall_budget_limits_or_refuses_gpu_lease(self):
        from vj_judge import DEADLINE, Reject, lease_seconds  # pyright: ignore[reportMissingImports]

        self.assertEqual(lease_seconds(600), 600)
        now = time.monotonic()
        token = DEADLINE.set(now + 12.5)
        try:
            with patch('vj_judge.time.monotonic', return_value=now):
                self.assertEqual(lease_seconds(600), 11)
                self.assertEqual(lease_seconds(5), 5)
            with patch('vj_judge.time.monotonic', return_value=now + 11):
                with self.assertRaisesRegex(Reject, 'insufficient wall time'):
                    lease_seconds(600)
        finally:
            DEADLINE.reset(token)

    def test_isa_build_default_and_rocm_forwarding(self):
        import vj_judge  # pyright: ignore[reportMissingImports]
        with tempfile.TemporaryDirectory() as tmp:
            bulk = Path(tmp).resolve()
            gate = bulk / 'vj-universal/gpu-gate'
            rocm = bulk / 'rocm'
            with chdir(bulk), patch.dict('os.environ', {'DEV_BULK': str(bulk)}, clear=False):
                for key in ('VJ_ISA_BUILD', 'VEGAJET_ROCM_PATH'):
                    os.environ.pop(key, None)
                self.assertEqual(vj_judge.default_isa_build(), Path('build-gpu'))
                self.assertIsNone(vj_judge.rocm_path())
                gate.mkdir(parents=True)
                (gate / 'CMakeCache.txt').write_text(f'VEGAJET_ROCM_PATH:PATH={rocm}\n')
                self.assertEqual(vj_judge.default_isa_build(), gate)
                self.assertEqual(vj_judge.parser().parse_args(['--tier', '0']).isa_build, gate)
                self.assertEqual(vj_judge.parser().parse_args(['--tier', '0', '--isa-build', 'x']).isa_build, Path('x'))
                # The gate build's toolchain is forwarded to every child build and judge.
                self.assertEqual(vj_judge.clean_env()['VEGAJET_ROCM_PATH'], str(rocm))
                os.environ['VEGAJET_ROCM_PATH'] = str(bulk / 'explicit')
                self.assertEqual(vj_judge.clean_env()['VEGAJET_ROCM_PATH'], str(bulk / 'explicit'))
                # A build configured against another ROCm (e.g. the system default) is refused.
                build = bulk / 'other'
                build.mkdir()
                (build / 'build.ninja').write_text('')
                tool = bulk / 'tool'
                tool.write_text('')
                (build / 'CMakeCache.txt').write_text(
                    f'CMAKE_HOME_DIRECTORY:INTERNAL={bulk}\nVEGAJET_CPU_ONLY:BOOL=OFF\nVEGAJET_ROCM_PATH:PATH={rocm}\n'
                    f'VEGAJET_HIPCC:FILEPATH={tool}\nVEGAJET_LLVM_OBJDUMP:FILEPATH={tool}\n'
                    f'VEGAJET_OFFLOAD_BUNDLER:FILEPATH={tool}\n')
                with self.assertRaisesRegex(vj_judge.Reject, 'uses ROCm'):
                    vj_judge.configured(bulk, build, cpu=False)
                os.environ['VEGAJET_ROCM_PATH'] = str(rocm)
                vj_judge.configured(bulk, build, cpu=False)

    def test_ccache_is_shared_and_tier2a_selects_tests(self):
        import vj_judge  # pyright: ignore[reportMissingImports]
        with patch('vj_judge.shutil.which', return_value='/usr/bin/ccache'):
            env = vj_judge.ccache_env({'DEV_BULK': '/bulk', 'CCACHE_MAXSIZE': '5G'})
            self.assertEqual((env['CCACHE_DIR'], env['CCACHE_MAXSIZE'], env['CCACHE_NOHASHDIR'],
                              env['CCACHE_COMPILERCHECK']), ('/bulk/vj-universal/ccache', '5G', '1', 'content'))
            with tempfile.TemporaryDirectory() as tmp, patch('vj_judge.run', side_effect=vj_judge.Reject(4, 'stop')) as run:
                with self.assertRaises(vj_judge.Reject):
                    vj_judge.configured(Path(tmp), Path(tmp) / 'b', cpu=True, configure=True)
                self.assertIn('-DCMAKE_CXX_COMPILER_LAUNCHER=ccache', run.call_args.args[0])
        with patch('vj_judge.shutil.which', return_value=None):
            self.assertEqual(vj_judge.ccache_env({'DEV_BULK': '/bulk'}), {'DEV_BULK': '/bulk'})
        with patch.dict('os.environ', {}, clear=False):
            os.environ.pop('PYTHONDONTWRITEBYTECODE', None)
            self.assertEqual(vj_judge.clean_env()['PYTHONDONTWRITEBYTECODE'], '1')
        status = '!! tools/__pycache__/\n!! tests/x.pyc\n?? stray.txt\n M core/a.cpp'
        with patch('vj_judge.git', return_value=status):
            self.assertEqual(vj_judge.worktree_residue(Path('.')), ['?? stray.txt', ' M core/a.cpp'])
        with tempfile.TemporaryDirectory() as tmp:
            xfail = Path(tmp) / 'x.txt'
            xfail.write_text('')
            cmd = vj_judge.ctest_command(Path(tmp), xfail, 2, '^(a|b)$')
            self.assertEqual(cmd[cmd.index('--tests-regex') + 1], '^(a|b)$')

    def test_expired_second_arm_never_launches(self):
        import vj_judge_rig as rig
        from vj_judge import Reject
        with tempfile.TemporaryDirectory() as tmp, patch.object(rig.time, 'monotonic', return_value=2000), \
                patch.object(rig.subprocess, 'Popen') as launch:
            for deadline in (1900, 2000):
                with self.assertRaisesRegex(Reject, 'deadline passed before launch'):
                    rig.monitored(['engine'], {}, Path(tmp) / 'second', SimpleNamespace(check=lambda: None), deadline)
            launch.assert_not_called()

    def test_journal_anchor_publishes_only_complete_records(self):
        import vj_judge_rig as rig
        with tempfile.TemporaryDirectory() as tmp, patch.object(rig, '_journal_start', None):
            state = Path(tmp)
            anchor = state / 'rig-journal-start'
            def competing_writer(fd):
                self.assertFalse(anchor.exists())
                anchor.write_text('@1000\n')
            with patch.object(rig.os, 'fsync', side_effect=competing_writer):
                self.assertEqual(rig.bind_journal(SimpleNamespace(journal_since='@1001'), {}, state), '@1000')
            self.assertEqual(list(state.iterdir()), [anchor])
            self.assertEqual(anchor.read_text(), '@1000\n')

    def test_journal_anchor_distinguishes_delayed_parent_from_future_time(self):
        import vj_judge_rig as rig
        from vj_judge import Reject
        with tempfile.TemporaryDirectory() as tmp, patch.object(rig, '_journal_start', None), \
                patch.object(rig, 'journal_now', return_value='@1002'):
            state = Path(tmp)
            anchor = state / 'rig-journal-start'
            anchor.write_text('@1001\n')
            self.assertEqual(rig.bind_journal(SimpleNamespace(journal_since='@1000'), {}, state), '@1000')
            self.assertEqual(anchor.read_text(), '@1001\n')
            anchor.write_text('@1003\n')
            with self.assertRaisesRegex(Reject, 'journal anchor in future'):
                rig.bind_journal(SimpleNamespace(journal_since='@1000'), {}, state)

    def test_journal_anchor_survives_new_process_and_clock_fold(self):
        import vj_judge_rig as rig
        from vj_judge import Reject
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            with patch.object(rig, '_journal_start', None):
                first = rig.bind_journal(SimpleNamespace(journal_since='@1792889400'), {}, state)
            with patch.object(rig, '_journal_start', None):
                later = rig.bind_journal(SimpleNamespace(journal_since='@1792890600'), {}, state)
                self.assertEqual(later, first)
                self.assertEqual(first, '@1792889400')
            (state / 'rig-journal-start').write_text('invalid')
            with self.assertRaises(Reject):
                rig.bind_journal(SimpleNamespace(journal_since='@1792890600'), {}, state)

    def test_journal_window_cannot_advance_parent_bound(self):
        import vj_judge_rig as rig
        health = SimpleNamespace(journal_since='@1767258060')
        with patch.object(rig, '_journal_start', None):
            rig.bind_journal(health, {'journal_since': '@1767258000'})
            self.assertEqual(health.journal_since, '@1767258000')
            later = SimpleNamespace(journal_since='@1767258300')
            rig.bind_journal(later, {})
            self.assertEqual(later.journal_since, health.journal_since)

    def test_final_journal_rejects_late_fault_and_missing_log(self):
        import vj_judge_rig as rig
        from vj_judge import ENV_BLOCKER, Reject
        for outcome in (True, PermissionError('unreadable')):
            with self.subTest(outcome=outcome), patch.object(rig, 'kernel_log', side_effect=[outcome]) as scan:
                with self.assertRaises(Reject) as caught:
                    rig.check_journal('start', Path('final.log'))
                self.assertEqual(caught.exception.status, ENV_BLOCKER)
                scan.assert_called_once_with('start', Path('final.log'))

    def test_worker_deadline_includes_queue_delay(self):
        from vj_judge import Reject
        from vj_judge_rig import worker_deadline
        with patch('vj_judge_rig.time.monotonic', return_value=1040):
            self.assertEqual(worker_deadline(600, 1600), 1480)
            self.assertEqual(worker_deadline(600, 1800), 1520)
            with self.assertRaises(Reject):
                worker_deadline(600, 1160)

    @patch.dict(os.environ, {'GPUQ_TOKEN': 'mock-only'})
    @patch('vj_judge_rig.supervisor_chain', return_value=())
    def test_short_lease_refused_before_launch(self, _chain):
        from vj_judge import ENV_BLOCKER
        from vj_judge_rig import operator_worker
        with tempfile.TemporaryDirectory() as tmp, patch('vj_judge_rig.Health') as health, \
                patch('vj_judge_rig.subprocess.Popen') as launch:
            config = Path(tmp) / 'operator.json'
            for fields in ({'timeout': 120, 'lease_deadline': time.monotonic() + 120}, {'timeout': 600}):
                config.write_text(json.dumps({'cmd': ['mock'], 'journal_since': '@1000', **fields}))
                self.assertEqual(operator_worker(config), ENV_BLOCKER)
            health.assert_not_called()
            launch.assert_not_called()

    @patch.dict(os.environ, {'GPUQ_TOKEN': 'mock-only'})
    def test_worker_rejects_missing_supervisor_before_window(self):
        import vj_judge_rig as rig
        from vj_judge import ENV_BLOCKER
        with tempfile.TemporaryDirectory() as tmp, patch.object(rig, 'run_window', return_value=[]) as window:
            config = Path(tmp) / 'worker.json'
            config.write_text(json.dumps(dict(timeout=600, journal_since='@1000', lease_deadline=time.monotonic() + 600)))
            self.assertEqual(rig.worker_main(config), ENV_BLOCKER)
            window.assert_not_called()

    def test_supervisor_chain_refuses_reparent_and_reuse(self):
        import vj_judge_rig as rig
        from vj_judge import Reject
        links = {7: (6, 70), 6: (5, 60), 5: (4, 50), 4: (3, 40), 3: (2, 30)}
        with patch.object(rig.os, 'getpid', return_value=7), patch.object(rig.os, 'getsid', return_value=5), \
                patch.object(rig, 'process_link', side_effect=links.__getitem__):
            chain = rig.supervisor_chain([3, 30])
            with patch.object(rig, '_supervision', chain):
                rig.stop_checkpoint('healthy')
                for changed in ((2, 40), (3, 41)):
                    links[4] = changed
                    with self.assertRaises(Reject):
                        rig.stop_checkpoint('in window')

    def test_queue_requires_preflight_and_worker_lease(self):
        import vj_judge_rig as rig
        from vj_judge import Reject
        spec = dict(lease_deadline=600, journal_since='@1000')
        with patch.dict(os.environ, {'GPUQ_PREFLIGHT': 'off', 'GPUQ_TOKEN': 'mock-only'}), \
                patch.object(rig.shutil, 'which', return_value='gpuq'):
            with self.assertRaisesRegex(Reject, 'preflight'):
                rig.queue_command(Path(rig.ROOT), 600, ['mock'])
            with self.assertRaisesRegex(Reject, 'preflight'):
                rig.require_parent_window(spec)
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(Reject, 'lease token'):
                rig.require_parent_window(spec)

    @patch.dict(os.environ, {'GPUQ_TOKEN': 'mock-only'})
    @patch('vj_judge_rig.supervisor_chain', return_value=())
    def test_worker_defers_interrupt_until_child_is_owned(self, _chain):
        import signal
        import vj_judge_rig as rig
        from vj_judge import ENV_BLOCKER
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            for early in (True, False):
                handlers = {}
                def install(number, fn):
                    handlers[number] = fn
                def interrupt():
                    self.assertTrue(callable(handlers.get(sig)))
                    handlers[sig](sig, None)
                def spawn(*args, **kwargs):
                    interrupt()
                    return proc
                def stop(child, prefix, reason):
                    self.assertIs(child, proc)
                    child.returncode = 130
                    interrupt()
                proc = SimpleNamespace(pid=12345, returncode=None, poll=lambda: proc.returncode)
                health = SimpleNamespace(check=interrupt if early else lambda: None, journal_since='@1001')
                with self.subTest(sig=sig, early=early), tempfile.TemporaryDirectory() as tmp, \
                        patch.object(rig.signal, 'signal', side_effect=install), \
                        patch.object(rig.signal, 'getsignal', return_value=signal.SIG_DFL), \
                        patch.object(rig, 'Health', return_value=health), patch.object(rig, 'kernel_log', return_value=False), \
                        patch.object(rig, 'group_alive', return_value=False), patch.object(rig, 'stop', side_effect=stop) as drain, \
                        patch.object(rig.subprocess, 'Popen', side_effect=spawn) as launch, patch.object(rig.time, 'sleep'), \
                        patch.object(rig.os, 'killpg'):
                    config = Path(tmp) / 'worker.json'
                    config.write_text(json.dumps(dict(cmd=['mock'], timeout=600, journal_since='@1000',
                                                      lease_deadline=time.monotonic() + 600)))
                    self.assertEqual(rig.operator_worker(config), ENV_BLOCKER)
                    self.assertEqual(launch.call_count, int(not early))
                    self.assertEqual(drain.call_count, int(not early))
                    self.assertEqual(handlers[sig], signal.SIG_DFL)

    @patch.dict(os.environ, {'GPUQ_TOKEN': 'mock-only'})
    def test_worker_requires_parent_journal_before_health(self):
        import vj_judge_rig as rig
        from vj_judge import ENV_BLOCKER
        with tempfile.TemporaryDirectory() as tmp, patch.object(rig, 'Health') as health, \
                patch.object(rig, 'monitored', return_value=(0, '')) as launch, \
                patch.object(rig, 'run_window', return_value=[]) as window:
            config = Path(tmp) / 'worker.json'
            config.write_text(json.dumps(dict(cmd=['mock'], timeout=600, lease_deadline=time.monotonic() + 600)))
            for worker in (rig.worker_main, rig.operator_worker):
                with self.subTest(worker=worker.__name__):
                    self.assertEqual(worker(config), ENV_BLOCKER)
            health.assert_not_called()
            launch.assert_not_called()
            window.assert_not_called()

    @patch.dict(os.environ, {'GPUQ_TOKEN': 'mock-only'})
    @patch('vj_judge_rig.supervisor_chain', return_value=())
    def test_operator_worker_stops_on_in_window_health_violation(self, _chain):
        from vj_judge import ENV_BLOCKER, Reject
        from vj_judge_rig import operator_worker

        class HealthProbe:
            calls = 0

            def check(self):
                self.calls += 1
                if self.calls == 2:
                    raise Reject(ENV_BLOCKER, 'injected thermal violation')

        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / 'operator.json'
            config.write_text(json.dumps({'cmd': [sys.executable, '-c', 'import time; time.sleep(30)'], 'timeout': 125,
                                          'journal_since': '@1000', 'lease_deadline': time.monotonic() + 125}))
            probe = HealthProbe()
            with patch('vj_judge_rig.Health', return_value=probe), patch('vj_judge_rig.kernel_log', return_value=False):
                self.assertEqual(operator_worker(config), ENV_BLOCKER)
            self.assertEqual(probe.calls, 2)
            self.assertTrue(config.with_suffix('.stdout').is_file())

    @patch.dict(os.environ, {'GPUQ_TOKEN': 'mock-only'})
    @patch('vj_judge_rig.supervisor_chain', return_value=())
    def test_rig_stop_drains_with_sigint_and_records_why(self, _chain):
        from vj_judge import ENV_BLOCKER, Reject
        from vj_judge_rig import operator_worker

        class HealthProbe:
            calls = 0

            def check(self):
                self.calls += 1
                if self.calls == 3:
                    raise Reject(ENV_BLOCKER, 'injected telemetry failure')

        # the child exits 130 on SIGINT, the way the KFD runtime drains at an idle boundary
        child = ('import signal, sys, time\n'
                 'signal.signal(signal.SIGINT, lambda *a: sys.exit(130))\n'
                 'time.sleep(30)\n')
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / 'operator.json'
            config.write_text(json.dumps({'cmd': [sys.executable, '-c', child], 'timeout': 140,
                                          'journal_since': '@1000', 'lease_deadline': time.monotonic() + 140}))
            with patch('vj_judge_rig.Health', return_value=HealthProbe()), patch('vj_judge_rig.kernel_log', return_value=False):
                started = time.monotonic()
                self.assertEqual(operator_worker(config), ENV_BLOCKER)
            self.assertLess(time.monotonic() - started, 10)  # drained by SIGINT, no SIGKILL timeout
            stop_log = config.with_suffix('.stop').read_text()
            self.assertIn('GPU health check failed: injected telemetry failure', stop_log)
            self.assertNotIn('SIGKILL', stop_log)

    def test_rig_stop_kills_a_child_left_behind_by_the_group_leader(self):
        from vj_judge_rig import group_alive, stop
        # the leader exits on SIGINT; its child ignores SIGINT and must still be killed with the group
        leader = ('import signal, subprocess, sys, time\n'
                  'child = subprocess.Popen([sys.executable, "-c", "import signal, time; '
                  'signal.signal(signal.SIGINT, signal.SIG_IGN); print(1, flush=True); time.sleep(60)"], '
                  'stdout=subprocess.PIPE)\n'
                  'child.stdout.readline()\n'  # SIGINT is ignored from here on
                  'print(child.pid, flush=True)\n'
                  'signal.signal(signal.SIGINT, lambda *a: sys.exit(130))\n'
                  'time.sleep(60)\n')
        with tempfile.TemporaryDirectory() as tmp, patch('vj_judge_rig.DRAIN_SECONDS', 1.5):
            prefix = Path(tmp) / 'arm.json'
            proc = subprocess.Popen([sys.executable, '-c', leader], stdout=subprocess.PIPE, text=True,
                                    start_new_session=True)
            child = int(proc.stdout.readline())
            stop(proc, prefix, 'test')
            deadline = time.monotonic() + 5
            while group_alive(proc.pid) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertFalse(group_alive(proc.pid))
            self.assertIn('SIGKILL', prefix.with_suffix('.stop').read_text())
            with self.assertRaises(ProcessLookupError):
                os.kill(child, 0)

    def test_rig_monitor_rejects_kernel_fault_after_zero_exit(self):
        from vj_judge import ENV_BLOCKER, Reject
        from vj_judge_rig import monitored
        healthy = SimpleNamespace(check=lambda: None)
        cmd = [sys.executable, '-c', 'import os,pathlib; pathlib.Path(os.environ["VEGAJET_DISPATCH_LOG"]).write_text("E rank=0 seq=1\\n")']
        fault = 'kernel: amdgpu: [gfxhub0] no-retry page fault (src_id:0 ring:24)'
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / 'capture.json'
            journal = subprocess.CompletedProcess([], 0, fault + '\n' + 'amdgpu: idle\n' * 401, '')
            with patch('vj_judge_rig.subprocess.run', return_value=journal):
                with self.assertRaises(Reject) as caught:
                    monitored(cmd, dict(os.environ), prefix, healthy, time.monotonic() + 10)
            self.assertEqual(caught.exception.status, ENV_BLOCKER)
            self.assertIn(fault, prefix.with_suffix('.kernel.log').read_text())
            self.assertTrue(prefix.with_suffix('.dispatch.log').exists())

    def test_journal_keeps_partial_output_on_failure(self):
        from vj_judge import Reject
        from vj_judge_rig import kernel_log
        result = subprocess.CompletedProcess([], 1, 'partial context\n', 'access denied')
        with tempfile.TemporaryDirectory() as tmp, patch('vj_judge_rig.subprocess.run', return_value=result):
            path = Path(tmp) / 'arm.kernel.log'
            with self.assertRaises(Reject):
                kernel_log('offline', path)
            self.assertEqual(path.read_text(), result.stdout)
            self.assertIn(result.stderr, path.with_suffix('.status').read_text())

    def test_unknown_group_still_gets_grace_and_escalation(self):
        import signal
        import vj_judge_rig as rig
        from vj_judge import Reject
        proc = SimpleNamespace(pid=12345, returncode=0, poll=lambda: 0, wait=lambda timeout: 0)
        now = [0.0]
        sent = []
        def sleep(seconds):
            now[0] += seconds
            if len(sent) == 1 and now[0] == 0.1:
                raise KeyboardInterrupt()
        with tempfile.TemporaryDirectory() as tmp, patch.object(rig.subprocess, 'Popen', return_value=proc), \
                patch.object(rig, 'group_alive', side_effect=OSError('unknown group')), \
                patch.object(rig.os, 'killpg', side_effect=lambda pid, sig: sent.append((sig, now[0]))), \
                patch.object(rig.time, 'monotonic', side_effect=lambda: now[0]), \
                patch.object(rig.time, 'sleep', side_effect=sleep), patch.object(rig, 'kernel_log', return_value=False):
            with self.assertRaisesRegex(Reject, 'unknown group'):
                rig.monitored(['mock'], {}, Path(tmp) / 'arm', SimpleNamespace(check=lambda: None), float('inf'))
        self.assertEqual([sig for sig, _ in sent], [signal.SIGINT, signal.SIGKILL])
        self.assertGreaterEqual(sent[1][1] - sent[0][1], rig.DRAIN_SECONDS)

    def test_monitor_cleanup_errors_retain_evidence(self):
        import signal
        from vj_judge import Reject, ENV_BLOCKER
        from vj_judge_rig import monitored
        proc = SimpleNamespace(pid=12345, returncode=0, poll=lambda: 0, wait=lambda timeout: 0)
        for failure in ('stop', 'group_alive', 'unlink'):
            for primary in (False, True):
                with self.subTest(failure=failure, primary=primary), tempfile.TemporaryDirectory() as tmp:
                    prefix = Path(tmp) / 'arm'
                    dispatch = prefix.with_suffix('.dispatch.log')
                    dispatch.write_text('E rank=0 seq=1\n')
                    health = SimpleNamespace(check=unittest.mock.Mock(side_effect=[
                        None, Reject(ENV_BLOCKER, 'original health error') if primary else None]))
                    denied = PermissionError('denied')
                    with patch('vj_judge_rig.subprocess.Popen', return_value=proc), \
                            patch('vj_judge_rig.group_alive', return_value=failure == 'stop',
                                  side_effect=denied if failure == 'group_alive' else None), \
                            patch('vj_judge_rig.stop', side_effect=denied), \
                            patch('vj_judge_rig.os.killpg') as fallback, \
                            patch('vj_judge_rig.DRAIN_SECONDS', 0), \
                            patch.object(Path, 'unlink', side_effect=denied), \
                            patch('vj_judge_rig.kernel_log', return_value=False) as journal:
                        with self.assertRaisesRegex(Reject, 'original health error' if primary else 'denied') as caught:
                            monitored(['mock'], {}, prefix, health, float('inf'))
                    self.assertEqual(caught.exception.status, ENV_BLOCKER)
                    if failure == 'stop':
                        fallback.assert_called_once_with(proc.pid, signal.SIGKILL)
                    self.assertEqual(journal.call_count, 2)
                    self.assertEqual(journal.call_args.args[1], prefix.with_suffix('.settled.kernel.log'))
                    self.assertTrue(dispatch.exists())
                    self.assertTrue(prefix.with_suffix('.inflight.txt').exists())
                    if not primary or failure != 'unlink':
                        self.assertIn('denied', prefix.with_suffix('.cleanup.log').read_text())

    def test_teardown_barrier_requires_disappearance(self):
        from vj_judge import Reject
        from vj_judge_rig import wait_kfd_release
        with patch('vj_judge_rig.os.stat', side_effect=[object(), FileNotFoundError()]), \
                patch('vj_judge_rig.os.listdir', return_value=[]), \
                patch('vj_judge_rig.time.monotonic', side_effect=[0, 0, 0.1]), \
                patch('vj_judge_rig.time.sleep') as sleep:
            self.assertEqual(wait_kfd_release(12345), 0.1)
            sleep.assert_called_once_with(0.1)
        with patch('vj_judge_rig.os.stat', side_effect=PermissionError('denied')):
            with self.assertRaises(PermissionError):
                wait_kfd_release(12345)
        with patch('vj_judge_rig.os.stat', return_value=object()), \
                patch('vj_judge_rig.time.monotonic', side_effect=[0, 10]):
            with self.assertRaisesRegex(Reject, 'still registered'):
                wait_kfd_release(12345)

    def test_teardown_rejects_missing_root_and_remaining_peer(self):
        from vj_judge import Reject
        from vj_judge_rig import wait_kfd_release
        with patch('vj_judge_rig.os.stat', side_effect=FileNotFoundError()):
            with patch('vj_judge_rig.os.listdir', side_effect=FileNotFoundError('missing KFD root')):
                with self.assertRaises((OSError, Reject)):
                    wait_kfd_release(12345)
            with patch('vj_judge_rig.os.listdir', side_effect=[['9876'], []]), \
                    patch('vj_judge_rig.time.sleep') as sleep:
                wait_kfd_release(12345)
                sleep.assert_called_once_with(0.1)
            with patch('vj_judge_rig.os.listdir', return_value=['9876']), \
                    patch('vj_judge_rig.RELEASE_TIMEOUT', 0):
                with self.assertRaisesRegex(Reject, 'other KFD'):
                    wait_kfd_release(12345)

    def test_stop_log_failure_does_not_prevent_drain(self):
        import signal
        from vj_judge_rig import stop
        proc = SimpleNamespace(pid=12345, poll=lambda: None, wait=unittest.mock.Mock())
        with patch('vj_judge_rig.os.killpg') as send, patch('vj_judge_rig.DRAIN_SECONDS', 0), \
                patch.object(Path, 'open', side_effect=PermissionError('stop log denied')):
            with self.assertRaisesRegex(PermissionError, 'stop log denied'):
                stop(proc, Path('mock-arm'), 'timeout')
        self.assertEqual([call.args for call in send.call_args_list],
                         [(proc.pid, signal.SIGINT), (proc.pid, signal.SIGKILL)])
        proc.wait.assert_called_once()

    def test_monitor_late_fault_rejects_clean_exit(self):
        from vj_judge import Reject
        from vj_judge_rig import monitored
        proc = SimpleNamespace(pid=12345, returncode=0, poll=lambda: 0)
        health = SimpleNamespace(check=lambda: None, journal_since='window-start')
        with tempfile.TemporaryDirectory() as tmp, patch('vj_judge_rig.subprocess.Popen', return_value=proc), \
                patch('vj_judge_rig.group_alive', return_value=False), patch('vj_judge_rig.time.sleep'), \
                patch('vj_judge_rig.kernel_log', side_effect=[False, True]) as journal:
            prefix = Path(tmp) / 'arm'
            prefix.with_suffix('.dispatch.log').write_text('E rank=0 seq=1\n')
            with self.assertRaisesRegex(Reject, 'GPU fault'):
                monitored(['mock'], {}, prefix, health, float('inf'))
            self.assertEqual([call.args[0] for call in journal.call_args_list], ['window-start'] * 2)
            self.assertTrue(prefix.with_suffix('.inflight.txt').exists())

    def test_kernel_log_queue_failures(self):
        from vj_judge_rig import kernel_log
        messages = ('cp queue pipe 2 queue 1 preemption failed', 'cp queue preemption time out',
                    'Pasid 0x7d destroy queue 0 failed, ret -5', 'CP HQD dequeue request time out',
                    'Freeing queue vital buffer 0x1, queue evicted', 'Failed to evict queues of process pid 7',
                    'Resetting wave fronts (cpsch)', 'amdgpu: Failed to evict process queues',
                    'amdgpu: ring comp_1.0.0 timeout, but soft recovered', 'amdgpu: GPU reset(2) failed',
                    'amdgpu: VRAM is lost due to GPU reset!', 'amdgpu: Failed to quiesce KFD')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'kernel.log'
            for msg in messages + ('amdgpu: queue 0 destroyed', 'unrelated service: page fault'):
                with self.subTest(msg=msg):
                    journal = subprocess.CompletedProcess([], 0, 'kernel: ' + msg, '')
                    with patch('vj_judge_rig.subprocess.run', return_value=journal):
                        self.assertEqual(kernel_log('offline', path), msg in messages)
                    if msg in messages:
                        self.assertIn(msg, path.read_text())

    def test_rig_monitor_rejects_quarantine_even_on_success(self):
        from vj_judge import ENV_BLOCKER, Reject
        from vj_judge_rig import monitored
        with tempfile.TemporaryDirectory() as tmp, patch('vj_judge_rig.kernel_log', return_value=False), \
                patch('vj_judge_rig.kfd_evicted_ms', return_value=None):
            for rc in (0, 3):
                prefix = Path(tmp) / str(rc)
                prefix.with_suffix('.dispatch.log').write_text('E rank=0 seq=1\n')
                cmd = [sys.executable, '-c', 'import sys; print("[vegajet::kfd] QUARANTINE rank=0", file=sys.stderr); '
                       f'sys.exit({rc})']
                with self.assertRaisesRegex(Reject, 'QUARANTINE') as caught:
                    monitored(cmd, dict(os.environ), prefix, SimpleNamespace(check=lambda: None), time.monotonic() + 10)
                self.assertEqual(caught.exception.status, ENV_BLOCKER)
                self.assertTrue(prefix.with_suffix('.inflight.txt').exists())
                self.assertTrue(prefix.with_suffix('.dispatch.log').exists())

    def _mock_monitor(self, health, residue=False):
        # mock-only: no real subprocess, process group, journal or device access
        from vj_judge_rig import monitored
        proc = SimpleNamespace(pid=12345, returncode=0, poll=lambda: 0, wait=lambda: 0)
        stops = []

        def fake_log(_since, path):
            path.write_text('')
            return False

        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / 'arm'
            try:
                with patch('vj_judge_rig.subprocess.Popen', return_value=proc), \
                        patch('vj_judge_rig.group_alive', return_value=residue), \
                        patch('vj_judge_rig.stop', side_effect=lambda p, pre, why: stops.append(why)), \
                        patch('vj_judge_rig.kernel_log', side_effect=fake_log), \
                        patch('vj_judge_rig.kfd_evicted_ms', return_value=None):
                    prefix.with_suffix('.dispatch.log').write_text('E rank=0 seq=1\n')
                    exc = None
                    try:
                        monitored(['synthetic'], {}, prefix, health, float('inf'))
                    except BaseException as caught:  # noqa: BLE001 - the test inspects exactly what escaped
                        exc = caught
                    return exc, stops, prefix.with_suffix('.inflight.txt').exists(), prefix.with_suffix('.dispatch.log').exists()
            finally:
                pass

    def test_rig_monitor_post_exit_health_failure_keeps_evidence_and_original_error(self):
        from vj_judge import ENV_BLOCKER, Reject

        class Health:
            n = 0

            def check(self):
                self.n += 1
                if self.n == 2:  # first check is pre-launch; second is the post-exit check
                    raise Reject(ENV_BLOCKER, 'telemetry unavailable')

        exc, stops, inflight, dispatch = self._mock_monitor(Health())
        self.assertIsInstance(exc, Reject)
        self.assertEqual((exc.status, str(exc)), (ENV_BLOCKER, 'telemetry unavailable'))
        self.assertTrue(inflight, 'health failure must preserve inflight evidence')
        self.assertTrue(dispatch, 'health failure must retain the dispatch log')
        self.assertEqual(stops, [])

    def test_rig_monitor_rejects_residual_group_even_when_cleanup_succeeds(self):
        from vj_judge import ENV_BLOCKER, Reject
        exc, stops, inflight, dispatch = self._mock_monitor(SimpleNamespace(check=lambda: None), residue=True)
        self.assertIsInstance(exc, Reject)
        self.assertEqual(exc.status, ENV_BLOCKER)
        self.assertIn('process group', str(exc))
        self.assertEqual(len(stops), 1)  # stop() still runs; kill policy unchanged
        self.assertIn('leader exited, group still alive', stops[0])
        self.assertTrue(inflight and dispatch)

    def test_rig_monitor_residual_group_does_not_mask_original_exception(self):
        from vj_judge import ENV_BLOCKER, Reject

        class Health:
            n = 0

            def check(self):
                self.n += 1
                if self.n == 2:
                    raise Reject(ENV_BLOCKER, 'telemetry unavailable')

        exc, stops, inflight, _ = self._mock_monitor(Health(), residue=True)
        self.assertEqual(str(exc), 'telemetry unavailable')
        self.assertEqual(len(stops), 1)
        self.assertTrue(inflight)

    def test_rig_monitor_clean_exit_still_succeeds_and_drops_dispatch_log(self):
        exc, stops, inflight, dispatch = self._mock_monitor(SimpleNamespace(check=lambda: None))
        self.assertIsNone(exc)
        self.assertEqual(stops, [])
        self.assertFalse(inflight)
        self.assertFalse(dispatch)

    def test_rig_monitor_stops_members_left_behind_by_an_exited_leader(self):
        from vj_judge import Reject
        from vj_judge_rig import group_alive, monitored

        class Healthy:
            def check(self):
                pass

        # the leader starts a SIGINT-ignoring child and exits 0 at once; the window must not leave the child running
        leader = ('import subprocess, sys\n'
                  'c = subprocess.Popen([sys.executable, "-c", "import signal, time; '
                  'signal.signal(signal.SIGINT, signal.SIG_IGN); print(1, flush=True); time.sleep(60)"], '
                  'stdout=subprocess.PIPE)\n'
                  'c.stdout.readline()\n')
        with tempfile.TemporaryDirectory() as tmp, patch('vj_judge_rig.DRAIN_SECONDS', 1.0):
            prefix = Path(tmp) / 'arm.json'
            with self.assertRaisesRegex(Reject, 'process group'):
                monitored([sys.executable, '-c', leader], dict(os.environ), prefix, Healthy(), time.monotonic() + 30)
            self.assertIn('leader exited, group still alive', prefix.with_suffix('.stop').read_text())
            self.assertTrue(prefix.with_suffix('.inflight.txt').exists())

    def test_timed_rig_runs_bounded_bursts_with_idle_gaps(self):
        import vj_judge_rig
        calls = []

        class Healthy:
            cards = [0, 1, 2]

            def check(self):
                pass

        def fake_monitored(cmd, env, prefix, health, deadline):
            calls.append(cmd)
            n = int(cmd[cmd.index('--sweep') + 1])
            rows = []
            for run in range(n):
                rows.append(f'[vegajet] sweep run {run}: 9 prompt + 3 generated, wall 300.0 ms (prefill 10.0, decode 270.0, '
                            f'90.00 ms/token, 11.1 tok/s, spec=0/0 mean_accept=0.00), tokens == run 0')
                rows.append(f'[vegajet] sweep token IDs {run}: 5 6 7')
            return 0, '\n'.join(rows) + '\n'

        spec = dict(tp=3, timeout=600, timed=True, model='m', prompt='p', tokens=48,
                    arms=[dict(name='base', bin='b', hsaco='h'), dict(name='candidate', bin='c', hsaco='h2')])
        with tempfile.TemporaryDirectory() as tmp, patch('vj_judge_rig.Health', return_value=Healthy()), \
                patch('vj_judge_rig.monitored', side_effect=fake_monitored), patch('vj_judge_rig.ARM_COOLDOWN_S', 0):
            ms = vj_judge_rig.run_window(spec, Path(tmp))
        self.assertEqual(ms, [90.0, 90.0])
        for cmd in calls:
            self.assertEqual(cmd[cmd.index('-n') + 1], '48')
            self.assertEqual(cmd[cmd.index('--sweep') + 1], str(vj_judge_rig.SWEEP_RUNS))
            self.assertEqual(cmd[cmd.index('--sweep-cooldown-ms') + 1], '10000')
        self.assertLessEqual(vj_judge_rig.SWEEP_RUNS, 4)

    def test_warm_tier3_loads_once_and_falls_back_cold_when_the_swap_is_refused(self):
        import vj_judge_rig

        class Healthy:
            cards = [0, 1, 2]

            def check(self):
                pass

        def sweep_rows(n, ms, ids='5 6 7'):
            rows = []
            for run in range(n):
                rows.append(f'[vegajet] sweep run {run}: 9 prompt + 3 generated, wall 300.0 ms (prefill 10.0, '
                            f'decode {3 * ms:.1f}, {ms:.2f} ms/token, 11.1 tok/s, spec=0/0 mean_accept=0.00), '
                            'tokens == run 0')
                rows.append(f'[vegajet] sweep token IDs {run}: {ids}')
            return rows

        def run(outcome, cand_ids='5 6 7'):
            calls = []

            def fake_monitored(cmd, env, prefix, health, deadline):
                calls.append(cmd)
                n = int(cmd[cmd.index('--sweep') + 1])
                if '--warm-arms' not in cmd:
                    return 0, '\n'.join(sweep_rows(n, 90.0)) + '\n'
                if outcome == 'refused':
                    return 5, '[vegajet] warm swap refused: module vj_kfd_base changed and its kernel x ran\n'
                rows = ['[vegajet] sweep: load + upload 85000.0 ms (once)']
                for arm, ms in enumerate((90.0, 80.0, 90.0)):
                    rows.append(f'[vegajet] warm arm {arm}: code from h{arm} (1 modules swapped, 9.0 ms)')
                    rows += sweep_rows(n, ms, cand_ids if arm == 1 else '5 6 7')
                return 0, '\n'.join(rows) + '\n'

            spec = dict(tp=3, timeout=600, timed=True, model='m', prompt='p', tokens=48, warm=dict(bin='b'),
                        arms=[dict(name='base', bin='b', hsaco='h0'), dict(name='candidate', bin='c', hsaco='h1'),
                              dict(name='base-after', bin='b', hsaco='h0')])
            with tempfile.TemporaryDirectory() as tmp, patch('vj_judge_rig.Health', return_value=Healthy()), \
                    patch('vj_judge_rig.monitored', side_effect=fake_monitored), \
                    patch('vj_judge_rig.ARM_COOLDOWN_S', 0):
                return vj_judge_rig.run_window(spec, Path(tmp)), spec, calls

        ms, spec, calls = run('ok')
        self.assertEqual((ms, spec['mode'], len(calls)), ([90.0, 80.0, 90.0], 'warm', 1))
        warm = calls[0]
        self.assertEqual(warm[warm.index('--warm-arms') + 1], 'h0,h1,h0')
        self.assertEqual(warm[warm.index('--hsaco-dir') + 1], 'h0')
        self.assertEqual(warm[warm.index('--sweep-cooldown-ms') + 1], '10000')
        ms, spec, calls = run('refused')
        self.assertEqual((ms, spec['mode'], len(calls)), ([90.0, 90.0, 90.0], 'cold', 4))
        with self.assertRaises(vj_judge_rig.Reject) as caught:
            run('ok', cand_ids='5 6 8')
        self.assertEqual(caught.exception.status, vj_judge_rig.PARITY_FAIL)

    def test_rig_builds_every_gated_code_object_with_the_binary(self):
        import vj_judge_rig
        listing = 'vegajet: CXX_EXECUTABLE_LINKER\nhsaco_vj_vm_moe_iq: phony\nhsaco_vj_kfd_base: phony\n' \
                  'hsaco/vj_kfd_base.hsaco: CUSTOM\nvj_kfd_base_hsaco: phony\nbench_op_gemv: X\n'
        done = subprocess.CompletedProcess([], 0, stdout=listing)
        with patch('vj_judge_rig.run_process', return_value=done):
            self.assertEqual(vj_judge_rig.production_targets(Path('/b')),
                             ['vegajet', 'hsaco_vj_kfd_base', 'hsaco_vj_vm_moe_iq'])

    def test_warm_win_is_confirmed_cold_and_losses_stand(self):
        import vj_judge_rig
        calls = []

        def window(results):
            def run(warm):
                calls.append('warm' if warm else 'cold')
                return results.pop(0)
            return run

        win = dict(mode='warm', status=0, metrics=[100.0, 90.0, 100.0])
        cold = dict(mode='cold', status=0, metrics=[100.0, 99.5, 100.0])
        self.assertEqual(vj_judge_rig.tier3_result(window([win, cold]), {'bin': 'b'})['metrics'], [100.0, 99.5, 100.0])
        self.assertEqual(calls, ['warm', 'cold'])
        calls.clear()
        loss = dict(mode='warm', status=0, metrics=[100.0, 110.0, 100.0])
        self.assertEqual(vj_judge_rig.tier3_result(window([loss]), {'bin': 'b'})['metrics'], [100.0, 110.0, 100.0])
        self.assertEqual(calls, ['warm'])
        calls.clear()
        refused = dict(mode='cold', status=0, metrics=[100.0, 90.0, 100.0])  # warm refused -> already cold
        vj_judge_rig.tier3_result(window([refused]), {'bin': 'b'})
        self.assertEqual(calls, ['warm'])
        calls.clear()
        bad = dict(mode='warm', status=vj_judge_rig.PARITY_FAIL, reason='tokens differ')
        cold_ok = dict(mode='cold', status=0, metrics=[100.0, 101.0, 100.0])
        self.assertEqual(vj_judge_rig.tier3_result(window([bad, cold_ok]), {'bin': 'b'})['status'], 0)
        self.assertEqual(calls, ['warm', 'cold'])  # a warm parity failure never stands on its own
        calls.clear()
        self.assertEqual(vj_judge_rig.tier3_result(window([dict(bad), dict(cold_ok)]), {'bin': 'b'}, timed=False)['mode'], 'cold')

    def test_tmem_stop_can_only_be_lowered(self):
        import vj_judge_rig
        self.assertEqual(vj_judge_rig.tmem_stop_c({}), 75.0)
        self.assertEqual(vj_judge_rig.tmem_stop_c({'VJ_TMEM_STOP_C': '70'}), 70.0)
        for raised in ('80', '95', 'abc', '-1', '0'):
            self.assertEqual(vj_judge_rig.tmem_stop_c({'VJ_TMEM_STOP_C': raised}), 75.0, raised)

    def test_warm_tier3_requires_device_only_changes(self):
        import vj_judge_rig
        with tempfile.TemporaryDirectory() as tmp:
            root, build = Path(tmp) / 'src', Path(tmp) / 'build-gpu'
            host = {os.path.normpath(root / 'core/vm_engine.cpp'), os.path.normpath(root / 'ops/kernels/vj_vm_ar.hpp')}
            for changed, verdict in [('ops/kernels/vj_vm_moe_iq.hip\ntools/x.py', None),
                                     ('ops/kernels/vj_vm_ar.hpp', 'host code changed'),
                                     ('core/vm_engine.cpp', 'host code changed'),
                                     ('cmake/lanes/x.cmake', 'build configuration changed')]:
                with patch('vj_judge_rig.changed_paths', return_value=set(changed.splitlines())), \
                        patch('vj_judge_rig.host_inputs', return_value=host):
                    reason = vj_judge_rig.warm_ineligible(root, build, 'a' * 40)
                self.assertTrue(reason is None if verdict is None else reason.startswith(verdict), (changed, reason))

    def test_loop_forwards_trace_only_to_judge(self):
        import vj_loop
        with patch.dict(os.environ, {'VJ_PARITY_TRACE': '1', 'VJ_PARITY_INDEX': '42'}):
            self.assertEqual(vj_loop.judge_env()['VJ_PARITY_TRACE'], '1')
            self.assertNotIn('VJ_PARITY_TRACE', vj_loop.clean_env())
            self.assertNotIn('VJ_PARITY_INDEX', vj_loop.judge_env())

    def test_rig_reports_the_dispatches_in_flight_per_rank(self):
        from vj_judge_rig import unfinished_batches
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / 'd.log'
            log.write_text('E rank=0 seq=1 kernel=a\nE rank=1 seq=1 kernel=a\nS rank=0 upto_seq=1\nC rank=0 upto_seq=1\n'
                           'E rank=0 seq=2 kernel=vj_vm_moe_iq_16\nE rank=1 seq=2 kernel=b\nC rank=1 upto_seq=')  # cut off
            text = unfinished_batches(log)
        self.assertIn('rank 0: last completed seq 1; 1 dispatches after it', text)
        self.assertIn('vj_vm_moe_iq_16', text)
        self.assertIn('rank 1: last completed seq None; 2 dispatches after it', text)

    def test_build_only_registration_keeps_strict_isa_on_changed_recipes(self):
        from vj_judge import affected_objects, read_cache
        with tempfile.TemporaryDirectory() as tmp:
            base, candidate = [Path(tmp).resolve() / name for name in ('base', 'candidate')]
            for root in (base, candidate):
                root.mkdir()
                (root / 'ops').mkdir()
                (root / 'ops/shared.hiph').write_text('// fixture\n')
                (root / 'ops/kernel.hip').write_text('#include "shared.hiph"\n')
                (root / 'ops/generated.input').write_text('old\n')
                changed_recipe = 'different' if root == candidate else 'same'
                (root / 'CMakeLists.txt').write_text(
                    'cmake_minimum_required(VERSION 3.16)\nproject(Fixture NONE)\n'
                    'foreach(name IN ITEMS vj_kfd_base unchanged rebuilt)\n'
                    '  set(option same)\n'
                    '  if(name STREQUAL "rebuilt")\n'
                    f'    set(option {changed_recipe})\n'
                    '  endif()\n'
                    '  add_custom_command(OUTPUT hsaco/${name}.hsaco\n'
                    '    COMMAND ${CMAKE_COMMAND} -E echo ${option} ${CMAKE_CURRENT_SOURCE_DIR}/ops/kernel.hip\n'
                    '    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/ops/kernel.hip VERBATIM)\n'
                    '  add_custom_target(${name} ALL DEPENDS hsaco/${name}.hsaco)\n'
                    'endforeach()\n'
                    'add_custom_target(generate_header COMMAND ${CMAKE_COMMAND} -E copy '
                    '${CMAKE_CURRENT_SOURCE_DIR}/ops/generated.input generated.h)\n'
                    'add_custom_command(OUTPUT hsaco/generated.hsaco\n'
                    '  COMMAND ${CMAKE_COMMAND} -E copy generated.h hsaco/generated.hsaco DEPENDS generate_header\n'
                    '  ${CMAKE_CURRENT_SOURCE_DIR}/ops/kernel.hip)\n'
                    'add_custom_target(generated ALL DEPENDS hsaco/generated.hsaco)\n')
                subprocess.run(['cmake', '-S', str(root), '-B', str(root / 'build'), '-G', 'Ninja'],
                               check=True, capture_output=True)
                gate = root / 'build/generated/hsaco_gates.inc'
                gate.parent.mkdir()
                gate.write_text('fixture gate\n')
            build = candidate / 'build'
            ctx = SimpleNamespace(root=candidate, changed={'CMakeLists.txt'})
            def selected():
                return {obj.name for obj in affected_objects(ctx, build, read_cache(build),
                                                              baseline=(base, base / 'build'))}
            self.assertEqual(selected(), {'rebuilt.hsaco', 'generated.hsaco'})
            ctx.changed.add('ops/kernels/hsaco_gates.txt')
            self.assertEqual(selected(), {'rebuilt.hsaco', 'generated.hsaco'})
            gate = build / 'generated/hsaco_gates.inc'
            gate.write_text('different gate\n')
            self.assertEqual(selected(), {'vj_kfd_base.hsaco', 'unchanged.hsaco', 'rebuilt.hsaco', 'generated.hsaco'})
            ctx.changed.remove('ops/kernels/hsaco_gates.txt')
            ctx.changed.add('ops/shared.hiph')
            self.assertEqual(selected(), {'vj_kfd_base.hsaco', 'unchanged.hsaco', 'rebuilt.hsaco', 'generated.hsaco'})
            ninja = ['ninja', '-C', str(build), 'generated']
            subprocess.run(ninja, check=True, capture_output=True)
            artifact = build / 'hsaco/generated.hsaco'
            self.assertEqual(artifact.read_text(), 'old\n')
            (candidate / 'ops/generated.input').write_text('new\n')
            ctx.changed = {'ops/generated.input'}
            picked = affected_objects(ctx, build, read_cache(build))
            self.assertIn(artifact, picked)
            subprocess.run(ninja, check=True, capture_output=True)
            self.assertEqual(artifact.read_text(), 'new\n')

    def test_gpu_operator_summary_requires_complete_success_evidence(self):
        from vj_judge import PARITY_FAIL, Reject, parse_op_summary
        shape = dict(n=160, k=544, median_us=40.0, hbm_gbps=85.0, eff_pct=10.0)
        data = dict(op='gemv', shapes=[shape], median_us=40.0,
                    hbm_gbps=85.0, eff_pct=10.0, vgprs=32, text_bytes=4096,
                    oracle_ok=True, determinism_ok=True, staleness_ok=True,
                    sync_ok=True, physics_ok=True)
        self.assertEqual(parse_op_summary('diagnostic\n' + json.dumps(data), 'gemv'), data)
        for field in ('oracle_ok', 'determinism_ok', 'staleness_ok', 'sync_ok', 'physics_ok'):
            with self.subTest(field=field), self.assertRaises(Reject) as err:
                parse_op_summary(json.dumps(dict(data, **{field: False})), 'gemv')
            self.assertEqual(err.exception.status, PARITY_FAIL)
        for bad in (dict(data, median_us=float('nan')), dict(data, vgprs=True),
                    dict(data, hbm_gbps=90.0), dict(data, shapes=[dict(n=160, k=544)]),
                    dict(data, shapes=[dict(shape, eff_pct=110.0)]),
                    dict(data, op='other'), dict(data, eff_pct=105.01), dict(data, shapes=[])):
            with self.assertRaises(Reject):
                parse_op_summary(json.dumps(bad), 'gemv')
        for output in ('no JSON summary', (json.dumps(data) + '\n') * 2):
            with self.assertRaises(Reject):
                parse_op_summary(output, 'gemv')

    def test_rig_card_discovery_ignores_drm_connectors(self):
        from vj_judge_rig import amd_drm_devices
        with tempfile.TemporaryDirectory() as tmp:
            drm = Path(tmp)
            for name, vendor in [('card1', '0x1002'), ('card2', '0x10de'),
                                 ('card10', '0x1002'), ('card2-DP-1', None)]:
                device = drm / name / 'device'
                device.mkdir(parents=True)
                if vendor:
                    (device / 'vendor').write_text(vendor)
            self.assertEqual(list(amd_drm_devices(drm)), [drm / 'card1/device', drm / 'card10/device'])

    def test_rig_card_discovery_only_skips_confirmed_platform_evdi(self):
        from vj_judge_rig import amd_drm_devices
        with tempfile.TemporaryDirectory() as tmp:
            drm = Path(tmp)
            amd = drm / 'card0/device'
            amd.mkdir(parents=True)
            (amd / 'vendor').write_text('0x1002')
            virtual = drm / 'card1/device'
            virtual.mkdir(parents=True)
            for bus, driver in [('platform', 'evdi'), ('pci', 'evdi'), ('platform', 'amdgpu')]:
                target = drm / bus / 'drivers' / driver
                target.mkdir(parents=True)
                (virtual / 'subsystem').symlink_to(drm / bus)
                (virtual / 'driver').symlink_to(target)
                if (bus, driver) == ('platform', 'evdi'):
                    self.assertEqual(list(amd_drm_devices(drm)), [amd])
                else:
                    with self.assertRaises(FileNotFoundError):
                        list(amd_drm_devices(drm))
                (virtual / 'driver').unlink()
                (virtual / 'subsystem').unlink()
            with self.assertRaises(FileNotFoundError):
                list(amd_drm_devices(drm))

    def test_operator_optional_run_is_recorded_and_exported(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / 'state'
            kb = Path(tmp) / 'kb'
            run = subprocess.run([sys.executable, str(ROOT / 'tools/vj_judge.py'),
                                  '--tier', '1', '--state-dir', str(state), '--kb-dir', str(kb),
                                  '--task-id', 'cpu-ledger-test'], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            with closing(sqlite3.connect(state / 'vj_opt.db')) as db:
                self.assertEqual(db.execute('SELECT task_id,tier,status,metric_ms FROM runs').fetchall(),
                                 [('cpu-ledger-test', 1, 'PASS', None)])
            with (kb / 'EXPERIMENT_LEDGER.tsv').open() as stream:
                row, = csv.DictReader(stream, delimiter='\t')
            self.assertEqual(row['task_id'], 'cpu-ledger-test')
            self.assertIn('Recent measured dead ends', (kb / 'DEAD_ENDS.md').read_text())

    def test_ctest_exclusion_is_literal_and_anchored(self):
        from vj_judge import ctest_command
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'xfail.txt'
            path.write_text('# snapshot\ntest_cli_reference\ntest\\.other\n')
            command = ctest_command(Path('build-cpu'), path, 12)
            self.assertEqual(command[command.index('-j') + 1], '12')
            self.assertEqual(command[command.index('--exclude-regex') + 1],
                             r'^(test_cli_reference|test\.other)$')
            path.write_text('.*\n')
            with self.assertRaises(ValueError):
                ctest_command(Path('build-cpu'), path, 12)

    def test_ctest_fails_on_unlisted_similarly_named_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / 'fixture'
            repo.mkdir()
            subprocess.run(['git', 'init', '-q', str(repo)], check=True)
            (repo / 'tools').mkdir()
            (repo / 'tools/vj_baseline_xfail.txt').write_text('test_cli_reference\n')
            cmake = repo / 'CMakeLists.txt'
            cmake.write_text('cmake_minimum_required(VERSION 3.16)\nproject(Fixture NONE)\nenable_testing()\n'
                             'add_test(NAME good COMMAND "${CMAKE_COMMAND}" -E true)\n'
                             'add_test(NAME test_cli_reference COMMAND "${CMAKE_COMMAND}" -E false)\n')
            subprocess.run(['git', '-c', 'user.name=CPU Fixture', '-c', 'user.email=fixture@example.invalid',
                            'commit', '-qm', 'Fixture', '--allow-empty'], cwd=repo, check=True)
            cmd = [sys.executable, str(ROOT / 'tools/vj_judge.py'), '--repo', str(repo), '--tier', '2',
                   '--configure', '--jobs', '2']
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            with cmake.open('a') as stream:
                stream.write('add_test(NAME test_cli_reference_new COMMAND "${CMAKE_COMMAND}" -E false)\n')
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertIn('test_cli_reference_new', result.stdout)

    def test_candidate_must_beat_both_flanks_strictly(self):
        from vj_judge import compare_arms
        self.assertEqual(compare_arms(10.0, 9.9, 10.1), False)
        self.assertEqual(compare_arms(10.0, 9.89, 10.1), True)
        self.assertEqual(compare_arms(11.0, 9.95, 10.0), False)

    def test_timed_token_ids_must_be_present_and_repeatable(self):
        from vj_judge import PARITY_FAIL, Reject
        from vj_judge_rig import parity_tokens
        text = '[vegajet] sweep token IDs 0: 12 34\n[vegajet] sweep token IDs 1: 12 34\n'
        self.assertEqual(parity_tokens(text, 2, 2, PARITY_FAIL), [12, 34])
        for bad in (text.replace('IDs 1: 12', 'IDs 1: 13'), text.splitlines()[0]):
            with self.assertRaises(Reject):
                parity_tokens(bad, 2, 2, PARITY_FAIL)

    def test_kernel_dependency_closure_follows_transitive_includes(self):
        from vj_judge import include_closure
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / 'nested').mkdir()
            (root / 'one.hip').write_text('#include "middle.hiph"\n')
            (root / 'middle.hiph').write_text('#include "nested/two.hpp"\n')
            (root / 'nested/two.hpp').write_text('#include "middle.hiph"\n')
            self.assertEqual(include_closure(root, {'one.hip'}, {}), {'one.hip', 'middle.hiph', 'nested/two.hpp'})

    def test_sweep_uses_emitted_tokens_and_drops_warmup(self):
        from vj_judge import parse_sweep
        rows = [f'[vegajet] sweep run {i}: 10 prompt + 5 generated, wall 100.0 ms '
                f'(prefill 1.0, decode {ms:.1f}, 0.00 ms/token, 0.0 tok/s, spec=0/0 '
                'mean_accept=0.00), tokens == run 0' for i, ms in enumerate((99, 20, 15, 25))]
        self.assertEqual(parse_sweep('\n'.join(rows), 3), (4.0, 5))
        with self.assertRaises(ValueError):
            parse_sweep('\n'.join(rows).replace('spec=0/0', 'spec=0/1'), 3)


    def test_review_ignores_residue_that_predates_it(self):
        from types import SimpleNamespace
        import vj_judge  # pyright: ignore[reportMissingImports]
        with tempfile.TemporaryDirectory() as tmp:
            task = Path(tmp) / 'TASK.md'
            task.write_text('card')
            args = SimpleNamespace(review_cmd='true', review_task=task, task_id='t', worker_id='w')
            ctx = SimpleNamespace(args=args, root=Path(tmp), fields={'parent_sha': 'p'})
            done = SimpleNamespace(returncode=0, stdout=b'diff')
            for after, ok in ((['!! state/'], True), (['!! state/', '?? stray.txt'], False)):
                with patch('vj_judge.git', return_value='c'), patch('vj_judge.run_process', return_value=done), \
                        patch('vj_judge.worktree_residue', side_effect=[['!! state/'], after]):
                    if ok:
                        vj_judge.review(ctx)
                    else:
                        with self.assertRaises(vj_judge.Reject):
                            vj_judge.review(ctx)

if __name__ == '__main__':
    unittest.main()
