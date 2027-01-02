#!/usr/bin/env python3
"""Real-OMP acceptance harness, NATIVE host variant (no Docker).

Differences from omp_real.py (Docker variant):
- launches start-native.sh (native llama-server process group);
- host MemAvailable watch: aborts the run if host available memory
  falls below the reserve while the backend is up (the container OOM
  cause is undiagnosed; this fails fast instead of dying blind);
- cleanup kills the launcher's whole process group (setsid+pgid), not a
  docker container; idempotent, re-checked after kill;
- fail-fast on backend exit at every phase, including during the OMP run.
"""
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError

from smoke import request

root = Path(__file__).parent
workspace = root / 'real-use-workspace'
MEM_RESERVE_MB = int(os.environ.get('QWEN_MEM_RESERVE_MB', '2048'))
MEM_LOG_INTERVAL_S = 5.0


def mem_available_mb():
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) // 1024
    raise RuntimeError('MemAvailable missing from /proc/meminfo')


def _live_group_members(pgid):
    """PIDs in the group that are still live (zombies do not count)."""
    out = subprocess.run(['ps', '-eo', 'pid,pgid,stat'], capture_output=True, text=True).stdout
    members = []
    for line in out.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 3 and parts[1] == str(pgid) and not parts[2].startswith(('Z', 'X')):
            members.append(int(parts[0]))
    return members


def kill_process_group(pid, timeout=15):
    """Terminate then SIGKILL the process group of pid; verify no LIVE member remains.

    killpg(pgid, 0) succeeds while zombie members exist, so liveness is checked
    via ps states instead; the direct child is reaped by the caller's wait().
    """
    try:
        pgid = os.getpgid(pid)
    except ProcessLookupError:
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not _live_group_members(pgid):
                return
            time.sleep(0.3)
    raise RuntimeError(f'process group {pgid} of pid {pid} survived SIGKILL')


def wait_health(server, output, started, deadline_s, mem_watch):
    """Poll /health until ok; abort if server dies or memory reserve is breached."""
    mem_path = output / 'memwatch.log'
    last_mem_log = 0.0
    with mem_path.open('w') as memlog:
        while True:
            if server.poll() is not None:
                raise RuntimeError(f'server exited {server.returncode} during startup')
            now = time.monotonic()
            if now - started > deadline_s:
                raise TimeoutError(f'model startup exceeded {deadline_s}s')
            avail = mem_available_mb()
            if now - last_mem_log >= MEM_LOG_INTERVAL_S:
                memlog.write(f'{time.strftime("%H:%M:%S")} MemAvailable={avail}MB\n')
                memlog.flush()
                last_mem_log = now
            if avail < MEM_RESERVE_MB:
                memlog.write(f'ABORT MemAvailable={avail}MB < reserve {MEM_RESERVE_MB}MB\n')
                raise MemoryError(f'host MemAvailable {avail}MB below reserve {MEM_RESERVE_MB}MB')
            try:
                if request('/health').get('status') == 'ok':
                    return now
            except (OSError, HTTPError):
                pass
            time.sleep(1)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('usage: omp_real_native.py OUTPUT_DIRECTORY')
    output = Path(sys.argv[1])
    output.mkdir(parents=True, exist_ok=True)
    tests = workspace / 'tests/test_config_merge.py'
    tests_sha = hashlib.sha256(tests.read_bytes()).hexdigest()
    started = time.monotonic()
    server = None
    try:
        with (output / 'server.log').open('w') as server_log:
            # start_new_session: own process group so cleanup kills the whole tree.
            server = subprocess.Popen([str(root / 'start-native.sh')],
                                      stdout=server_log, stderr=subprocess.STDOUT,
                                      start_new_session=True)
            ready = wait_health(server, output, started, deadline_s=180, mem_watch=True)
            remaining = int(max(115, 900 - (ready - started)))
            if remaining < 30:
                raise TimeoutError('insufficient bounded time for real OMP task')
            prompt = ('Fix merge_config in config_merge.py. First read its implementation and tests/test_config_merge.py. '
                      'The merge must recursively preserve existing nested keys, accept falsy and None overrides, replace lists, '
                      'leave both inputs unchanged, and return a result with no mutable aliases to either input. '
                      'Modify only config_merge.py, never the tests. Run python3 -m unittest discover -s tests -v and fix any failures. '
                      'Use the real read/edit/bash tools, do not delegate or use external services. Finish with a concise explanation '
                      'of the changes and actual test result. Do not merely propose a patch.')
            command = ['omp', '-p', '--mode', 'json', '--model', 'qwen-local-59afbb/castagna-qwen38-27b',
                       '-e', str(root / 'omp-provider.ts'), '--config', str(root / 'omp-local-only.yml'),
                       '--thinking', 'off', '--no-title', '--tools', 'read,edit,bash',
                       '--session-dir', str(output / 'omp-sessions'), '--max-time', f'{remaining}s', prompt]
            before = time.monotonic()
            with (output / 'omp-events.jsonl').open('w') as out, (output / 'omp-stderr.log').open('w') as err:
                proc = subprocess.Popen(command, cwd=workspace, stdout=out, stderr=err)
                # Fail fast: backend death or memory breach during the OMP run ends everything.
                while proc.poll() is None:
                    if server.poll() is not None:
                        proc.kill()
                        raise RuntimeError(f'server exited {server.returncode} during OMP run')
                    avail = mem_available_mb()
                    if avail < MEM_RESERVE_MB:
                        proc.kill()
                        raise MemoryError(f'host MemAvailable {avail}MB below reserve {MEM_RESERVE_MB}MB during OMP run')
                    time.sleep(1)
                result = subprocess.CompletedProcess(command, proc.returncode)
            wall = time.monotonic() - before
        check = subprocess.run(['python3', '-m', 'unittest', 'discover', '-s', 'tests', '-v'], cwd=workspace, text=True, capture_output=True)
        (output / 'tests-after.txt').write_text(check.stdout + check.stderr)
        (output / 'config_merge.after.py').write_text((workspace / 'config_merge.py').read_text())
        summary = {'selector': 'qwen-local-59afbb/castagna-qwen38-27b', 'omp_exit': result.returncode,
                   'omp_wall_s': wall, 'tests_exit': check.returncode,
                   'tests_unchanged': hashlib.sha256(tests.read_bytes()).hexdigest() == tests_sha,
                   'tools': ['read', 'edit', 'bash'], 'total_wall_s': time.monotonic() - started,
                   'mem_reserve_mb': MEM_RESERVE_MB}
        (output / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary), flush=True)
        assert result.returncode == 0, 'OMP failed; inspect saved native events/stderr'
        assert check.returncode == 0 and summary['tests_unchanged'], 'coding correctness gate failed'
        print('QWEN_REAL_OMP_CODING_TESTS_PASS', flush=True)
    finally:
        if server is not None:
            kill_process_group(server.pid)
            server.wait(timeout=20)
