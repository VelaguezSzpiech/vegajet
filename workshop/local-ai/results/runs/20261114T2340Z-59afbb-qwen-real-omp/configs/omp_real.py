#!/usr/bin/env python3
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from smoke import request

root = Path(__file__).parent
workspace = root / 'real-use-workspace'

if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('usage: omp_real.py OUTPUT_DIRECTORY')
    output = Path(sys.argv[1])
    output.mkdir(parents=True, exist_ok=True)
    tests = workspace / 'tests/test_config_merge.py'
    tests_sha = hashlib.sha256(tests.read_bytes()).hexdigest()
    started = time.monotonic()
    with (output / 'server.log').open('w') as server_log:
        server = subprocess.Popen([str(root / 'start.sh')], stdout=server_log, stderr=subprocess.STDOUT)
        try:
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f'server exited {server.returncode}')
                try:
                    if request('/health').get('status') == 'ok':
                        break
                except (OSError, HTTPError):
                    pass
                if time.monotonic()-started > 110:
                    raise TimeoutError('model startup exceeded110s')
                time.sleep(1)
            remaining = int(min(115, 172-(time.monotonic()-started)))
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
                result = subprocess.run(command, cwd=workspace, stdout=out, stderr=err, timeout=remaining+5)
            wall = time.monotonic()-before
            check = subprocess.run(['python3', '-m', 'unittest', 'discover', '-s', 'tests', '-v'], cwd=workspace, text=True, capture_output=True)
            (output / 'tests-after.txt').write_text(check.stdout+check.stderr)
            (output / 'config_merge.after.py').write_text((workspace / 'config_merge.py').read_text())
            summary = {'selector': 'qwen-local-59afbb/castagna-qwen38-27b', 'omp_exit': result.returncode,
                       'omp_wall_s': wall, 'tests_exit': check.returncode,
                       'tests_unchanged': hashlib.sha256(tests.read_bytes()).hexdigest() == tests_sha,
                       'tools': ['read', 'edit', 'bash'], 'total_wall_s': time.monotonic()-started}
            (output / 'summary.json').write_text(json.dumps(summary, indent=2))
            print(json.dumps(summary), flush=True)
            assert result.returncode == 0, 'OMP failed; inspect saved native events/stderr'
            assert check.returncode == 0 and summary['tests_unchanged'], 'coding correctness gate failed'
            print('QWEN_REAL_OMP_CODING_TESTS_PASS', flush=True)
        finally:
            subprocess.run(['sudo', '-n', 'docker', 'stop', '-t', '5', 'castagna-qwen27b-59afbb'], check=False, timeout=15)
            server.wait(timeout=20)
