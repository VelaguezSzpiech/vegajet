#!/usr/bin/env python3
"""shapes.py with a stand-in forecast program: no simulator, no card."""
import os, subprocess, sys, tempfile
from pathlib import Path

TOOL = Path(__file__).resolve().parent.parent/'shapes.py'
# the stand-in: argument = time in us, MODEL/FAIL/WARN from the environment
FAKE = '''#!/usr/bin/env python3
import json, os, sys
us = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
if os.environ.get('FAIL'): sys.exit(3)
json.dump({'model': os.environ.get('MODEL', 'm1'), 'rc': 0, 'stopped': False, 'failed': {}, 'warnings': {'x': 1} if os.environ.get('WARN') else {},
           'kernels': {'a@1': {'runs': 2, 'us': us}, 'b@2': {'runs': 1, 'us': 3*us}}}, open(os.environ['SUMMARY'], 'w'))
'''
bad = 0


def check(name, ok, text=''):
    global bad
    bad += not ok
    print('PASS' if ok else 'FAIL', name, '' if ok else text)


with tempfile.TemporaryDirectory() as t:
    fake = Path(t, 'forecast')
    fake.write_text(FAKE)
    fake.chmod(0o755)

    def run(*args):
        r = subprocess.run([sys.executable, str(TOOL), 'probe', *args], capture_output=True, text=True, timeout=60, env={**os.environ, 'SHAPES_FORECAST': str(fake)})
        return r.returncode, r.stdout+r.stderr

    rc, out = run('--arm', '20', '--arm', '10', '--arm', '10.2', '--arm', '10.6')
    lines = out.splitlines()
    check('ranked, times are us x runs', rc == 0 and '50.00 us' in lines[1] and lines[1].endswith(' 10'), out)
    check('2 % is a tie, 6 % likely slower, 100 % slower', 'TIE' in lines[2] and 'likely slower' in lines[3] and 'slower (about 9' in lines[4], out)
    check('card shortlist', 'Card test: 2 of 4 shapes (10; 10.2)' in out, out)
    rc, out = run('--arm', '10', '--arm', '20')
    check('clear winner', 'One shape leads' in out, out)
    rc, out = run('--per-kernel', '--arm', '10')
    check('per kernel: kernels are the shapes', rc == 0 and out.splitlines()[1].endswith('a@1') and '30.00 us' in out, out)
    rc, out = run('--kernel', 'b@', '--arm', '10')
    check('kernel filter', '30.00 us' in out, out)
    rc, out = run('--arm', 'FAIL=1 10', '--arm', 'WARN=1 10', '--arm', '20')
    check('failed and warned runs are left out', rc == 1 and out.count('LEFT OUT') == 2 and '100.00 us' in out, out)
    rc, out = run('--arm', 'MODEL=m1 10', '--arm', 'MODEL=m2 20')
    check('two simulator versions are not compared', rc == 2 and 'STOP' in out, out)
    arms = Path(t, 'arms')
    arms.write_text('# comment\n10\n20\n')
    rc, out = run('--arms', str(arms))
    check('arms file', rc == 0 and '1 of' not in out and '+100.0 %' in out, out)

print('ALL PASS' if not bad else f'{bad} FAILED')
sys.exit(bool(bad))
