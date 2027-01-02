#!/usr/bin/env python3
"""Tests of vj without cards: a stand-in for gpuq is first in PATH, all files are temporary."""
import hashlib, os, subprocess, sys, tempfile, json
from pathlib import Path
H = Path(__file__).resolve().parent.parent; bad = 0
with tempfile.TemporaryDirectory() as t:
    T = Path(t); (T/'bin').mkdir(); (T/'runs').mkdir(); g = T/'bin/gpuq'
    g.write_text('''#!/bin/bash
case $1 in explain) [ "$FAKE" = closed ] && { echo '{"result":"admission_closed","mode":"closed: HOLD: safety latch"}'; exit 2; }; [ "$FAKE" = busy ] && { echo '{"result":"queue_conflict"}'; exit 3; }; echo '{"result":"preflight_passed"}';;
status) [ "$FAKE" = waiting ] && echo '{"jobs":[{"state":"waiting","purpose":"qwen4-mix-x"}]}' || echo '{"jobs":[]}';;
run) echo "$@" >> "$FAKELOG"; [ "$FAKE" = late ] && { echo "gpuq: closed: HOLD"; exit 1; }; while [ "$1" != -- ]; do shift; done; shift; exec "$@";; esac
'''); g.chmod(0o755)
    def vj(*a, fake='', cwd=T): return subprocess.run([sys.executable, '-B', str(H/'vj'), *map(str, a)], capture_output=True, text=True, cwd=cwd, env={**{k: v for k, v in os.environ.items() if k != 'GPUQ_CARDS'}, 'PATH': f'{T}/bin:'+os.environ['PATH'], 'FAKE': fake, 'FAKELOG': str(T/'calls'), 'VJ_OPS_RUNS': str(T/'runs')})
    def want(name, r, rc, text=''):
        global bad; ok = r.returncode == rc and text in r.stdout+r.stderr; bad += not ok; print('PASS' if ok else 'FAIL', name, '' if ok else f'rc={r.returncode} {r.stdout[-300:]} {r.stderr[-300:]}')
    def mod(name, form, data=b'kernel', wrong=False):
        d = T/name; d.mkdir(); (d/'a.hsaco').write_bytes(data); s = hashlib.sha256(b'x' if wrong else data).hexdigest(); (d/'SHA256SUMS').write_text(form.format(s=s, n=len(data))+'\n'); return d
    ok2, ok3 = mod('two', '{s}  a.hsaco'), mod('three', '{s} {n} a.hsaco'); C = ('check', 'qwen4', '--')
    want('good command, two-column list', vj(*C, '/bin/true', ok2), 0, 'CHECKS PASS'); want('three-column list', vj(*C, '/bin/true', ok3), 0)
    want('variables in front', vj(*C, 'env', 'A=1', f'VJ_X_MODS={ok2}', '/bin/true'), 0); want('relative program', vj(*C, 'bin/gpuq', 'status'), 0)
    want('shell line', vj(*C, 'bash', '-c', 'echo /no/such/file; ls'), 0)
    want('changed kernel', vj(*C, '/bin/true', mod('chg', '{s}  a.hsaco', wrong=True)), 6, 'differs'); want('wrong size', vj(*C, '/bin/true', mod('size', '{s} 99 a.hsaco')), 6, 'bytes')
    want('listed kernel missing', vj(*C, '/bin/true', mod('gone', '{s}  b.hsaco')), 6, 'missing'); want('empty kernel', vj(*C, '/bin/true', mod('empty', '{s}  a.hsaco', b'')), 6, 'empty')
    want('folder in a variable missing', vj(*C, 'env', 'VJ_X_MODS=/no/mods', '/bin/true'), 6, 'does not exist'); want('no program', vj(*C, '/no/prog'), 6, 'does not exist')
    want('no model file', vj(*C, '/bin/true', T/'m.gguf'), 6, 'does not exist'); want('no script', vj(*C, 'python3', 'nope.py'), 6, 'nope.py')
    s = T/'bad.sh'; s.write_text('#!/bin/bash\nif true; then\n'); s.chmod(0o755); want('syntax error in a script', vj(*C, s), 6, 'syntax'); n = T/'plain'; n.write_text('x'); want('not executable', vj(*C, n), 6, 'not executable')
    p = T/'prog'; p.write_bytes(b'\x7fELF vajet vegajet::kfd'); p.chmod(0o755); want('no address slide', vj(*C, p), 6, 'address slide')
    p2 = T/'prog2'; p2.write_bytes(b'\x7fELF VJ_GOOD'); p2.chmod(0o755); want('misspelt switch is named', vj(*C, 'env', 'VJ_GODO=1', p2), 0, 'VJ_GODO'); r = vj(*C, 'env', 'VJ_GOOD=1', p2); want('known switch gives no note', r, 0); bad += 'VJ_GOOD' in r.stdout
    want('queue closed', vj(*C, '/bin/true', fake='closed'), 75, 'QUEUE CLOSED'); want('busy queue is no obstacle', vj(*C, '/bin/true', fake='busy'), 0)
    D = ('-d', 'Checks the shared runner with a harmless program'); L = T/'runs/qwen4/CARD-LOG.tsv'; row = lambda: L.read_text().splitlines()[-1].split('\t')
    want('run without kind', vj('run', 'qwen4', 'mix', 'a0', *D, '--', '/bin/true'), 7); want('run without description', vj('run', 'qwen4', 'mix', 'a0', '-m', 'exact', '--', '/bin/true'), 2)
    want('small test', vj('run', 'qwen4', 'mix', 'a0', *D, '-m', 'exact', '-c', '1', '--', '/bin/true'), 7, 'no small tests'); want('unknown engine', vj('run', 'foo', 'mix', 'a0'), 2)
    want('run', vj('run', 'qwen4', 'mix', 'a1', *D, '-m', 'exact', '--', '/bin/echo', 'hello'), 0, 'hello'); bad += row()[4] != 'rc=0'
    want('name used twice', vj('run', 'qwen4', 'mix', 'a1', *D, '-m', 'exact', '--', '/bin/true'), 2, 'exists')
    want('one waiting job per lane', vj('run', 'qwen4', 'mix', 'a2', *D, '-m', 'exact', '--', '/bin/true', fake='waiting'), 5); k = len((T/'calls').read_text().splitlines())
    want('closed: nothing is sent to the queue', vj('run', 'qwen4', 'mix', 'a2', *D, '-m', 'exact', '--wait', '0', '--', '/bin/true', fake='closed'), 75); bad += len((T/'calls').read_text().splitlines()) != k
    want('closed while waiting', vj('run', 'qwen4', 'mix', 'a3', *D, '-m', 'exact', '--', '/bin/true', fake='late'), 75); bad += row()[4] != 'rc=queue'
    want('that is no failure of the lane', vj('run', 'qwen4', 'mix', 'a4', *D, '-m', 'exact', '--', '/bin/false'), 1); want('a failed run needs its cause first', vj('run', 'qwen4', 'mix', 'a5', *D, '-m', 'exact', '--', '/bin/true'), 7, 'explain')
    want('explain', vj('explain', 'qwen4', 'mix', 'a4', 'The program was /bin/false on purpose, now /bin/true'), 0); want('next run is allowed', vj('run', 'qwen4', 'mix', 'a5', *D, '-m', 'exact', '--', '/bin/true'), 0)
    want('proof missing', vj('run', 'qwen4', 'mix', 'a6', *D, '-p', T/'none.json', '--', '/bin/true'), 7); j = T/'p.json'; j.write_text(json.dumps({'claim': 'x'})); want('proof incomplete', vj('run', 'qwen4', 'mix', 'a6', *D, '-p', j, '--', '/bin/true'), 7, 'missing')
    want('nested', subprocess.run([sys.executable, '-B', str(H/'vj'), *C, '/bin/true'], capture_output=True, text=True, env=dict(os.environ, GPUQ_CARDS='0')), 6, 'nest')
print('ALL PASS' if not bad else f'{bad} FAILED'); sys.exit(bool(bad))
