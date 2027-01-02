#!/usr/bin/env python3
"""Tests of free-form loops: expressions, mistakes in loop files, all examples from start to end with a stand-in for the model. No card."""
import json, os, re, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.dont_write_bytecode = True; H = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(H/'scripts')); import flow
P = H/'scripts/nano_loop.py'; bad = []
FAKE = r'''#!/usr/bin/env python3
import fcntl, json, os, re, sys
T = os.environ['T']; up = T+'/up'
if '--status' in sys.argv:
    if not os.path.exists(up): sys.exit('away')
    print('{"profile":"turbo"}'); sys.exit(0)
p = sys.stdin.read()
if not os.path.exists(up): sys.exit(2)
with open(T+'/n', 'a+') as f: fcntl.flock(f, 2); f.write('x'); f.flush(); f.seek(0); n = len(f.read())
with open(T+'/prompts', 'a') as f: fcntl.flock(f, 2); f.write(json.dumps(p)+'\n')
if int(os.environ.get('LIFE', 0)) and n % int(os.environ['LIFE']) == 0: os.path.exists(up) and os.remove(up); sys.exit(2)
def out(t): print(json.dumps({'replies': [{'text': t, 'finish_reason': 'stop', 'usage': {'completion_tokens': 5}}]})); sys.exit(0)
if os.environ.get('SLOW'): import time; time.sleep(.2)
if 'MOVE: name' in p: out('because\nMOVE: '+('widen' if p.count('different option number') < 1 else 'finish'))
if 'WINNER: A' in p: a, b = p.split('VERSION A\n')[1].split('\n\nVERSION B\n'); out('WINNER: A' if len(a) > len(b) else 'WINNER: B' if len(b) > len(a) else 'WINNER: TIE')
if 'VERDICT: YES' in p: out('hm VERDICT: YES at first\nVERDICT: '+('NO' if 'WRONG' in p else 'YES'))
if 'Split the task' in p: out('```json\n{"text": "part one"}\n{"text": "part two {{task}}"}\n{"text": "Part  one"}\n```')
if 'still open and needed' in p: out('{"text": "late part"}' if 'late part' not in p and 'ans late' not in p else 'NONE')
if 'Answer only this part' in p: out('ans '+p.split('PART: ')[1][:30])
if 'could break it' in p: out('[{"input": "0 0", "expected": "0", "text": "zero"}]')
if 'YOUR JOB' in p: out('<answer>\n```python\na, b = input().split(); print('+('int(a)+int(b)' if 'expected' in p else 'a+b')+')\n```\n</answer>')
if 'Propose up to 2' in p: out('{"text": "option '+re.search(r'thinking of (.*?)\.', p)[1]+'"}')
if 'clearly different option:' in p: out('{"text": "different option number 1"}')
if 'Each line: {"name"' in p: out('{"name": "A", "value": "1450", "quote": "Pump A runs at 1450 rpm."}\n{"name": "Z", "value": "1", "quote": "Pump Z was invented"}\n'+('{"name": "B", "value": "2900", "quote": "Pump B runs   at 2900 rpm."}' if '- A' in p else ''))
out('<answer>text of some length '+str(len(p) % 7)+'</answer>')
'''
def case(f):
    with tempfile.TemporaryDirectory(prefix='nf-', dir=os.environ.get('TMPDIR')) as t:
        T = Path(t); (T/'bin').mkdir()
        def w(n, s): (T/n).write_text(s); (T/n).chmod(0o755); return T/n
        w('bin/nano-delegate', FAKE); w('bin/gpuq', '#!/bin/bash\necho \'{"result":"preflight_passed"}\'\n'); w('up', 'x'); w('task', 'the task'); w('ctx', 'facts')
        w('bin/nano-swarm-turbo', '#!/bin/bash\necho s >> $T/starts; echo x > $T/up; trap "rm -f $T/up; exit 0" INT; while [ -e $T/up ]; do sleep .05; done\n')
        def run(*a, **e): return subprocess.run([sys.executable, '-B', str(P), *map(str, a)], capture_output=True, text=True, timeout=40, env={**os.environ, 'NANO_BIN': str(T/'bin'), 'NANO_GPUQ': str(T/'bin/gpuq'), 'NANO_LOOP_PAUSE': '0.1', 'T': t, **e})
        def go(loop, *a, rc=0, **e): r = run('run', T/'r', '--task', T/'task', '--context', T/'ctx', '--loop', loop, *a, **e); assert r.returncode == rc, (r.returncode, r.stdout[-700:], r.stderr[-900:]); return r
        try: f(T, w, go, run); print('PASS', f.__doc__)
        except Exception as x: bad.append(1); print('FAIL', f.__doc__, repr(x)[:1200])
rd = lambda T, n: (T/'r'/n).read_text(); rows = lambda T, n: [json.loads(l) for l in rd(T, n).splitlines()]; summ = lambda T: json.loads(rd(T, 'summary.json')); X = H/'examples'
def loop(w, **k): return w('l.json', json.dumps({'until': 'cycle >= 1', **k}))
def t1(T, w, go, run):
    'expressions: values, missing fields, no way out'
    V = {'a': {'score': .5, 'text': 'Hi  there you'}, 'L': [{'score': 1, 'v': 'x'}, {'score': 3}], 'n': 2, 'e': [], 'none': None}
    for e, r in {'a.score >= 0.5 and n < 3': True, 'len(L) + n*2': 6, 'max(L.score)': 3, 'sum(L.score)/2': 2, 'none.score > 1': False, 'quoted("there you", a)': True, 'quoted("you", a)': False, 'not e': True, '"x" in L.v': True, 'min(n, 1)': 1, 'count(L.v)': 1, 'best(L).score': 3, 'max(e)': 0, '-n + 1': -1, '1 < n < 3': True, 'n/0': 0}.items(): flow.names(e, 't'); assert flow.calc(e, V) == r, (e, flow.calc(e, V))
    for e in ('__import__("os")', 'a.__class__()', 'open("x")', '[x for x in L]', 'lambda: 1', 'n**9', 'a[0]', 'len(', 'len()', 'L.append(1)'):
        try: flow.names(e, 't'); raise SystemExit(e)
        except flow.Bad: pass
        except SystemExit as x: raise AssertionError(f'{x} was accepted')
def t2(T, w, go, run):
    'mistakes in a loop file are named before anything runs'
    ok = {'do': 'set', 'name': 'x', 'value': '1'}
    for steps, more, word in (([{'do': 'fly'}], {}, 'must be one of'), ([{'do': 'ask', 'prompt': 'x'}], {}, 'where the answers go'), ([{'do': 'ask', 'prompt': '{{nope}}', 'as': 'a'}], {}, 'nothing ever fills'), ([{'do': 'keep', 'of': 'task', 'as': 'a', 'were': '1'}], {}, 'unknown were'), ([ok], {'until': 'zz > 1'}, 'zz'), ([ok], {'until': ''}, 'no valid expression'),
        ([{'do': 'check', 'of': 'task', 'cmd': 'sh {{task}} {}'}], {}, 'takes no'), ([{'do': 'save', 'of': 'task', 'file': '../x'}], {}, 'plain name'), ([{'do': 'if', 'when': '1', 'then': [{'do': 'ask'}]}], {}, 'step 1.then.1'), ([{'do': 'choose', 'question': 'q', 'from': {'a': {'about': 'x'}}}], {}, 'two named moves')):
        r = run('verify', loop(w, steps=steps, **more)); assert r.returncode == 2 and word in r.stderr, (steps, r.stderr)
    assert run('verify', loop(w, steps=[ok])).returncode == 0; go(loop(w, steps=[{'do': 'fly'}]), rc=2); assert not (T/'n').exists()
def t3(T, w, go, run):
    'example split-and-merge: parts, late parts, report'
    go(X/'split-and-merge.json'); d = rows(T, 'done.jsonl'); assert len(d) == 3 and any('late' in x['text'] for x in d) and all(x['good'] == 3 for x in d), d; assert 'text of some' in rd(T, 'report.txt'); assert summ(T)['reason'] == 'goal reached' and summ(T)['cycles'] == 2
    assert any('PART: part two {{task}}' in json.loads(l) for l in rd(T, '../prompts').splitlines()), 'braces in worker text were filled'
def t4(T, w, go, run):
    'example code-against-tests: a failing solution is repaired through the notes'
    go(X/'code-against-tests.json'); assert 'int(a)+int(b)' in rd(T, 'best.txt') and summ(T)['reason'] == 'goal reached' and summ(T)['cycles'] == 2 and len(rows(T, 'cases.jsonl')) == 1
def t5(T, w, go, run):
    'example decide: the state chooses the move'
    r = go(X/'decide.json'); assert 'move: widen' in r.stdout and 'move: finish' in r.stdout and any('different' in x['text'] for x in rows(T, 'options.jsonl')) and rd(T, 'advice.txt').strip()
def t6(T, w, go, run):
    'example extract-with-evidence: no invented rows, second round finds the rest, ends without progress'
    go(X/'extract-with-evidence.json', '--patience', 2); assert [x['name'] for x in rows(T, 'rows.jsonl')] == ['A', 'B'] and 'no progress' in summ(T)['reason']
def t7(T, w, go, run):
    'a dying server costs no answers and changes no result'
    (T/'up').unlink(); go(X/'split-and-merge.json', '--serve', LIFE='9'); assert len(rows(T, 'done.jsonl')) == 3 and (T/'starts').read_text().count('s') > 2 and not (T/'up').exists()
def t8(T, w, go, run):
    'stopped by time, continued at the same step; finished cycles stay'
    l = loop(w, vars={'k': [{'text': 'x'}]}, steps=[{'do': 'ask', 'times': 3, 'prompt': 'free', 'as': 'a'}, {'do': 'add', 'of': 'a', 'to': 'k'}, {'do': 'repeat', 'max': 2, 'steps': [{'do': 'ask', 'times': 30, 'prompt': 'b', 'as': 'b'}]}], until='cycle >= 2', output=['k'])
    go(l, '--hours', '0.0003', rc=1, SLOW='1'); assert summ(T)['ended'] == 'time is up'; s = json.loads(rd(T, 'state.json')); assert s['cycle'] < 3 and len(s['v']['k']) == 1+3*(s['cycle']-1+(s['pc'] > 1)), s; go(l); assert len(rows(T, 'k.jsonl')) == 7
def t9(T, w, go, run):
    'the loop may be changed while it runs, a faulty change is ignored'
    A = dict(vars={'x': 0}, until='x >= 100', output=['x']); s = lambda n: [{'do': 'ask', 'times': 1, 'prompt': 'p', 'as': 'a'}, {'do': 'set', 'name': 'x', 'value': n}]
    l = loop(w, steps=s('x+1'), **A); r = run('run', T/'r', '--task', T/'task', '--loop', l, '--detach', '--rounds', 400, SLOW='1'); assert r.returncode == 0, r.stderr
    time.sleep(1); l.write_text('{broken'); time.sleep(1); loop(w, steps=s('x+100'), **A)
    for _ in range(80):
        if (T/'r/summary.json').exists(): break
        time.sleep(.1)
    L = rd(T, 'run.log'); assert 'not valid, the old one stays' in L and 'has changed' in L and summ(T)['reason'] == 'goal reached', L[-600:]
with ThreadPoolExecutor(5) as p: list(p.map(case, [v for k, v in list(globals().items()) if re.fullmatch(r't\d+', k)]))
print('ALL PASS' if not bad else f'{len(bad)} FAILED'); sys.exit(bool(bad))
