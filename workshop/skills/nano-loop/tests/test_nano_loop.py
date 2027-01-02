#!/usr/bin/env python3
"""Tests of nano-loop with a stand-in for the model, the server and the queue. No card, no real worker."""
import json, os, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
P = Path(__file__).resolve().parent.parent/'scripts/nano_loop.py'
FAKE = r'''#!/usr/bin/env python3
import fcntl, json, os, re, sys
T = os.environ['T']; up = T+'/up'; turbo = '--turbo' in sys.argv; have = open(up).read().strip() if os.path.exists(up) else None
if '--status' in sys.argv:
    if not have: sys.exit('Nano unavailable')
    print(json.dumps({'profile': have})); sys.exit(int(turbo and have != 'turbo'))
if have != ('turbo' if turbo else 'q8'): print('nano-delegate: unavailable', file=sys.stderr); sys.exit(2)
p = sys.stdin.read(); K = os.environ.get('KIND', '')
with open(T+'/n', 'a+') as f: fcntl.flock(f, 2); f.write('x'); f.flush(); f.seek(0); n = len(f.read())
life = int(os.environ.get('LIFE', 0))
if life and n % life == 0:
    if os.path.exists(up): os.remove(up)
    print(json.dumps({'replies': [{'lane': 1, 'error': 'Connection refused'}]})); sys.exit(1)
def out(t, fin='stop'): print(json.dumps({'replies': [{'lane': 1, 'text': t, 'finish_reason': fin, 'usage': {'completion_tokens': 5}}]})); sys.exit(0)
if 'WINNER: A' in p:
    a, b = p.split('VERSION A\n')[1].split('\n\nVERSION B\n'); out('WINNER: A' if K == 'biased' or a.count('good') > b.count('good') else 'WINNER: B')
if 'VERDICT: PASS' in p: out('VERDICT: PASS' if 'DONE' in p.split('ANSWER TO CHECK')[1].split('Check this')[0] else 'VERDICT: FAIL not done')
if 'VERDICT: REAL' in p: out('VERDICT: WRONG' if 'harmless' in p.split('CLAIM')[1] else 'VERDICT: REAL')
if 'YOUR FOCUS' in p:
    if 'ALREADY KNOWN' in p: out('NONE')
    q = lambda t, x: json.dumps({'title': t, 'quote': x, 'why': 'w'}); out('Here:\n'+q('bug', 'retries is   set to 0')+'\n'+q('made up', 'this text is nowhere')+'\n'+q('harmless', 'a harmless second line')+'\nbroken {')
if 'ITEM' in p:
    if 'item bad' in p: out('<answer>no</answer>')
    out('<answer>DONE</answer>' if 'WHY IT WAS REJECTED' in p else '<answer>half</answer>')
if K == 'evil': out('CHANGE: x\n<answer>\n```python\n'+os.environ['CODE']+'\n```\n</answer>')
if K == 'cut': out('CHANGE: x\n<answer>99', 'length')
if K in ('good', 'biased'): c = p.split('CURRENT VERSION\n')[1].split('\n\nOTHER')[0].count('good') if 'CURRENT VERSION' in p else 0; out('CHANGE: more\n<answer>'+'good '*(c+1)+'</answer>')
m = re.search(r'CURRENT VERSION.*\n(\d+)', p); v = int(m[1]) if m else 0; out(f'CHANGE: count up\n<answer>\n{v+1 if "most important weakness" in p or not m else v-1}\n</answer>')
'''
bad = []
def case(f):
    with tempfile.TemporaryDirectory(prefix='nl-', dir=os.environ.get('TMPDIR')) as t:
        T = Path(t); (T/'bin').mkdir(); (T/'c').mkdir()
        def w(n, s): (T/n).write_text(s); (T/n).chmod(0o755); return T/n
        w('bin/nano-delegate', FAKE); w('up', 'turbo'); w('task', 'the task'); w('c/score.py', 'import sys,json\nv=int(open(sys.argv[1]).read())\nprint(json.dumps({"score":v,"notes":f"got {v}"}))\n')
        w('bin/nano-swarm-turbo', '#!/bin/bash\necho start >> $T/starts; echo turbo > $T/up; trap "rm -f $T/up; echo end >> $T/starts; exit 0" INT; while [ -e $T/up ]; do sleep .05; done\n')
        w('bin/gpuq', '#!/bin/bash\necho "{\\"result\\":\\"${Q:-preflight_passed}\\"}"\n')
        def run(*a, **e): return subprocess.run([sys.executable, '-B', str(P), *map(str, a)], capture_output=True, text=True, timeout=25, env={**os.environ, 'NANO_BIN': str(T/'bin'), 'NANO_GPUQ': str(T/'bin/gpuq'), 'NANO_LOOP_PAUSE': '0.1', 'T': t, **e})
        try: f(T, w, run); print('PASS', f.__doc__)
        except Exception as x: bad.append(f.__doc__); print('FAIL', f.__doc__, repr(x)[:900])
def S(T): return json.loads((T/'r/summary.json').read_text())
def eq(r, rc): assert r.returncode == rc, (r.returncode, r.stdout[-500:], r.stderr[-700:])
def imp(T): return ('improve', T/'r', '--task', T/'task', '--check', f'python3 {T}/c/score.py {{}}')
def t1(T, w, run):
    'improve climbs with a check, stops at the target, continues later'
    eq(run(*imp(T), '--rounds', 3), 0); assert S(T)['score'] == 3; eq(run(*imp(T), '--target', 5), 0); assert S(T)['score'] == 5 and S(T)['rounds'] == 5 and (T/'r/best.txt').read_text() == '5\n'
def t2(T, w, run):
    'a cut answer never becomes a version, patience ends the loop'
    eq(run(*imp(T), '--patience', 2, KIND='cut'), 0); assert S(T)['score'] is None and S(T)['rounds'] == 2
def t3(T, w, run):
    'blind votes accept a real gain'
    eq(run('improve', T/'r', '--task', T/'task', '--criteria', 'c', '--rounds', 3, KIND='good'), 0); assert (T/'r/best.txt').read_text().count('good') == 3
def t4(T, w, run):
    'voters that always prefer A change nothing'
    w('s.md', 'good start\n'); eq(run('improve', T/'r', '--task', T/'task', '--criteria', 'c', '--start', T/'s.md', '--patience', 2, KIND='biased'), 0); assert (T/'r/best.md').exists() and (T/'r/best.md').read_text() == 'good start\n'
def t5(T, w, run):
    'map repeats rejected items, reports the ones that stay wrong, keeps the order'
    w('items', 'item one\nitem bad\nitem two\n'); eq(run('map', T/'r', '--task', T/'task', '--items', T/'items'), 1); R = [json.loads(l) for l in (T/'r/results.jsonl').read_text().splitlines()]
    assert [r['input'] for r in R] == ['item one', 'item bad', 'item two'] and [r['ok'] for r in R] == [True, False, True] and R[0]['tries'] == 2 and R[1]['tries'] == 3 and S(T)['failed_items'] == [1]
def t6(T, w, run):
    'find drops invented quotes and outvoted claims, names file and line, ends when dry'
    w('m.txt', 'first\nretries is set to 0\na harmless second line\n'); eq(run('find', T/'r', '--task', T/'task', '--material', T/'m.txt'), 0); s = json.loads((T/'r/state.json').read_text())
    assert [f['title'] for f in s['found']] == ['bug'] and s['found'][0]['line'] == 2 and [f['title'] for f in s['refused']] == ['harmless'], s; assert 'line 2' in (T/'r/findings.md').read_text()
def t7(T, w, run):
    'a server that dies is started again, the round is repeated, the own server is stopped'
    (T/'up').unlink(); eq(run(*imp(T), '--serve', '--rounds', 4, LIFE='13'), 0); time.sleep(.2); L = (T/'starts').read_text().split(); assert S(T)['score'] >= 3 and L.count('start') >= 2 and not (T/'up').exists(), (S(T), L)
def t15(T, w, run):
    'a check with a relative path is found, a missing one is refused'
    os.chdir('/'); rel = os.path.relpath(T/'c/score.py', '/'); eq(run('improve', T/'r', '--task', T/'task', '--check', f'python3 {rel} {{}}', '--rounds', 1), 0); assert S(T)['score'] == 1; eq(run('improve', T/'r2', '--task', T/'task', '--check', 'python3 nope/x.py {}'), 2)
def t14(T, w, run):
    'map and find also survive a dying server'
    w('items', '\n'.join(f'item {i}' for i in range(12))); eq(run('map', T/'r', '--task', T/'task', '--items', T/'items', '--serve', LIFE='17'), 0); assert S(T)['passed'] == 12
    w('m.txt', 'first\nretries is set to 0\na harmless second line\n'); eq(run('find', T/'r2', '--task', T/'task', '--material', T/'m.txt', '--serve', LIFE='17'), 0); assert json.loads((T/'r2/summary.json').read_text())['findings'] == 1
def t8(T, w, run):
    'without a server: code 3, nothing is started; busy cards are waited for'
    (T/'up').unlink(); eq(run(*imp(T)), 3); eq(run(*imp(T), '--serve', '--hours', '0.0003', Q='queue_conflict'), 1); assert not (T/'starts').exists()
def t9(T, w, run):
    'a running server with the other profile is left alone; other task in the same folder is refused'
    w('up', 'q8'); eq(run(*imp(T), '--serve'), 3); assert not (T/'starts').exists(); w('task', 'other'); eq(run(*imp(T)), 2)
def t10(T, w, run):
    'generated code sees no home, no network, no cards and cannot write outside'
    w('c/run.py', 'import subprocess,sys,json\nr=subprocess.run([sys.executable,sys.argv[1]],capture_output=True,text=True)\nprint(json.dumps({"score":float(r.stdout.strip()=="SAFE"),"notes":r.stdout+r.stderr[-300:]}))\n'); w('c/keep', 'x')
    code = f'''import os,socket
bad=[]
if os.path.exists("$HOME") or os.path.exists("/dev/kfd") or os.path.exists("{T}/task"): bad.append("sees too much")
for h in (("127.0.0.1",8137),("1.1.1.1",53)):
    try: socket.create_connection(h,2); bad.append("network")
    except OSError: pass
for f in ("{T}/c/keep","/usr/x","/srv/x"):
    try: open(f,"w"); bad.append("wrote "+f)
    except OSError: pass
print(bad or "SAFE")'''
    eq(run('improve', T/'r', '--task', T/'task', '--check', f'python3 {T}/c/run.py {{}}', '--suffix', '.py', '--rounds', 1, KIND='evil', CODE=code), 0); assert S(T)['score'] == 1.0, (T/'r/versions.jsonl').read_text()[:900]; assert (T/'c/keep').read_text() == 'x'
def t11(T, w, run):
    'a check that hangs ends in time and counts 0; wrong calls are refused'
    w('c/h.sh', 'sleep 30\n'); eq(run('improve', T/'r', '--task', T/'task', '--check', f'bash {T}/c/h.sh {{}}', '--check-sec', 1, '--rounds', 1), 0); assert S(T)['score'] == 0
    eq(run('improve', T/'r2', '--task', T/'task'), 2); eq(run('improve', T/'r2', '--task', T/'task', '--check', 'true'), 2); eq(run('improve', T/'r2', '--task', T/'none', '--criteria', 'c'), 2); eq(run('improve', T/'r2', '--task', T/'task', '--criteria', 'c', '--lanes', 11), 2)
def t12(T, w, run):
    'background run, note, status, one run per folder, stop'
    w('c/score.py', 'import time\ntime.sleep(.4)\nprint(0)\nraise SystemExit(1)\n'); eq(run(*imp(T), '--detach', '--patience', 999, '--rounds', 999), 0); eq(run(*imp(T)), 2); eq(run('note', T/'r', 'use HINT'), 0); r = run('status', T/'r'); assert r.stdout.startswith('running'), r.stdout
    eq(run('stop', T/'r'), 0)
    for _ in range(100):
        if run('status', T/'r').stdout.startswith('not running'): break
        time.sleep(.1)
    assert S(T)['ended'] == 'stopped on request', S(T)
def t13(T, w, run):
    'final check runs once on the winner'
    w('c/f.py', 'print("held-out ok")\n'); eq(run(*imp(T), '--rounds', 2, '--final-check', f'python3 {T}/c/f.py {{}}'), 0); assert S(T)['final_check'] == 1.0
with ThreadPoolExecutor(5) as p: list(p.map(case, [v for k, v in list(globals().items()) if k[0] == 't' and k[1:].isdigit()]))
print('ALL PASS' if not bad else f'{len(bad)} FAILED'); sys.exit(bool(bad))
