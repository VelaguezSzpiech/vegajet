#!/usr/bin/env python3
"""nano-loop: ten free local Nano workers in a loop that checks its own work. State is on disk, every command can be repeated to continue.

  nano-loop run DIR --task FILE --loop loop.json
        any loop, built from steps for this one request (references/building-blocks.md). May be changed while it runs.
  nano-loop verify loop.json     finds mistakes in a loop without a worker

Shortcuts for three common loops:
  nano-loop improve DIR --task FILE [--start FILE] (--check 'CMD {}' | --criteria TEXT) [--final-check 'CMD {}']
        one text, script or function, better round by round. --check: a program scores every version. --criteria: blind votes by workers.
  nano-loop map DIR --task FILE --items FILE [--check 'CMD {}'] [--tries 3]
        the same task for every line of a file (text or JSON); each answer is checked and repeated if it fails
  nano-loop find DIR --task FILE --material FILE [FILE ...] [--focus 'a;b;c']
        collects findings until nothing new comes; every finding needs an exact quote and two of three votes
  nano-loop status DIR | stop DIR | note DIR "hint for the next rounds"

Common: --context FILE   --hours 1   --rounds 20   --lanes 10   --q8 (Turbo is the default)   --max-tokens 16384   --patience 4
        --detach  run in the background, survives the end of the harness command
        --serve   start the Nano server when none runs, again after each 30-minute lease, stop it at the end
        --check-dir DIR   further folder a check may read (repeatable)

A check gets the path of the version in place of {}. It prints a last line {"score": 0.7, "notes": "what failed"}; without it, exit 0 counts 1 and
everything else 0. Higher is better. It runs in a sandbox: no network, no cards, no home folder, its own folder readable, 60 s, 4 GB.
Exit codes: 0 finished, 1 stopped early or items failed, 2 wrong use, 3 no server (continue later with the same command)."""
import argparse, collections, concurrent.futures as cf, fcntl, hashlib, json, os, re, resource, shlex, shutil, signal, subprocess, sys, tempfile, threading, time
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parent)); import flow
BIN = Path(os.environ.get('NANO_BIN') or __import__('os').path.expandvars('$HOME/.local/bin'))      # absolute: Antigravity profiles have their own HOME
sys.path.insert(0,str((Path.home()/'.local/bin/swarm-delegate').resolve().parent))
sys.path.insert(0,str((BIN/'swarm-delegate').resolve().parent))
import workload
PAUSE = float(os.environ.get('NANO_LOOP_PAUSE', 60)); LOG_LOCK = threading.Lock()
WAYS = {'independent':'Choose the most promising change yourself. You may reconsider the premise or build a new solution.', 'fix': 'Repair the most important weakness named above. Leave what already works unchanged.', 'fresh': 'Start again from the task with a clearly different approach. Do not copy the current version.',
        'simple': 'Make it simpler and shorter without losing anything the task asks for.', 'edge': 'Look for cases the current version handles wrongly or forgets, and handle them.',
        'merge': 'Combine the strongest parts of the current version and the other version shown above.', 'strict': 'Go through the task sentence by sentence and correct every point that is not fully met.'}
LENSES = ['contradictions', 'missing or unhandled cases', 'wrong facts, numbers or units', 'errors in logic or order', 'security and data loss', 'unclear or ambiguous statements', 'unstated assumptions', 'limits and boundary values', 'failures and recovery', 'mismatch between description and content']
class Gone(Exception): pass          # server away: the round is discarded, the state stays
class Stop(Exception): pass
def die(m, rc=2): print('nano-loop:', m, file=sys.stderr); sys.exit(rc)
def save(p, d):
    t = p.with_name(p.name+'.tmp'); t.write_text(d if isinstance(d, str) else json.dumps(d, indent=1, ensure_ascii=False), encoding='utf-8'); os.replace(t, p)
def short(s, n): s = str(s); return s if len(s) <= n else s[:n//2]+'\n[...]\n'+s[-n//2:]
def answer(t):
    """the part between the answer tags, without one code fence around all of it"""
    m = re.search(r'<answer>\s*\n?(.*)</answer>', t, re.S | re.I)
    if not m: return None
    s = m[1].strip('\n'); f = re.fullmatch(r'\s*```[^\n]*\n(.*?)\n?```\s*', s, re.S); s = f[1] if f else s
    return s.rstrip()+'\n' if s.strip() else None
def norm(s): return re.sub(r'\s+', ' ', s).strip()

class Loop:
    def __init__(self, a):
        self.a, self.dir, self.server = a, Path(a.dir).resolve(), None; self.dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.lock = open(self.dir/'.lock', 'a')
        try: fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: die(f'{self.dir} is already running: nano-loop status {self.dir}')
        read = lambda f: Path(f).read_text(encoding='utf-8'); self.task = read(a.task).strip() or die('empty task'); self.context = read(a.context).strip() if a.context else ''
        spec = {'mode': a.mode, 'task': self.task, 'context': self.context, 'check': a.check, 'criteria': getattr(a, 'criteria', None),
                'backend': getattr(a, 'backend', 'nano'), 'profile': 'q8' if a.q8 else 'turbo'}
        for k in ('start', 'items'): spec[k] = read(getattr(a, k)) if getattr(a, k, None) else None
        if a.mode == 'run':                                          # the loop file itself may change, its material and task may not
            try: self.flow = None; spec['files'] = {k: (Path(a.loop).parent/f).read_text(encoding='utf-8') for k, f in json.loads(read(a.loop)).get('files', {}).items()}
            except (OSError, ValueError, AttributeError) as e: die(f'{a.loop}: {e}')
        if getattr(a,'expected',None):
            self.expected=read(a.expected).splitlines()
            spec['reference_hash']=hashlib.sha256(json.dumps(self.expected).encode()).hexdigest()
        spec['material'] = [[f, read(f)] for f in getattr(a, 'material', None) or []]; key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        self.fast = False
        if a.backend=='nano' and a.lanes<=4:
            status = subprocess.run([str(BIN/'nano-delegate'),'--status'],capture_output=True,text=True,timeout=10)
            self.fast = status.returncode!=0 or json.loads(status.stdout).get('profile')==('fast' if a.q8 else 'fast-turbo')
        self.spec, self.file = spec, self.dir/'state.json'; self.s = json.loads(self.file.read_text()) if self.file.exists() else {'key': key, 'round': 0, 'calls': 0, 'tokens': 0, 'dry': 0}
        if 'ways' in self.s: self.s['ways'].setdefault('independent',[1,2])
        if self.s['key'] != key: die(f'{self.dir} belongs to another task, check or material: use a new folder')
        (self.dir/'STOP').unlink(missing_ok=True); self.end = time.time()+a.hours*3600; self.pool = cf.ThreadPoolExecutor(a.lanes); self.slots = list(range(1, a.lanes+1))
    def log(self, *m):
        with LOG_LOCK: print(time.strftime('%H:%M:%S'), *m, flush=True)
    def keep(self):
        with LOG_LOCK: save(self.file, self.s)
    def halt(self):
        if (self.dir/'STOP').exists(): raise Stop('stopped on request')
        if time.time() > self.end: raise Stop('time is up')

    # --- workers -----------------------------------------------------------------------------------------------------------
    def backend_cmd(self):
        b = getattr(self.a, 'backend', 'nano')
        if b == 'hy41': return [str(BIN/'hy41-delegate'), '--repeat-guard']
        if b == 'qwen4': return [str(BIN/'qwen4-delegate')]
        if b == 'ds41': return [str(BIN/'ds41-delegate')]
        if b == 'router': return [str(BIN/'swarm-delegate'), '--router', '--stateless-worker']
        return [str(BIN/'nano-delegate'), *(['--profile','fast' if self.a.q8 else 'fast-turbo'] if self.fast else [] if self.a.q8 else ['--turbo'])]
    def nano(self, *a, stdin=None): return subprocess.run([*self.backend_cmd(), *a], input=stdin, capture_output=True, text=True, timeout=3900)
    def up(self):
        probe=self.nano('--status')
        if probe.returncode: return False
        if self.a.backend!='nano': return True
        want=('fast' if self.a.q8 else 'fast-turbo') if self.fast else ('q8' if self.a.q8 else 'turbo')
        try: return json.loads(probe.stdout).get('profile')==want
        except (ValueError,AttributeError): return False
    def one(self, prompt, assigned=None):
        with LOG_LOCK: lane = self.slots.pop()
        eff = assigned or getattr(self.a, 'effort', 'max') or 'max'
        if eff=='auto': eff='high' if self.a.mode=='find' else 'max'
        try: r = self.nano('--json', '--lane', str(lane), '--effort', eff, '--max-tokens', str(self.a.max_tokens), stdin=prompt)
        except subprocess.TimeoutExpired: return None
        finally:
            with LOG_LOCK: self.slots.append(lane)
        try: x = json.loads(r.stdout)['replies'][0]
        except (ValueError, KeyError, IndexError): x = {'error': (r.stderr or 'no reply')[-300:]}
        with LOG_LOCK:
            self.s['calls'] += 1
            self.s['tokens'] += sum((x.get(k) or {}).get('completion_tokens',0) for k in ('usage','first_usage'))
            with (self.dir/'timings.jsonl').open('a') as f:
                print(json.dumps(dict(lane=lane,finish=x.get('finish_reason'),metrics=x.get('swarm_metrics'))),file=f)
        return x['text'] if x.get('text') and x.get('finish_reason') == 'stop' and not x.get('error') else None
    def ask(self, prompts):
        """all prompts, ten at a time; None for a failed or cut answer. The same beginning comes first in every prompt: the server reads it once."""
        self.halt(); self.nth += 1; keys = [(self.nth, i, p) for i, p in enumerate(prompts)]; left = [k for k in keys if k not in self.memo]
        for k, x in zip(left, self.pool.map(self.one, [k[2] for k in left])):
            if x is not None: self.memo[k] = x                        # kept until the round is complete: a round longer than a lease also gets done
        r = [self.memo.get(k) for k in keys]
        if any(k not in self.memo for k in left) and not self.up(): raise Gone
        return r
    def head(self):
        n = self.dir/'NOTES.md'; notes = n.read_text(encoding='utf-8').strip() if n.exists() else ''
        return (f'MATERIAL\n{self.context}\n\n' if self.context else '')+f'TASK\n{self.task}\n'+(f'\nHINTS FROM THE COORDINATOR\n{short(notes, 4000)}\n' if notes else '')

    # --- server ------------------------------------------------------------------------------------------------------------
    def serve(self):
        """a ready server, or Stop when time is up. Starts one only with --serve and only when nothing holds or waits for the cards."""
        while True:
            self.halt()
            if self.up(): return
            t = self.nano('--status').stderr
            if self.server and self.server.poll() is None: time.sleep(min(5, PAUSE)); continue
            r = subprocess.run([str(BIN/'nano-delegate'), '--status'], capture_output=True, text=True)
            if '"profile"' in r.stdout: raise Stop('NO SERVER: a server with the other profile is running, it was left alone')
            if not self.a.serve: raise Stop('NO SERVER: '+(t.strip() or 'not reachable'))
            try: q = json.loads(subprocess.run([os.environ.get('NANO_GPUQ', 'gpuq'), 'explain', '--cards', '0,1,2'], capture_output=True, text=True, timeout=60).stdout)
            except (OSError, ValueError, subprocess.TimeoutExpired): q = {}
            if q.get('result') == 'preflight_passed':
                b = getattr(self.a, 'backend', 'nano')
                if b == 'hy41': cmd, name = [str(BIN/'vegajet-hy41'), '--stock'], 'vegajet-hy41 --stock'
                elif b == 'qwen4': cmd, name = [str(BIN/'vegajet-qwen4'), '--effort', 'xhigh', '--park-gb', '8'], 'vegajet-qwen4'
                elif b == 'ds41': cmd, name = [str(BIN/'vegajet-ds41-iq1m')], 'vegajet-ds41-iq1m'
                elif b=='router': raise Stop('NO SERVER: start the configured router and backend')
                else: name = ('nano-fast' if self.a.q8 else 'nano-fast-turbo') if self.fast else 'nano-swarm' if self.a.q8 else 'nano-swarm-turbo'; cmd = [str(BIN/name)]
                self.log('starting', name, '(log: server.log)')
                with open(self.dir/'server.log', 'a') as f: self.server = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=f, start_new_session=True,
                                                                                                  preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))   # ignored in background shells, then it could not be stopped
                time.sleep(min(5, PAUSE))
            else: self.log('cards are not free:', q.get('result', 'queue does not answer')+', waiting'); time.sleep(PAUSE)
    def close(self):
        if self.server and self.server.poll() is None:
            os.killpg(self.server.pid, signal.SIGINT)                  # the same as Ctrl+C in its terminal
            try: self.server.wait(180)
            except subprocess.TimeoutExpired: self.log('the server is still ending, look at gpuq status')

    # --- checks -----------------------------------------------------------------------------------------------------------
    def check(self, text, cmd=None, item=None):
        """-> (score, notes). The version is untrusted: it only runs inside bubblewrap."""
        cmd = whole(cmd or self.a.check, Path(self.a.loop).parent if self.a.mode == 'run' else '.')
        with tempfile.TemporaryDirectory() as t:
            f = Path(t)/('candidate'+(Path(self.a.start).suffix if getattr(self.a, 'start', None) else self.a.suffix)); f.write_text(text, encoding='utf-8'); w = [x.replace('{}', '/tmp/work/'+f.name).replace('{item}', '/tmp/work/item.txt') for x in shlex.split(cmd)]
            if item is not None: (Path(t)/'item.txt').write_text(item,encoding='utf-8')
            binds = [x for d in check_dirs(self.a, cmd) for x in ('--ro-bind', str(d), str(d))]
            box = ['bwrap', '--ro-bind', '/', '/', '--tmpfs', '/home', '--tmpfs', '/root', '--tmpfs', '/tmp', '--tmpfs', '/run', '--tmpfs', '/mnt', '--dev', '/dev', '--proc', '/proc', *binds, '--bind', t, '/tmp/work', '--chdir', '/tmp/work',
                   '--unshare-all', '--die-with-parent', '--new-session', '--clearenv', '--setenv', 'PATH', '/usr/local/bin:/usr/bin:/bin', '--setenv', 'HOME', '/tmp/work', '--setenv', 'LANG', 'C.UTF-8']
            def limit(): resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30)); resource.setrlimit(resource.RLIMIT_FSIZE, (256 << 20, 256 << 20)); resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            with tempfile.TemporaryFile() as o:
                try: rc = subprocess.run([*box, '--', *w], stdin=subprocess.DEVNULL, stdout=o, stderr=subprocess.STDOUT, timeout=self.a.check_sec, preexec_fn=limit).returncode
                except subprocess.TimeoutExpired: return 0.0, f'did not finish within {self.a.check_sec} s'
                o.seek(max(0, o.seek(0, 2)-20000)); out = o.read().decode(errors='replace').strip()
        if rc and out.startswith('bwrap:'):
            raise Stop('Checker sandbox failed: '+out[:300])
        try:
            d = json.loads(out.splitlines()[-1]); v = float(d['score'])
            if v == v and abs(v) != float('inf'): return v, short(d.get('notes') or '\n'.join(out.splitlines()[:-1]), 3000)
        except (ValueError, KeyError, IndexError, TypeError): pass
        return float(rc == 0), short(out, 3000) or f'exit code {rc}'

    # --- improve ----------------------------------------------------------------------------------------------------------
    def dirs(self, cmd): return check_dirs(self.a, whole(cmd, Path(self.a.loop).parent))
    def save(self, p, d): save(p, d)
    def checks(self, texts, cmd):
        with cf.ThreadPoolExecutor(4) as p: return list(p.map(lambda t: self.check(t, cmd), texts))
    def custom(self):
        try: return flow.Flow(self, answer).run()
        except flow.Bad as e: print('nano-loop:', e, file=sys.stderr); raise Stop(f'the loop file is not valid: {e}')
    def votes(self, new, old, n, crit=None):
        """n blind votes, half with exchanged order because models prefer a position. -> votes for new, valid votes"""
        P = [f'{self.head()}\nCRITERIA\n{crit or self.spec["criteria"]}\n\nVERSION A\n{x}\n\nVERSION B\n{y}\n\nWhich version meets the task and the criteria better? Longer is not better. Judge only what is written. Give one reason, then a last line: WINNER: A, WINNER: B or WINNER: TIE'
             for i in range(n) for x, y in [(new, old) if i % 2 == 0 else (old, new)]]
        w = [re.findall(r'WINNER:\W*(A|B|TIE)\b', r or '', re.I) for r in self.ask(P)]; v = [(x[-1].upper(), 'AB'[i % 2]) for i, x in enumerate(w) if x]
        return sum(x == y for x, y in v), len(v)
    def improve(self):
        s = self.s
        if 'best' not in s:
            s.update(best=self.spec['start'] or '', score=None, notes='', second='', lessons=[], ways={k: [1, 2] for k in WAYS})
            if s['best'] and self.a.check: s['score'], s['notes'] = self.check(s['best']); self.log(f'start scores {s["score"]:g}')
            s['first_score'] = s['score']
        while s['round'] < self.a.rounds and s['dry'] < self.a.patience:
            if self.a.check and self.a.target is not None and s['score'] is not None and s['score'] >= self.a.target: break
            self.turn(self.improve_round)
        rest = {}
        if self.a.final_check and s['best']: v, m = self.check(s['best'], self.a.final_check); rest = {'final_check': v, 'final_notes': m}; self.log(f'final check {v:g}')
        self.report({'score_start': s['first_score'], 'score': s['score'], 'result': str(self.dir/('best'+self.suffix())), 'lessons': s['lessons'], **rest}); return 0
    def suffix(self): return Path(self.a.start).suffix if self.a.start else self.a.suffix
    def improve_round(self):
        s, n = self.s, self.a.lanes; have = bool(s['best']); usable = [k for k in WAYS if k != 'merge' or s['second']]
        # One open strategy, then suggestions for diversity. Keep explicit task constraints.
        rank = sorted(usable, key=lambda k: -s['ways'][k][0]/s['ways'][k][1]); ways = (usable+[rank[i % 2] for i in range(n)])[:n] if have else ['independent']*n
        body = self.head()+(f'\nCRITERIA\n{self.spec["criteria"]}\n' if self.spec['criteria'] else '')
        if have: body += f'\nCURRENT VERSION'+(f' (score {s["score"]:g})' if s['score'] is not None else '')+f'\n{s["best"]}\n'+(f'\nWHAT THE CHECK SAYS ABOUT IT\n{s["notes"]}\n' if s['notes'] else '')
        if s['second']: body += f'\nOTHER VERSION\n{s["second"]}\n'
        if s['lessons']: body += '\nPRIOR RESULTS. Revisit an idea if you have new evidence\n'+'\n'.join('- '+x for x in s['lessons'][-12:])+'\n'
        P = [f'{body}\nYOUR JOB\nWorker {i+1} of {n}. Choose your own method. {("Optional starting point: "+WAYS[w]) if have and w!="independent" else WAYS["independent"]}\nFirst one line: CHANGE: what you do differently. Then the complete result, not a part of it, between <answer> and </answer>.' for i, w in enumerate(ways)]
        cand, seen = [], {norm(s['best'])}
        for w, r in zip(ways, self.ask(P)):
            t = answer(r or '')
            if t and norm(t) not in seen: seen.add(norm(t)); m = re.search(r'CHANGE:\s*(.+)', r); cand.append({'way': w, 'text': t, 'change': short(m[1].strip() if m else w, 160)})
        if not cand: s['dry'] += 1; self.log(f'round {s["round"]+1}: no usable version'); return
        if self.a.check:
            with cf.ThreadPoolExecutor(4) as p:
                for c, (v, m) in zip(cand, p.map(lambda c: self.check(c['text']), cand)): c['score'], c['notes'] = v, m
            cand.sort(key=lambda c: -c['score']); top = cand[0]; won = s['score'] is None or top['score'] > s['score']
        else:
            if not have:                                               # first round: knock-out among the drafts
                pool = cand[:]
                while len(pool) > 1: pool = [x if (lambda v: v[0]*2 >= v[1])(self.votes(x['text'], y['text'], 2)) else y for x, y in zip(pool[::2], pool[1::2])]+(pool[-1:] if len(pool) % 2 else [])
                top, won = pool[0], True
            else:
                for c in cand: c['v'] = self.votes(c['text'], s['best'], 2)[0]
                cand.sort(key=lambda c: -c['v']); top = cand[0]; v, m = self.votes(top['text'], s['best'], 10) if top['v'] == 2 else (0, 0); won = m >= 6 and v >= 0.7*m   # a clear majority, not a lucky vote
                top['votes'] = f'{v} of {m}'
            top.update(score=None, notes='')
        if have:
            for c in cand: s['ways'][c['way']][1] += 1
            if won: s['ways'][top['way']][0] += 1
        rest = [c for c in cand if c is not top]
        if won: s['second'] = s['best'] or (rest[0]['text'] if rest else ''); s.update(best=top['text'], score=top['score'], notes=top['notes'], dry=0)
        else: s['dry'] += 1; s['second'] = top['text']
        said = lambda c: f'{c["change"]}'+(f' -> {c["score"]:g}: {short(norm(c["notes"]), 120)}' if self.a.check else ' -> lost the vote')
        s['lessons'] = (s['lessons']+[said(c) for c in (rest if won else cand)[-4:]])[-40:]
        save(self.dir/('best'+self.suffix()), s['best'])
        with open(self.dir/'versions.jsonl', 'a', encoding='utf-8') as f: [f.write(json.dumps({'round': s['round']+1, 'kept': won and c is top, **c}, ensure_ascii=False)+'\n') for c in cand]
        self.log(f'round {s["round"]+1}: {"BETTER" if won else "no gain"}, '+(f'best score {s["score"]:g}' if self.a.check else f'votes {top.get("votes", "first draft")}')+f', {len(cand)} versions, {top["change"]}')

    # --- map --------------------------------------------------------------------------------------------------------------
    def check_item(self,items,i,text):
        if self.a.expected:
            ok = text.removesuffix('\n') == self.expected[i]
            return float(ok), 'match' if ok else 'answer differs from expected text'
        return self.check(text,item=items[i])

    def map(self):
        items = [l for l in self.spec['items'].splitlines() if l.strip()]; s = self.s; s.setdefault('done', {}); s.setdefault('open', {}); s['total'] = len(items)
        items or die('no items')
        if self.a.expected and len(items)!=len(self.expected):
            die('--expected needs one reference line per nonempty item')
        todo = collections.deque(i for i in range(len(items)) if str(i) not in s['done'])
        if todo:
            self.serve()
            with cf.ThreadPoolExecutor(4) as checks:
                size = self.a.batch_size
                if size>1 and len(todo)>=50 and not s['open']:
                    pilot = [todo.popleft() for _ in range(50)]
                    start = time.monotonic()
                    self.map_stream(items,collections.deque(pilot),checks)
                    elapsed = time.monotonic()-start
                    effort = 'medium' if self.a.effort=='auto' else self.a.effort
                    def generate(prompt):
                        self.halt()
                        return self.one(prompt,effort)
                    def verify(i,text):
                        score,_ = checks.submit(self.check_item,items,i,text).result()
                        return score >= (1 if self.a.target is None else self.a.target)
                    trial = workload.batch_trial(self.head(),items,pilot,size,generate,self.pool,s['done'],elapsed,verify)
                    save(self.dir/'batch-trial.json',trial)
                    self.log('batch trial',trial)
                    if trial['enabled']:
                        self.checked_groups(items,todo,checks,size,generate)
                self.map_stream(items,todo,checks)
        rows = [{'item': i, 'input': items[i], **s['done'][str(i)]} for i in range(len(items))]; save(self.dir/'results.jsonl', ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows))
        save(self.dir/'failures.jsonl',''.join(json.dumps(dict(id=r['item'],task=self.task,reproducer=r['input']+'\n'+r['why']))+'\n' for r in rows if not r['ok']))
        bad = [r['item'] for r in rows if not r['ok']]; self.report({'items': len(items), 'passed': len(items)-len(bad), 'failed_items': bad, 'result': str(self.dir/'results.jsonl')}); return int(bool(bad))
    def checked_groups(self,items,todo,checks,size,generate):
        # Bound speculative work and fall back to single requests at the first discrepancy.
        while len(todo)>=size:
            self.halt()
            groups = [[todo.popleft() for _ in range(size)] for _ in range(min(self.a.lanes,len(todo)//size))]
            head = self.head()
            jobs = {self.pool.submit(generate,workload.grouped_prompt(head,items,g)):g for g in groups}
            failed = []
            for job in cf.as_completed(jobs):
                group = jobs[job]
                answers = workload.grouped_answers(job.result(),group)
                if answers is None:
                    failed.extend(group)
                    continue
                validation = {checks.submit(self.check_item,items,i,answers[i]):i for i in group}
                for check,i in validation.items():
                    score,_ = check.result()
                    if score >= (1 if self.a.target is None else self.a.target):
                        self.s['done'][str(i)] = dict(ok=True,answer=answers[i],tries=1)
                    else:
                        failed.append(i)
                self.keep()
            if failed:
                for i in failed:
                    if self.a.tries==1:
                        self.s['done'][str(i)] = dict(ok=False,answer=None,tries=1,why='batch output or verification failed')
                    else:
                        self.s['open'][str(i)] = dict(n=1,text='',why='batch output or verification failed')
                        todo.appendleft(i)
                self.keep()
                self.log('disabling grouping after invalid or failed results',len(failed))
                break

    def map_stream(self, items, todo, checks):
        """Refill a slot after each completion. Checkpoints survive server loss."""
        s = self.s
        active = {}
        verifying = {}
        while todo or active or verifying:
            self.halt()
            while todo and len(active)<self.a.lanes and len(verifying)<2*self.a.lanes:
                i = todo.popleft()
                old = s['open'].get(str(i),{})
                prompt = self.head()+'\nDo the task for one item. If evidence is insufficient, say so. Return only <answer>...</answer>.\nITEM\n'+items[i]
                if old:
                    prompt += '\nEARLIER ANSWER\n'+old['text']+'\nWHY IT WAS REJECTED. Reassess the feedback and choose a better approach\n'+old['why']
                effort = self.a.effort
                if effort=='auto':
                    effort = 'max' if old else 'high' if not self.a.check else 'medium'
                active[self.pool.submit(self.one,prompt,effort)] = (i,None)
            finished,_ = cf.wait([*active,*verifying],return_when=cf.FIRST_COMPLETED)
            for future in finished:
                if future in verifying:
                    i,text = verifying.pop(future)
                    score,why = future.result()
                    ok = score >= (1 if self.a.target is None else self.a.target)
                else:
                    i,text = active.pop(future)
                    reply = future.result()
                    if reply is None and not self.up():
                        todo.appendleft(i)
                        self.serve()
                        continue
                    if text is None:
                        text = answer(reply or '')
                        if text and self.a.check:
                            verifying[checks.submit(self.check_item,items,i,text)] = (i,text)
                            continue
                        if text:
                            prompt = self.head()+'\nCheck independently against the task. End with VERDICT: PASS or VERDICT: FAIL and a reason.\nITEM\n'+items[i]+'\nANSWER TO CHECK\n'+text
                            active[self.pool.submit(self.one,prompt)] = (i,text)
                            continue
                        ok,why = False,'missing complete answer tags'
                    else:
                        why = short((reply or 'missing verdict').strip(),1500)
                        ok = bool(re.fullmatch(r'VERDICT:\s*PASS[.!]?',why.splitlines()[-1].strip(),re.I)) if why else False
                key = str(i)
                n = s['open'].get(key,{}).get('n',0)+1
                if ok or n>=self.a.tries:
                    s['done'][key] = dict(ok=ok,answer=text,tries=n,**({} if ok else {'why':why}))
                    s['open'].pop(key,None)
                else:
                    s['open'][key] = dict(n=n,text=text or '',why=why)
                    todo.append(i)
                s['round'] += 1
                self.keep()

    # --- find -------------------------------------------------------------------------------------------------------------
    def find(self):
        s = self.s; s.setdefault('found', []); s.setdefault('refused', [])
        while s['round'] < self.a.rounds and s['dry'] < min(self.a.patience, 3): self.turn(self.find_round)
        F = sorted(s['found'], key=lambda f: -f['votes']); save(self.dir/'findings.md', '# Findings, not yet checked by the coordinator\n\n'+('\n'.join(f'## {i}. {f["title"]}\n- Where: {f["file"]}, line {f["line"]}\n- Quote: `{f["quote"]}`\n- Why: {f["why"]}\n- Votes: {f["votes"]} of 3\n' for i, f in enumerate(F, 1)) or 'None.\n'))
        self.report({'findings': len(F), 'refused': len(s['refused']), 'result': str(self.dir/'findings.md')}); return 0
    def find_round(self):
        s = self.s; M = self.spec['material']; mat = '\n\n'.join(f'FILE {f}\n{t}' for f, t in M); h = f'{mat}\n\n{self.head()}'
        focus = [x.strip() for x in self.a.focus.split(';') if x.strip()] if self.a.focus else LENSES; known = '\n'.join('- '+f['title'] for f in (s['found']+s['refused'])[-80:])
        if not self.a.focus:
            focus = ['Choose the most important question from the evidence yourself.'] + [
                'Possible angle: '+lens+'. Follow stronger evidence if you find it.' for lens in LENSES]
        P = [f'{h}\n'+(f'\nALREADY KNOWN, DO NOT REPEAT\n{known}\n' if known else '')+f'\nYOUR FOCUS\n{focus[(s["round"]*self.a.lanes+i) % len(focus)]}\n\nReport the strongest new findings supported by the evidence. One JSON object per line and nothing else: {{"title": "...", "quote": "words copied exactly from the material, one line", "why": "..."}}\nIf there is nothing new, write NONE.' for i in range(self.a.lanes)]
        new, seen = [], {norm(f['quote']) for f in s['found']+s['refused']}; nowhere = 0
        for r in self.ask(P):
            for l in (r or '').splitlines():
                try: d = json.loads(l.strip().strip('`').rstrip(',')); f = {k: norm(str(d[k])) for k in ('title', 'quote', 'why')}
                except (ValueError, KeyError, TypeError): continue
                if len(f['quote']) < 8 or f['quote'] in seen: continue
                seen.add(f['quote']); at = next(((n, t) for n, t in M if f['quote'] in norm(t)), None)
                if not at: nowhere += 1; continue                       # an invented quote: the cheapest filter against made-up findings
                k = next((i for i, x in enumerate(at[1].splitlines(), 1) if f['quote'] in norm(x)), None); new.append({**f, 'file': at[0], 'line': k or 'several'})
        V = self.ask([f'{h}\n\nCLAIM\n{f["title"]}\nQuote: {f["quote"]}\nReason given: {f["why"]}\n\nTry to refute this claim with the material. It counts only if it is true, matters for the task and is not handled elsewhere in the material. End with one line: VERDICT: REAL or VERDICT: WRONG' for f in new for _ in range(3)]) if new else []
        good = 0
        for i, f in enumerate(new):
            f['votes'] = sum(bool(re.search(r'VERDICT:\W*REAL', v or '', re.I)) for v in V[3*i:3*i+3]); ok = f['votes'] >= 2; good += ok; s['found' if ok else 'refused'].append(f)
        s['dry'] = 0 if good else s['dry']+1; self.log(f'round {s["round"]+1}: {good} new, {len(new)-good} refused by vote, {nowhere} with an invented quote, {len(s["found"])} in total')

    # --- frame ------------------------------------------------------------------------------------------------------------
    def turn(self, f):
        """one round. If the server leaves in the middle, the round is undone and repeated on the next one."""
        before = json.dumps(self.s)
        self.memo = {}
        while True:
            self.serve(); self.nth = 0
            try: f(); self.s['round'] += 1; self.keep(); return
            except Gone: c = {k: self.s[k] for k in ('calls', 'tokens')}; self.s.clear(); self.s.update(json.loads(before), **c); self.log('the server has ended, the open questions of this round are asked again')
    def report(self, d): self.done = {**d, 'rounds': self.s['round'], 'worker_calls': self.s['calls'], 'tokens': self.s['tokens']}
    def run(self):
        monitor = workload.Monitor()
        prior = sum(x["ok"] for x in self.s.get("done",{}).values()) if self.a.mode=="map" else 0
        rc, why = 1, None; self.done = {}
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(Stop('terminated')))
        try: rc = self.custom() if self.a.mode == 'run' else getattr(self, self.a.mode)(); why = 'finished'
        except Stop as e: why = str(e); rc = 3 if why.startswith('NO SERVER') else 1
        except KeyboardInterrupt: why = 'interrupted'
        finally:
            self.keep(); self.pool.shutdown(wait=True, cancel_futures=True); self.close()
        d = {'mode': self.a.mode, 'ended': why, **(self.done or {'rounds': self.s['round'], 'worker_calls': self.s['calls'], 'tokens': self.s['tokens'], 'continue': 'the same command again'})}
        verified = sum(x['ok'] for x in self.s.get('done',{}).values())-prior if self.a.mode=='map' and self.a.check else None
        d['performance'] = monitor.finish(verified)
        save(self.dir/'summary.json', d); print(json.dumps(d, indent=1, ensure_ascii=False)); return rc

def whole(cmd, base='.'):
    """files of a check get their full path (the sandbox runs elsewhere); relative ones count from the loop file, else from the current folder"""
    r = []
    for x in shlex.split(cmd or ''):
        p = Path(base)/x
        if '{}' not in x and not x.startswith('-') and p.is_file(): x = str(p.absolute())
        elif '{}' not in x and '/' in x and re.fullmatch(r'[\w./+-]+\.(py|sh|js|pl|rb)', x): die(f'the check names {x}, which does not exist')
        r.append(x)
    return shlex.join(r)
def check_dirs(a, cmd):
    """what a check may read: the folder of its own script and the folders named with --check-dir"""
    r = []
    for x in [*shlex.split(cmd or ''), *a.check_dir]:
        p = Path(x)
        if '{}' in x or not p.exists() or x in a.check_dir and not p.is_dir(): continue
        if '/' in x or p.is_file(): d = p.resolve() if p.is_dir() else p.resolve().parent; r.append(d)
    r = [d for d in dict.fromkeys(r) if not str(d).startswith(('/usr', '/bin', '/lib'))]
    for d in r:
        if d in (Path('/'), Path('/home'), Path.home(), Path(__import__('os').path.expandvars('$HOME')), Path('/tmp')) or any(p.startswith('.') and p != '.agents' for p in d.parts[3:4]) and str(d).startswith('/home/'): die(f'the check lies in {d}: put it into a folder of its own, everything there becomes readable for generated code')
    return r
def main(argv):
    if argv[:1] and argv[0] in ('status', 'stop', 'note'):
        if len(argv) != (3 if argv[0] == 'note' else 2): die(__doc__)
        d = Path(argv[1]).resolve(); (d/'state.json').exists() or (d/'run.log').exists() or die(f'{d} is no run folder')
        if argv[0] == 'stop': (d/'STOP').touch(); print('stops after the requests that are running'); return 0
        if argv[0] == 'note':
            with open(d/'NOTES.md', 'a', encoding='utf-8') as f: f.write(argv[2].strip()+'\n')
            print('every worker sees it from the next round on'); return 0
        with open(d/'.lock', 'a') as l:
            try: fcntl.flock(l, fcntl.LOCK_EX | fcntl.LOCK_NB); on = False
            except BlockingIOError: on = True
        s = json.loads((d/'state.json').read_text()) if (d/'state.json').exists() else {}; print('running' if on else 'not running', {k: s[k] for k in ('round', 'score', 'dry', 'calls', 'tokens', 'total') if k in s}, *([f'{len(s["done"])} items done'] if 'done' in s else []), *([f'{len(s["found"])} findings'] if 'found' in s else []))
        if (d/'run.log').exists(): print('\n'.join(short(x, 300) for x in (d/'run.log').read_text(errors='replace').splitlines()[-8:]))
        elif (d/'summary.json').exists() and not on: print((d/'summary.json').read_text())
        return 0
    if argv[:1] == ['verify']:
        if len(argv) != 2: die(__doc__)
        try: F = json.loads(Path(argv[1]).read_text(encoding='utf-8')); c = flow.verify(F); [(Path(argv[1]).parent/f).is_file() or die(f'{f} does not exist') for f in F.get('files', {}).values()]
        except (OSError, ValueError, flow.Bad) as e: die(f'{argv[1]}: {e}')
        print(f'OK: {len(F["steps"])} steps, {len(c)} checks'); return 0
    p = argparse.ArgumentParser(prog='nano-loop', usage=__doc__, add_help=True, allow_abbrev=False); q = p.add_subparsers(dest='mode', required=True)
    for m in ('run', 'improve', 'map', 'find'):
        x = q.add_parser(m, usage=__doc__, allow_abbrev=False); x.add_argument('dir'); x.add_argument('--task', required=True); x.add_argument('--context'); x.add_argument('--check'); x.add_argument('--check-dir', action='append', default=[]); x.add_argument('--check-sec', type=int, default=60)
        x.add_argument('--hours', type=float, default=1); x.add_argument('--rounds', type=int, default=20); x.add_argument('--lanes', type=int, default=10); x.add_argument('--patience', type=int, default=4); x.add_argument('--max-tokens', type=int, default=16384); x.add_argument('--target', type=float); x.add_argument('--suffix', default='.txt')
        x.add_argument('--backend', choices=('nano', 'hy41', 'qwen4', 'ds41', 'router'), default='nano')
        x.add_argument('--effort', choices=('auto','max', 'high', 'medium', 'low', 'off'), default='max')
        profile=x.add_mutually_exclusive_group()
        profile.add_argument('--q8',dest='q8',action='store_true',default=False)
        profile.add_argument('--turbo',dest='q8',action='store_false')
        for o in ('--detach', '--serve'): x.add_argument(o, action='store_true')
        if m == 'run': x.add_argument('--loop', required=True)
        if m == 'improve': x.add_argument('--start'); x.add_argument('--criteria'); x.add_argument('--final-check')
        if m == 'map':
            x.add_argument('--items',required=True)
            x.add_argument('--expected',help='exact plain-text reference lines, never sent to workers')
            x.add_argument('--tries',type=int,default=3)
            x.add_argument('--batch-size',type=int,choices=(1,4,5,6,7,8),default=1,
                           help='opt in to a 50-item parity and speed trial with an item-specific checker')
        if m == 'find': x.add_argument('--material', nargs='+', required=True); x.add_argument('--focus')
    a = p.parse_args(argv)
    if getattr(a,'expected',None):
        if a.check or a.target is not None: die('--expected is a separate exact verifier; omit --check and --target')
        if not Path(a.expected).is_file(): die('missing reference file')
    if not getattr(a,'expected',None) and getattr(a,'batch_size',1)>1 and (not a.check or '{item}' not in a.check):
        die('--batch-size requires --check with both {} (answer) and {item} (input) paths')
    if getattr(a,'tries',1)<1: die('--tries must be positive')
    if not 1 <= a.lanes <= 10 or a.hours <= 0 or a.rounds < 1 or a.patience < 1 or not 256 <= a.max_tokens <= 65536: die('--lanes 1..10, --hours, --rounds and --patience above 0, --max-tokens 256..65536')
    if a.mode == 'improve' and bool(a.check) == bool(a.criteria): die('improve needs either --check or --criteria')
    if a.mode in ('find', 'run') and a.check: die('find has its own checks; in run they belong into the loop file')
    if a.mode == 'run' and Path(a.loop).is_file():
        try: flow.verify(json.loads(Path(a.loop).read_text(encoding='utf-8')))
        except (ValueError, flow.Bad) as e: die(f'{a.loop}: {e}')
    for f in [a.task, a.context, getattr(a, 'start', None), getattr(a, 'items', None), getattr(a, 'loop', None), *(getattr(a, 'material', None) or [])]:
        if f and not Path(f).is_file(): die(f'{f} does not exist')
    for c in (a.check, getattr(a, 'final_check', None)):
        if c: '{}' in c or die('the check needs {} where the path of the version belongs'); shutil.which('bwrap') or die('bubblewrap is missing: checks of generated text only run in a sandbox'); check_dirs(a, whole(c))
    if a.check or getattr(a,'final_check',None) or (a.mode=='run' and flow.verify(json.loads(Path(a.loop).read_text()))):
        if not shutil.which('bwrap'): die('bubblewrap is missing')
        probe=subprocess.run(['bwrap','--ro-bind','/','/','--unshare-all','--die-with-parent','--new-session','--clearenv','--','/usr/bin/true'],capture_output=True,text=True,timeout=10)
        if probe.returncode: die('Checker sandbox unavailable before dispatch: '+probe.stderr.strip()[:300])
    if getattr(a,'expected',None): a.check='builtin-exact'
    if a.detach:
        d = Path(a.dir).resolve(); d.mkdir(mode=0o700, parents=True, exist_ok=True)
        with open(d/'run.log', 'a') as f: k = subprocess.Popen([sys.executable, '-B', os.path.abspath(__file__), *[x for x in argv if x != '--detach']], stdin=subprocess.DEVNULL, stdout=f, stderr=f, start_new_session=True)
        time.sleep(1.5)
        if k.poll() not in (None, 0): print((d/'run.log').read_text()[-1500:]); return k.returncode
        print(f'running in the background. nano-loop status {d}   nano-loop stop {d}'); return 0
    return Loop(a).run()
if __name__ == '__main__': os.umask(0o077); sys.exit(main(sys.argv[1:]))
