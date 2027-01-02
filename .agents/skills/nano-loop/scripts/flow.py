"""Free-form loops: a JSON file of steps, made for one request. Everything a step produces is an item {"text": ..., more fields} or a list of items.
Commands only come from the loop file, never from a worker; worker text is only ever put into prompts, compared, or handed to a sandboxed check."""
import ast, json, re
from pathlib import Path
KEYS = {'ask': ({'prompt'}, {'times', 'each', 'roles', 'want', 'as', 'into', 'votes'}), 'check': ({'of', 'cmd'}, {'field'}), 'keep': ({'of', 'as'}, {'where', 'top', 'by', 'unique', 'rest'}), 'add': ({'of', 'to'}, {'last'}),
        'duel': ({'of', 'best', 'criteria'}, {'votes', 'need'}), 'set': ({'name', 'value'}, set()), 'if': ({'when', 'then'}, {'else'}), 'repeat': ({'steps'}, {'max', 'until'}), 'choose': ({'question', 'from'}, set()), 'save': ({'of', 'file'}, set())}
WANT = ('text', 'answer', 'list', 'json', 'yes'); FUN = {'len', 'min', 'max', 'sum', 'count', 'quoted', 'best'}; TOP = {'about', 'files', 'vars', 'steps', 'until', 'progress', 'output'}
class Bad(Exception): pass
norm = lambda s: re.sub(r'\s+', ' ', str(s)).strip()
def text(v):
    if v is None: return ''
    if isinstance(v, dict): return text(v['text']) if 'text' in v else json.dumps(v, ensure_ascii=False)
    if isinstance(v, list): return '\n'.join('- '+text(x) for x in v)
    return f'{v:g}' if isinstance(v, float) else str(v)
def get(V, path):
    v = V.get(path.split('.')[0])
    for k in path.split('.')[1:]: v = [x.get(k) for x in v if isinstance(x, dict)] if isinstance(v, list) else v.get(k) if isinstance(v, dict) else None
    return v
REF = re.compile(r'\{\{\s*([A-Za-z_][\w.]*)\s*\}\}')
def fill(t, V): return REF.sub(lambda m: text(get(V, m[1])), t)       # one pass: braces inside worker text are never filled
def calc(e, V):
    """a small expression: names, item.field, numbers, texts, comparisons, and/or/not, + - * /, in, len min max sum count quoted best"""
    def num(x): return 0 if x is None else x
    def go(n):
        if isinstance(n, ast.Expression): return go(n.body)
        if isinstance(n, ast.Constant): return n.value
        if isinstance(n, ast.Name): return V.get(n.id)
        if isinstance(n, ast.Attribute): v = go(n.value); return [x.get(n.attr) for x in v if isinstance(x, dict)] if isinstance(v, list) else v.get(n.attr) if isinstance(v, dict) else None
        if isinstance(n, ast.List): return [go(x) for x in n.elts]
        if isinstance(n, ast.BoolOp): 
            for x in n.values:
                v = go(x)
                if bool(v) != isinstance(n.op, ast.And): return v
            return v
        if isinstance(n, ast.UnaryOp): return not go(n.operand) if isinstance(n.op, ast.Not) else -num(go(n.operand))
        if isinstance(n, ast.BinOp): a, b = num(go(n.left)), num(go(n.right)); return a+b if isinstance(n.op, ast.Add) else a-b if isinstance(n.op, ast.Sub) else a*b if isinstance(n.op, ast.Mult) else a/b if b else 0
        if isinstance(n, ast.Compare):
            a = go(n.left)
            for o, x in zip(n.ops, n.comparators):
                b = go(x)
                if isinstance(o, (ast.In, ast.NotIn)): r = (norm(text(a)) in norm(text(b))) if not isinstance(b, list) else a in b; r = r if isinstance(o, ast.In) else not r
                elif isinstance(o, (ast.Eq, ast.NotEq)): r = (a == b) == isinstance(o, ast.Eq)
                else: a_, b_ = num(a), num(b); r = a_ < b_ if isinstance(o, ast.Lt) else a_ <= b_ if isinstance(o, ast.LtE) else a_ > b_ if isinstance(o, ast.Gt) else a_ >= b_
                if not r: return False
                a = b
            return True
        f, a = n.func.id, [go(x) for x in n.args]; L = [x for x in (a[0] if isinstance(a[0], list) else [a[0]]) if x is not None]
        if f == 'len': return len(a[0] or '') if not isinstance(a[0], dict) else len(text(a[0]))
        if f == 'count': return sum(bool(x) for x in L)
        if f == 'quoted': return len(norm(text(a[0]))) >= 8 and norm(text(a[0])) in norm(text(a[1]))
        if f == 'best': return max((x for x in L if isinstance(x, dict)), key=lambda x: num(x.get('score')), default=None)
        if len(a) > 1: L = [num(x) for x in a]
        return sum(L) if f == 'sum' else (min if f == 'min' else max)(L, default=0)
    try: return go(ast.parse(e, mode='eval'))
    except (TypeError, ValueError, AttributeError) as x: raise Bad(f'expression "{e}": {x}')
def names(e, where):
    try: t = ast.parse(e, mode='eval')
    except SyntaxError: raise Bad(f'{where}: "{e}" is no valid expression')
    ok = (ast.Expression, ast.Constant, ast.Name, ast.Attribute, ast.List, ast.BoolOp, ast.UnaryOp, ast.BinOp, ast.Compare, ast.Call, ast.Load, ast.And, ast.Or, ast.Not, ast.USub, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn)
    for n in ast.walk(t):
        if not isinstance(n, ok): raise Bad(f'{where}: "{e}" uses {type(n).__name__}, which is not available')
        if isinstance(n, ast.Call) and not (isinstance(n.func, ast.Name) and n.func.id in FUN and len(n.args) in ((2,) if n.func.id == 'quoted' else (1, 2)) and not n.keywords): raise Bad(f'{where}: functions are {", ".join(sorted(FUN))}')
    return {n.id for n in ast.walk(t) if isinstance(n, ast.Name)}-FUN
def verify(F):
    """every mistake that can be seen without running: unknown steps and keys, names nobody fills, wrong expressions"""
    if not isinstance(F, dict) or not isinstance(F.get('steps'), list) or not F['steps']: raise Bad('a loop needs "steps": [...]')
    if set(F)-TOP: raise Bad(f'unknown: {", ".join(set(F)-TOP)}. Allowed: {", ".join(sorted(TOP))}')
    have = {'task', 'context', 'notes', 'cycle', *F.get('files', {}), *F.get('vars', {})}; cmds = []
    def walk(steps, w):
        if not isinstance(steps, list): raise Bad(f'{w}: a list of steps is needed')
        for i, s in enumerate(steps, 1):
            at = f'{w}{i}'; k = s.get('do') if isinstance(s, dict) else None
            if k not in KEYS: raise Bad(f'{at}: "do" must be one of {", ".join(KEYS)}')
            need, more = KEYS[k]; miss, odd = need-set(s), set(s)-need-more-{'do', 'why'}
            if miss or odd: raise Bad(f'{at} {k}: '+'; '.join(([f'missing {", ".join(sorted(miss))}'] if miss else [])+([f'unknown {", ".join(sorted(odd))}'] if odd else [])))
            if k == 'ask':
                if s.get('want', 'text') not in WANT: raise Bad(f'{at}: want is one of {", ".join(WANT)}')
                if 'into' in s and 'each' not in s: raise Bad(f'{at}: "into" writes to the items of "each"')
                if 'into' not in s and 'as' not in s: raise Bad(f'{at}: say where the answers go: "as" (new list) or "into" (field of each item)')
                if s.get('want') == 'yes' and 'into' not in s: raise Bad(f'{at}: want yes needs "each" and "into"')
                if 'votes' in s and s.get('want') != 'yes': raise Bad(f'{at}: "votes" belongs to want yes')
            uses.extend((at, n.split('.')[0]) for key in ('prompt', 'question', 'criteria') for n in REF.findall(str(s.get(key, ''))) if n.split('.')[0] not in ('item', 'index', 'role'))
            uses.extend((at, s[key].split('.')[0]) for key in ('of', 'each', 'best') if key in s)
            for key in ('where', 'when', 'until', 'value'):
                if key in s: uses.extend((at, n) for n in names(s[key], at) if not (key == 'where' and n == 'item'))
            have.update(s[key] for key in ('as', 'to', 'name', 'best', 'rest') if key in s)
            if k == 'check':
                if '{}' not in s['cmd'] or REF.search(s['cmd']): raise Bad(f'{at}: cmd needs {{}} for the file and takes no {{{{names}}}}')
                cmds.append(s['cmd'])
            if k == 'save' and not re.fullmatch(r'[\w-][\w.-]*', s['file']) or k == 'save' and s['file'] in ('state.json', 'summary.json', 'NOTES.md', 'loop.json'): raise Bad(f'{at}: file is a plain name in the run folder')
            for key in ('then', 'else', 'steps'):
                if key in s: walk(s[key], f'{at}.{key}.')
            if k == 'choose':
                if not isinstance(s['from'], dict) or len(s['from']) < 2: raise Bad(f'{at}: "from" needs at least two named moves')
                for n, m in s['from'].items():
                    if not isinstance(m, dict) or 'about' not in m: raise Bad(f'{at}: move {n} needs "about" and "steps"')
                    walk(m.get('steps', []), f'{at}.{n}.')
    uses = []; walk(F['steps'], 'step ')
    for key in ('until', 'progress'):
        if key in F: uses.extend((key, n) for n in names(F[key], key))
    uses.extend(('output', n) for n in F.get('output', []))
    for at, n in uses:
        if n not in have: raise Bad(f'{at}: nothing ever fills "{n}". Known: {", ".join(sorted(have))}')
    if not F.get('until') and not F.get('progress'): raise Bad('say when the loop may end: "until" (expression), "progress" (a number that must grow), or both')
    return cmds
TAIL = {'text': '', 'answer': '\n\nGive the complete result, not a part of it, between <answer> and </answer>.', 'yes': '\n\nThink it through first. End with one line: VERDICT: YES or VERDICT: NO',
        'list': '\n\nGive one JSON object per line and nothing else. If there is nothing, write NONE.', 'json': '\n\nGive one JSON object and nothing else.'}
def objects(t):
    """JSON objects of an answer: one per line, a list, or one over several lines"""
    r = []; body = re.sub(r'^\s*```\w*\s*$', '', t, flags=re.M).strip()
    try: d = json.loads(body); return [x for x in (d if isinstance(d, list) else [d]) if isinstance(x, dict)]
    except ValueError: pass
    for l in body.splitlines():
        try: d = json.loads(l.strip().rstrip(','))
        except ValueError: continue
        if isinstance(d, dict): r.append(d)
    if not r and '{' in body:
        try: d = json.loads(body[body.index('{'):body.rindex('}')+1]); r = [d] if isinstance(d, dict) else []
        except ValueError: pass
    return r
class Flow:
    def __init__(self, loop, answer): self.L, self.answer = loop, answer; self.path = Path(loop.a.loop); self.F = None; self.load(); self.fixed = {'task': loop.task, 'context': loop.context, **{k: (self.path.parent/f).read_text(encoding='utf-8') for k, f in self.F.get('files', {}).items()}}
    def load(self):
        """read again before every cycle: the coordinator may change the loop while it runs. A faulty file leaves the old one in force."""
        try: F = json.loads(self.path.read_text(encoding='utf-8')); cmds = verify(F); [self.L.dirs(c) for c in cmds]
        except (OSError, ValueError, Bad, SystemExit) as e:
            if self.F is None: raise Bad(str(e))
            self.L.log('the changed loop file is not valid, the old one stays:', e); return
        if self.F is not None and F != self.F:
            if F.get('files') != self.F.get('files'): self.L.log('"files" cannot change during a run, the old loop stays'); return
            self.L.log('the loop file has changed, new steps from now on'); self.L.s['pc'] = 0
            for k, v in F.get('vars', {}).items(): self.L.s['v'].setdefault(k, v)
        self.F = F
    def V(self, **k): n = self.L.dir/'NOTES.md'; return {**self.fixed, 'notes': n.read_text(encoding='utf-8') if n.exists() else '', 'cycle': self.L.s['cycle'], **self.L.s['v'], **k}
    def items(self, name):
        v = get(self.V(), name); v = [] if v is None else v if isinstance(v, list) else [v]; return [x if isinstance(x, dict) else {'text': text(x)} for x in v]
    def put(self, k, v): self.L.s['v'][k] = v
    def step(self, s):
        k = s['do']; put = self.put
        if k == 'ask': self.ask(s)
        elif k == 'check':
            X = self.items(s['of']); f = s.get('field', 'text'); R = self.L.checks([text(x.get(f)) for x in X], s['cmd'])
            for x, (v, m) in zip(X, R): x.update(score=v, notes=m)
            put(s['of'], X if isinstance(get(self.V(), s['of']), list) else X[0] if X else None)
        elif k == 'keep':
            X = self.items(s['of']); yes = [x for x in X if 'where' not in s or calc(s['where'], self.V(item=x))]
            if 'unique' in s:
                seen, u = set(), []
                for x in yes:
                    n = norm(text(x.get(s['unique']))).lower()
                    if n not in seen: seen.add(n); u.append(x)
                yes = u
            if 'by' in s: yes.sort(key=lambda x: x.get(s['by']) or 0, reverse=True)
            yes = yes[:s.get('top')]; ids = {id(x) for x in yes}; put(s['as'], yes)
            if 'rest' in s: put(s['rest'], [x for x in X if id(x) not in ids])
        elif k == 'add': X = [x for x in (get(self.V(), s['to']) if isinstance(get(self.V(), s['to']), list) else self.items(s['to']))]+self.items(s['of']); put(s['to'], X[-s['last']:] if 'last' in s else X)
        elif k == 'set': put(s['name'], calc(s['value'], self.V()))
        elif k == 'if': self.steps(s['then'] if calc(s['when'], self.V()) else s.get('else', []))
        elif k == 'repeat':
            for _ in range(s.get('max', 5)):
                self.steps(s['steps'])
                if 'until' in s and calc(s['until'], self.V()): break
        elif k == 'duel': self.duel(s)
        elif k == 'choose':
            M = s['from']; q = fill(s['question'], self.V())+'\n\nPOSSIBLE MOVES\n'+'\n'.join(f'{n}: {m["about"]}' for n, m in M.items())+'\n\nGive one reason, then a last line: MOVE: name'
            v = [n for r in self.L.ask([q]*3) for n in re.findall(r'MOVE:\W*([\w-]+)', r or '')[-1:] if n in M]; n = max(M, key=lambda m: v.count(m)); self.L.log('  move:', n, f'({v.count(n)} of 3)'); put('move', n); self.steps(M[n].get('steps', []))   # a tie or no answer: the first move
        elif k == 'save': self.write(s['file'], get(self.V(), s['of']))
    def steps(self, S): [self.step(s) for s in S]
    def ask(self, s):
        w = s.get('want', 'text'); X = self.items(s['each']) if 'each' in s else [None]*int(s.get('times', self.L.a.lanes)); roles = s.get('roles') or ['']; n = int(s.get('votes', 1)); V = self.V()
        P = [fill(s['prompt'], {**V, 'item': x, 'index': i+1, 'role': roles[i % len(roles)]})+TAIL[w] for i, x in enumerate(X) for _ in range(n)]; R = self.L.ask(P) if P else []
        def read(r):
            if not r: return []
            if w == 'text': return [{'text': r.strip()}]
            if w == 'answer': a = self.answer(r); return [{'text': a}] if a else []
            return [{k: v if isinstance(v, (str, int, float, bool)) or v is None else json.dumps(v, ensure_ascii=False) for k, v in o.items()} for o in objects(r)[:1 if w == 'json' else 200]]
        if w == 'yes':
            for i, x in enumerate(X): x[s['into']] = sum((re.findall(r'VERDICT:\W*(YES|NO)\b', r or '', re.I) or ['NO'])[-1].upper() == 'YES' for r in R[n*i:n*i+n])
        elif 'into' in s:
            for x, r in zip(X, R): o = read(r); x[s['into']] = (o[0] if w == 'json' else o if w == 'list' else o[0]['text']) if o else None
        if 'into' in s:
            self.put(s['each'], X if isinstance(get(self.V(), s['each']), list) else X[0] if X else None)
            if 'as' in s: self.put(s['as'], X)
        else:
            O = [{**({'role': roles[i % len(roles)]} if s.get('roles') else {}), **({'from': text(X[i])[:300]} if X[i] else {}), **o} for i, r in enumerate(R) for o in read(r)]; self.put(s['as'], O)
        self.L.log(f'  ask {s.get("as") or s["each"]+"."+s["into"]}: {len(P)} questions, {sum(r is not None for r in R)} answers')
    def duel(self, s):
        """candidates against each other, then the winner against the best so far; a change needs a clear majority with both orders"""
        C = [x for x in self.items(s['of']) if text(x)]; B = self.items(s['best']); n = s.get('votes', 10); crit = fill(s['criteria'], self.V()); won = False
        while len(C) > 1: C = [x if (lambda v: v[0]*2 >= v[1])(self.L.votes(text(x), text(y), 2, crit)) else y for x, y in zip(C[::2], C[1::2])]+(C[-1:] if len(C) % 2 else [])
        if C and B and text(B[0]): v, m = self.L.votes(text(C[0]), text(B[0]), n, crit); won = m*2 > n and v >= s.get('need', 0.7)*m
        elif C: won = True
        if won: self.put(s['best'], C[0])
        elif B: self.put(s['best'], B[0])
        self.put('won', won); self.L.log('  duel:', 'new best' if won else 'the best so far stays')
    def write(self, f, v): self.L.save(self.L.dir/f, ''.join(json.dumps(x, ensure_ascii=False)+'\n' for x in v) if isinstance(v, list) else text(v).rstrip()+'\n')
    def run(self):
        s, a = self.L.s, self.L.a; s.setdefault('v', json.loads(json.dumps(self.F.get('vars', {})))); s.setdefault('cycle', 1); s.setdefault('pc', 0); why = None
        while not why:
            while s['pc'] < len(self.F['steps']):
                x = self.F['steps'][s['pc']]; self.L.log(f'cycle {s["cycle"]}, step {s["pc"]+1} {x["do"]}'+(f': {x["why"]}' if 'why' in x else ''))
                def one(): self.step(x); s['pc'] += 1
                self.L.turn(one)
            V = self.V(); p = calc(self.F['progress'], V) if 'progress' in self.F else None; p = float(p or 0) if p is None or isinstance(p, (int, float)) else float(len(p))
            if 'progress' in self.F: s['dry'] = 0 if s.get('mark') is None or p > s['mark'] else s['dry']+1; s['mark'] = max(p, s['mark']) if s.get('mark') is not None else p; self.L.log(f'cycle {s["cycle"]}: progress {p:g}')
            why = 'goal reached' if 'until' in self.F and calc(self.F['until'], V) else f'no progress for {a.patience} cycles' if s['dry'] >= a.patience else f'{a.rounds} cycles done' if s['cycle'] >= a.rounds else None
            s['cycle'] += 1; s['pc'] = 0; self.L.keep(); self.load()
        out = {}
        for n in self.F.get('output', []): v = get(self.V(), n); f = n+('.jsonl' if isinstance(v, list) else '.txt'); self.write(f, v); out[n] = f'{self.L.dir/f}'+(f' ({len(v)} items)' if isinstance(v, list) else '')
        self.L.report({'reason': why, 'cycles': s['cycle']-1, 'output': out}); return 0
