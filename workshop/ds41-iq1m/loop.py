#!/usr/bin/env python3
"""loop.py LANE [STEP ...]   the one loop of all lanes (order of the user, 2026-12-25). Without STEP: where you stand, what comes next, what all lanes learned.
  MEASURE FILE "largest parts"            diagnostics of the newest whole step (trace, card log, budget table)
  RANK BLOCK MEASURED_MS TARGET_MS "why"  the largest gap you own, at least 1 ms per step
  LOOKUP "what was searched and found"    dead ends, TRIALS, EXPLAINED, LEARNED.tsv
  PROVE SLUG[,SLUG]                       runs the Iron Rule on the committed proofs; 1 ms left, else DROP
  CPU SLUG[,SLUG]                         the cpu_check log of each proof: PASS and no FAIL
  CARD RUN   or   JOIN COMMIT             CARD: first alone on one card, then three cards; JOIN: hand the commit to the supervisor
  LEARN FORECAST_US MEASURED_US "cause"   forecast against measurement; closes the cycle, next is MEASURE
  RESULT SLUG[,SLUG] FORECAST_US MEASURED_US "cause"   any time: what the combined run measured for something you joined earlier
  DROP "cause"                            idea refuted before the cards: back to RANK, and stay there until a finding is PROVED"""
import json, os, re, subprocess, sys, tempfile, time
from pathlib import Path
R = Path(os.environ.get('LOOP_ROOT') or Path(__file__).resolve().parent); G = Path(__file__).resolve().parent
ORDER = ['MEASURE', 'RANK', 'LOOKUP', 'PROVE', 'CPU', 'CARD', 'LEARN']; MIN_US = 1000; SMALL_US = 1000   # nothing under 1 ms (user, 2026-12-25)
def rows(f): return [l.rstrip('\n').split('\t') for l in open(f)] if Path(f).exists() else []
def die(m): print('LOOP REFUSED: '+m); sys.exit(1)
def state(L):
    r = [x for x in rows(R/L/'work/LOOP.tsv') if len(x) > 2 and x[2] != 'RESULT']; cyc = int(r[-1][1]) if r else 0
    if not r or r[-1][2] in ('LEARN', 'JOIN'): return r, cyc+1, 'MEASURE'
    if r[-1][2] == 'DROP': return r, cyc, 'RANK'
    return r, cyc, ORDER[ORDER.index(r[-1][2])+1]
def proofs(L, slugs, cpu):
    sys.path[:0] = [str(G), str(G/'gate'), str(G/'gate/math_engine')]
    from sim_version import old_simulator
    import merge_gate as g
    from engine import lessons
    git = lambda *a: subprocess.run(['git', '-C', str(R/L/'src'), *a], check=True, capture_output=True, text=True).stdout
    total, bad, paths = 0.0, [], set()
    for s in dict.fromkeys(slugs.split(',')):
        if not re.fullmatch(r'[a-z0-9][a-z0-9_-]*', s): bad.append(f'{s!r}: not a proof name'); continue
        try:
            with tempfile.TemporaryDirectory() as d:
                for f in git('ls-tree', '--name-only', 'HEAD', f'proofs/{s}/').split():
                    if f.endswith('.json'): (Path(d)/Path(f).name).write_text(git('show', f'HEAD:{f}'))
                if not (Path(d)/'proof.json').exists(): bad.append(f'{s}: proof.json is not committed'); continue
                p = json.loads((Path(d)/'proof.json').read_text()); p['_dir'] = d
                import hashlib; p['_sha'] = hashlib.sha256((Path(d)/'proof.json').read_bytes()).hexdigest()
                bad += [f'{s}: {x}' for x in g.check(p, True) + lessons.check(p, G) + old_simulator(p, s, G, L)]
                us, why = lessons.credit(p, slug=s, root=G); total += us; paths.add((p.get('impact') or {}).get('path') or 'step'); print(f'{s}: {us:.0f} us left by the calculation and the measured history', *why, sep='\n    ')
                if cpu:
                    c = p.get('cpu_check') or {}; log = R/str(c.get('log'))
                    if not c.get('log'):
                        if len(str(c.get('none', ''))) < 30: bad.append(f'{s}: no cpu_check')
                    elif not log.is_file(): bad.append(f'{s}: {log} does not exist')
                    else:
                        t = log.read_text(errors='replace')
                        if 'PASS' not in t or re.search(r'\bFAIL', t): bad.append(f'{s}: {log} must contain PASS and no FAIL')
        except Exception as x: bad.append(f'{s}: {type(x).__name__}: {x}')
    if bad: die(' / '.join(bad[:8])+'  -> repair the proof, or DROP "cause" and rank the next idea')
    if paths == {'prompt'} and total >= 50: return f'{total:.0f}'   # user, 2026-12-25 23:15: prompt changes need 10 ms per 1,200-token prompt = 50 us per six input tokens
    if total < SMALL_US: die(f'{total:.0f} us left, a finding needs {50 if paths == {"prompt"} else MIN_US}, an arm of the combined run {SMALL_US}. DROP "cause" and look for a larger structure.')
    if total < MIN_US: print(f'{total:.0f} us: too small for an own card run. After CPU: JOIN COMMIT, clmega takes it as an arm of the combined run.')
    return f'{total:.0f}'
def main(a):
    if not a or not (R/a[0]/'work').is_dir(): print(__doc__); return 2
    L, a = a[0], a[1:]; r, cyc, nxt = state(L); led = R/L/'work/LOOP.tsv'
    if not a:
        for x in r[-8:]: print('  '.join(x)[:260])
        how = next(l.strip() for l in __doc__.splitlines() if l.strip().startswith(nxt))
        print(f'cycle {cyc}, next step: {nxt}\n  python3 {Path(__file__).resolve()} {L} {how}')
        words = {w for x in r[-8:] if x[2] == 'RANK' for w in re.split(r'[^a-z0-9]+', x[3].lower()) if len(w) > 2}; learned = rows(R/'LEARNED.tsv')
        mine = [x for x in learned if words & set(re.split(r'[^a-z0-9]+', ' '.join(x[1:5]).lower()))][-6:]
        if mine: print('Learned about your block:')
        for x in mine: print('  '+' | '.join(x)[:260])
        print('Newest of all lanes:')
        for x in learned[-5:]: print('  '+' | '.join(x)[:200])
        return 0
    st, a = a[0].upper(), a[1:]; note = lambda i, n=20: a[i] if len(a) > i and len(a[i]) >= n else die(f'{st} needs a sentence of at least {n} characters; see loop.py')
    if st == 'RESULT':
        try: f, m = float(a[1]), float(a[2])
        except Exception: die('RESULT SLUG FORECAST_US MEASURED_US "cause"')
        if not any(x[2] == 'JOIN' for x in r): die('this lane has joined nothing yet')
        out = [a[0], f'{f:g}', f'{m:g}', note(3)]
    elif st == 'DROP':
        if nxt not in ('LOOKUP', 'PROVE', 'CPU', 'CARD'): die(f'nothing to drop, next step is {nxt}')
        out = [note(0)]
    elif st != nxt and not (st == 'JOIN' and nxt == 'CARD'): die(f'next step is {nxt}, not {st}. The steps are done in order: '+' > '.join(ORDER))
    elif st == 'MEASURE':
        f = R/a[0] if a else die('FILE is missing'); f.is_file() or die(f'{f} does not exist'); out = [a[0], note(1)]
        m = [x for x in rows(R/'CARD-LOG.tsv') if len(x) > 4 and x[1] == 'clmega' and x[4] == 'rc=0']
        if m: print(f'newest good combined run: {m[-1][2]} ({m[-1][0]}); use it if yours is older')
    elif st == 'RANK':
        try: ms, tg = float(a[1]), float(a[2])
        except Exception: die('RANK BLOCK MEASURED_MS TARGET_MS "why"')
        need = 10 if a[0].startswith('prompt:') else 1   # block 'prompt:NAME' counts in ms per 1,200-token prompt
        if round(ms-tg, 6) < need: die(f'gap {ms-tg:.2f} ms is below {need} ms, take the largest gap of your part')
        out = [a[0], f'{ms:g}', f'{tg:g}', note(3)]
    elif st == 'LOOKUP': out = [note(0)]
    elif st == 'PROVE': out = [a[0] if a else die('SLUG is missing'), proofs(L, a[0], False)]
    elif st == 'CPU':
        want = [x for x in r if int(x[1]) == cyc and x[2] == 'PROVE'][-1][3]
        if not a or a[0] != want: die(f'this cycle has proved {want}')
        out = [a[0], proofs(L, a[0], True)]
    elif st == 'CARD':
        q = [x for x in rows(R/'CARD-LOG.tsv') if len(x) > 4 and a and x[1] == L and x[2] == a[0] and x[4] not in ('rc=queue', 'rc=cancelled')]
        if not q: die('no finished run of this lane with that name in CARD-LOG.tsv')
        out = [a[0], q[-1][4]]
    elif st == 'JOIN':
        if not a or subprocess.run(['git', '-C', str(R/L/'src'), 'cat-file', '-e', a[0]+'^{commit}'], capture_output=True).returncode: die('JOIN COMMIT: no such commit in your src')
        out = [a[0]]
    elif st == 'LEARN':
        try: f, m = float(a[0]), float(a[1])
        except Exception: die('LEARN FORECAST_US MEASURED_US "cause" (positive = saved per step)')
        out = [f'{f:g}', f'{m:g}', note(2)]
    clean = [str(x).replace('\t', ' ').replace('\n', ' ')[:500] for x in out]; now = time.strftime('%m-%d %H:%M:%S')
    open(led, 'a').write('\t'.join([now, str(cyc), st, *clean])+'\n')
    if st in ('LEARN', 'DROP', 'RESULT'):
        b = [x[3] for x in r if int(x[1]) == cyc and x[2] == 'RANK']; open(R/'LEARNED.tsv', 'a').write('\t'.join([now, L, b[-1] if b else '', st, *clean])+'\n')
    print(f'cycle {cyc}: {st} noted, next: {state(L)[2]}'); return 0
if __name__ == '__main__': sys.exit(main(sys.argv[1:]))
