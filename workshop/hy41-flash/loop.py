#!/usr/bin/env python3
"""loop.py LANE [STEP ...]   the loop of every Hy4.1 lane (owner, 2026-12-25). Without STEP: where you stand and what comes next.
  MEASURE FILE "largest parts"             newest whole-step trace or run log you start from
  RANK BLOCK MEASURED_US TARGET_US "why"   the largest gap you own (per step; prefill: per token)
  LOOKUP "what was searched and found"     TRIALS of all lanes, LEARNED.tsv, COMMON.md
  PROVE SLUG[,SLUG]                        committed proof, iron rule runs again; 200 us = own card run, 50 to 199 us = JOIN
  CPU SLUG[,SLUG]                          cpu_check PASS and simulator of base and new, newest version
  CARD RUN   or   JOIN COMMIT              finished run (rc=0), or handed to synth without an own run
  LEARN FORECAST_US MEASURED_US "cause"    closes the round; next is MEASURE
  DROP "cause"                             refuted before the cards: back to RANK
  RESULT RUN FORECAST_US MEASURED_US "cause"   any time: judges synth and core after each run, others for something joined"""
import os, re, subprocess, sys, time
from pathlib import Path
R = Path(os.environ.get('LOOP_ROOT') or '/srv/dev/projects/hy41-flash')
ORDER = ['MEASURE', 'RANK', 'LOOKUP', 'PROVE', 'CPU', 'CARD', 'LEARN']; JUDGES = ('synth', 'core'); SINCE = '12-25 12:40'
def rows(f): return [l.rstrip('\n').split('\t') for l in open(f)] if Path(f).exists() else []
def die(m): print('LOOP REFUSED: '+m); sys.exit(7)
def state(L):
    r = [x for x in rows(R/L/'work/LOOP.tsv') if len(x) > 2 and x[2] != 'RESULT']; c = int(r[-1][1]) if r else 0
    if not r or r[-1][2] in ('LEARN', 'JOIN'): return r, c+1, 'MEASURE'
    return (r, c, 'RANK') if r[-1][2] == 'DROP' else (r, c, ORDER[ORDER.index(r[-1][2])+1])
def proof(L, s, *o):
    p = subprocess.run([sys.executable, '-B', str(R/'card_gate.py'), L, s, *o], capture_output=True, text=True); print(p.stdout.strip())
    if p.returncode: die('repair the proof, or DROP "cause" and rank the next idea')
def last(r, st): return [x for x in r if x[2] == st][-1]
def runs(L): return [x for x in rows(R/'CARD-LOG.tsv') if len(x) > 4 and x[1] == L and x[4] == 'rc=0']
def gate(L, slugs):          # called by card.sh before a run; slugs = '-' for a run without a speed claim
    r, c, nxt = state(L); q = [x for x in runs(L) if x[0] > SINCE]
    if q and not any(len(x) > 4 and x[1] == L and x[4] == q[-1][2] for x in rows(R/'LEARNED.tsv')):
        die(f'run {q[-1][2]} is not evaluated. ' + (f'loop.py {L} RESULT {q[-1][2]} FORECAST_US MEASURED_US "cause"' if L in JUDGES or nxt != 'CARD' and nxt != 'LEARN' else f'loop.py {L} CARD {q[-1][2]}, then LEARN'))
    if slugs != '-' and L not in JUDGES:
        if nxt != 'CARD': die(f'next step of {L} is {nxt}; a speed run needs MEASURE to CPU done')
        if last(r, 'CPU')[3] != slugs: die(f'this round has proved {last(r, "CPU")[3]}, not {slugs}')
def main(a):
    if a[:1] == ['all']:         # overview for the coordinator: who records nothing?
        for L in a[1:] or 'decode3 plain split attn plain2 ffn draft draft2 pq pq2'.split():
            r, c, n = state(L); print(f'{L:9} round {c}  next {n:8} last entry {r[-1][0] if r else "NONE"}  ' + (' | '.join(r[-1][2:])[:110] if r else ''))
        return 0
    if a[:1] == ['gate']: gate(a[1], a[2]); return 0
    if not a or not (R/a[0]/'work').is_dir(): print(__doc__); return 2
    L, a = a[0], a[1:]; r, c, nxt = state(L)
    if not a:
        for x in r[-8:]: print('  '.join(x)[:260])
        print(f'round {c}, next step: {nxt}\n  python3 {R}/loop.py {L} ' + next(l.strip() for l in __doc__.splitlines() if l.strip().startswith(nxt)))
        print('Learned lately by all lanes:'); [print('  '+' | '.join(x)[:240]) for x in rows(R/'LEARNED.tsv')[-6:]]; return 0
    st, a = a[0].upper(), a[1:]
    def text(i, n=20): return a[i] if len(a) > i and len(a[i]) >= n else die(f'{st} needs a sentence of at least {n} characters')
    def num(i):
        try: return float(a[i])
        except Exception: die(f'{st}: number {i+1} is missing, see loop.py')
    if st == 'RESULT':
        if not any(len(x) > 4 and x[1] in (L, 'synth') and x[2] == (a or [''])[0] for x in rows(R/'CARD-LOG.tsv')): die('no run with that name in CARD-LOG.tsv')
        out = [a[0], f'{num(1):g}', f'{num(2):g}', text(3)]
    elif st == 'DROP':
        if nxt not in ('LOOKUP', 'PROVE', 'CPU', 'CARD'): die(f'nothing to drop, next step is {nxt}')
        out = [text(0)]
    elif st != nxt and not (st == 'JOIN' and nxt == 'CARD'): die(f'next step is {nxt}, not {st}. Order: '+' > '.join(ORDER))
    elif st == 'MEASURE':
        f = R/(a or ['-'])[0]; f.is_file() or die(f'{f} does not exist'); out = [a[0], text(1)]
    elif st == 'RANK':
        if num(1)-num(2) <= 0: die('no gap')
        out = [a[0], f'{num(1):g}', f'{num(2):g}', text(3)]
    elif st == 'LOOKUP': out = [text(0, 40)]
    elif st in ('PROVE', 'CPU'):
        a or die('SLUG is missing')
        if st == 'CPU' and a[0] != last(r, 'PROVE')[3]: die(f'this round has proved {last(r, "PROVE")[3]}')
        proof(L, a[0], '--small', *(['--early'] if st == 'PROVE' else [])); out = [a[0]]
    elif st == 'CARD':
        q = [x for x in runs(L) if a and x[2] == a[0] and x[0] > last(r, 'CPU')[0]] or die('no run rc=0 with that name after the CPU step'); out = [a[0]]
    elif st == 'JOIN':
        if not a or subprocess.run(['git', '-C', str(R/L/'src'), 'cat-file', '-e', a[0]+'^{commit}'], capture_output=True).returncode: die('JOIN COMMIT: no such commit in your src')
        out = [a[0]]
        with open(R/'synth/work/INBOX.md', 'a') as f: f.write(f'\n## {time.strftime("%m-%d %H:%M")} JOIN from {L}: commit {a[0]}, proof {last(r, "CPU")[3]}\n')
    elif st == 'LEARN': out = [last(r, 'CARD')[3], f'{num(0):g}', f'{num(1):g}', text(2)]
    else: die('unknown step')
    out = [re.sub(r'[\t\n]', ' ', str(x))[:500] for x in out]; now = time.strftime('%m-%d %H:%M:%S')
    with open(R/L/'work/LOOP.tsv', 'a') as f: f.write('\t'.join([now, str(c), st, *out])+'\n')
    if st in ('LEARN', 'DROP', 'RESULT'):
        with open(R/'LEARNED.tsv', 'a') as f: f.write('\t'.join([now, L, st, last(r, 'RANK')[3] if st != 'RESULT' else '', *out])+'\n')
    print(f'round {c}: {st} noted, next: {state(L)[2]}'); return 0
if __name__ == '__main__': sys.exit(main(sys.argv[1:]))
