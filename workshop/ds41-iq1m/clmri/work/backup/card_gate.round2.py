#!/usr/bin/env python3
"""card_gate.py LANE: Iron Rule before the cards (owner, 2026-12-25). Called by card.sh; exit 1 with the reason. Environment:
VJ_PROOF=slug[,slug]  speed test: every proofs/SLUG/proof.json, COMMITTED in LANE/src, passes the merge gate, names cpu_check, and the saving that the
                      measured history leaves of all claims together is at least 0.2 ms per step.
VJ_KIND='trace|exact|load|fix: reason'  run without a speed claim: a timeline, an exactness check, loading, or the search for a fault.
              trace: clmri clmega clprefill; load: clload; exact: lanes whose task is a result, not a speed (list below);
              fix: 'fix: FAILED_RUN reason', FAILED_RUN = a failed run of this lane in CARD-LOG.tsv.
Order of the owner (2026-12-25 00:16, no tests without need): at most 3 finished runs per lane and hour (6 for clmri clprefill clload cldraft), at most 2 per proof (GATE-PASSES.tsv).
In both cases: the last failed run of the lane has a written cause (card.sh explain NAME "cause")."""
import hashlib, json, os, re, subprocess, sys, tempfile, time
from pathlib import Path
R = Path(__file__).resolve().parent; L = sys.argv[1]; MIN_US = 200; START = '12-25 00:05:55'
sys.path[:0] = [str(R/'gate'), str(R/'gate/math_engine')]
def no(*x):
    try: open(R/'GATE-REFUSALS.tsv','a').write('\t'.join([time.strftime('%m-%d %H:%M:%S'), L, os.environ.get('VJ_PROOF',''), os.environ.get('VJ_KIND',''), ' / '.join(x)[:600].replace('\t',' ').replace('\n',' ')])+'\n')
    except OSError: pass
    print('IRON GATE REFUSED, not queued:\n  ' + '\n  '.join(x)); sys.exit(1)
ex = R/L/'work/EXPLAINED.tsv'; known = {l.split('\t')[0] for l in ex.read_text().splitlines()} if ex.exists() else set()
last = [l.split('\t') for l in open(R/'CARD-LOG.tsv') if l.split('\t')[1:2] == [L]]
last = [x for x in last if x[0] >= START and re.fullmatch(r'rc=(?!0$|75$|76$)\d+', x[4])]
if last and last[-1][2] not in known: no(f'run {last[-1][2]} failed ({last[-1][4]}) and its cause is not written down.',
    f'Read {last[-1][-1].strip()}, reproduce or explain it on the CPU, then: VJ_LANE={L} card.sh explain {last[-1][2]} "cause and what was changed"')
proof, kind = os.environ.get('VJ_PROOF', ''), os.environ.get('VJ_KIND', '')
run = os.environ.get('VJ_RUN', '')
KINDS = {'trace': 'clmri clmega clprefill', 'load': 'clload', 'exact': 'clint clmega clprefill clload cldraft dspark dshead astra'}
free = L in ('main', 'clint', 'clmega', 'noram')
def rows(f): return [l.rstrip('\n').split('\t') for l in open(R/f)] if (R/f).exists() else []
done = [x for x in rows('CARD-LOG.tsv') if len(x) > 4 and x[4] not in ('rc=queue', 'rc=cancelled')]
ran = [x for x in done if len(x) > 6 and 'peak memory' in x[6]]                       # the program really started
HOUR = 6 if L in ('clmri', 'clprefill', 'clload', 'cldraft') else 3
def passed(what):
    try: open(R/'GATE-PASSES.tsv', 'a').write('\t'.join([time.strftime('%m-%d %H:%M:%S'), L, run, what[:200].replace('\t', ' ').replace('\n', ' ')])+'\n')
    except OSError: pass
hour = time.strftime('%m-%d %H:%M:%S', time.localtime(time.time()-3600))
if not free and sum(x[1] == L and x[0] >= hour for x in ran) >= HOUR:
    no(f'this lane has finished {HOUR} card runs within the last hour. Evaluate them, work on the CPU, and put the next arms into one run.')
if not proof:
    if L in ('main', 'clint', 'clmega', 'noram'): sys.exit(0)      # combined runs of proven commits; noram measures quality for the owner
    m = re.match(r'(trace|exact|load|fix): (\S.{19,})', kind)
    if m and m[1] == 'fix':
        name = m[2].split()[0].strip(',:;')
        if not any(x[1] == L and x[2] == name and x[4] != 'rc=0' for x in done):
            no(f'"fix:" must start with the failed run it repairs: -m "fix: RUN_NAME what is checked". {name!r} is no failed run of {L} in CARD-LOG.tsv.',
               'A test for a new idea needs a proof (-p). A search for a fault starts on the CPU.')
    elif m and L not in KINDS[m[1]].split():
        no(f'-m {m[1]} is only for: {KINDS[m[1]]}. Your run is a test of an idea and needs a proof (-p), or belongs into the combined run of clmega.')
    if m: passed(kind); print('iron gate: no speed claim,', kind); sys.exit(0)
    no('no proof named. Speed test: card.sh -p SLUG[,SLUG] (proofs/SLUG/proof.json committed in your src).',
       'No speed claim: card.sh -m "trace|exact|load|fix: reason of at least 20 characters". Timings of such a run may not be used as a gain.')
import merge_gate as g
from engine import step_model
git = lambda *a: subprocess.run(['git', '-C', str(R/L/'src'), *a], check=True, capture_output=True, text=True).stdout
total, bad = 0.0, []
for s in dict.fromkeys(proof.split(',')):
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]*', s): bad.append(f'{s!r}: not a proof name'); continue
    with tempfile.TemporaryDirectory() as d:
        try:
            for f in git('ls-tree', '--name-only', 'HEAD', f'proofs/{s}/').split():
                if f.endswith('.json'): (Path(d)/Path(f).name).write_text(git('show', f'HEAD:{f}'))
            if not (Path(d)/'proof.json').exists(): bad.append(f'{s}: proofs/{s}/proof.json is not committed in {L}/src'); continue
            raw = (Path(d)/'proof.json').read_bytes(); p = json.loads(raw); p['_dir'] = d; p['_sha'] = hashlib.sha256(raw).hexdigest()
            e = g.check(p, True); c = p.get('cpu_check') or {}
            if not isinstance(c, dict): c = {}
            if c.get('log'):
                f = R/str(c['log'])
                if not f.is_file(): e.append(f'cpu_check: {f} does not exist')
                else:
                    t = f.read_text(errors='replace')
                    if 'PASS' not in t or re.search(r'\bFAIL', t): e.append(f'cpu_check: {f} must contain PASS and no FAIL')
            elif len(str(c.get('none', ''))) < 30: e.append('cpu_check missing: {"log": "path of the CPU comparison, with PASS"} or {"none": "why the CPU cannot check it"}')
            if e: bad += [f'{s}: {x}' for x in e]; continue
            # A claim refused by the history may not simply be raised (dense-m6-bfp24, 00:21): new evidence first.
            r = [x for x in rows('GATE-REFUSALS.tsv') if len(x) > 4 and x[1] == L and s in x[2].split(',') and 'measured history leaves' in x[4]]
            if r:
                when = time.mktime(time.strptime(time.strftime('%Y ')+r[0][0], '%Y %m-%d %H:%M:%S'))
                h = git('log', '-1', f'--before=@{int(when)}', '--format=%H', '--', f'proofs/{s}/proof.json').strip()
                was = json.loads(git('show', f'{h}:proofs/{s}/proof.json'))['impact']['step_us_saved'] if h else None
                if was is not None and p['impact']['step_us_saved'] > was and not (c.get('log') and (R/str(c['log'])).stat().st_mtime > when):
                    bad.append(f'{s}: claim raised from {was:.0f} to {p["impact"]["step_us_saved"]:.0f} us after the refusal of {r[0][0]} without a newer cpu_check. Bring new evidence or bundle it.'); continue
            us = step_model.predict(p['impact']['parts'])['expected_us']; total += us
            print(f'iron gate: {s} PASS, claim {p["impact"]["step_us_saved"]:.0f} us, {us:.0f} us left by the measured history')
        except Exception as x: bad.append(f'{s}: {type(x).__name__}: {x}')
seen = {(x[1], x[2]) for x in ran}
for q in dict.fromkeys(proof.split(',')):
    n = len({x[2] for x in rows('GATE-PASSES.tsv') if len(x) > 3 and x[1] == L and q in x[3].split(',') and (x[1], x[2]) in seen})
    if n >= 2: bad.append(f'{q}: already measured in {n} card runs. Merge it, hand it to clmega, or write it down as refuted; a changed idea needs its own proof.')
if bad: no(*bad[:10])
if total < MIN_US: no(f'the measured history leaves {total:.0f} us per step of this claim, a card run needs {MIN_US}.',
    'Bundle several proven changes into one run (-p a,b,c), or hand the switch to clmega for the combined run.')
passed(proof)
