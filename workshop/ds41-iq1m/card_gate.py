#!/usr/bin/env python3
"""card_gate.py LANE: Iron Rule before the cards (owner, 2026-12-25). Called by card.sh; exit 1 with the reason. Environment:
VJ_PROOF=slug[,slug]  speed test: every proofs/SLUG/proof.json, COMMITTED in LANE/src, passes the merge gate, names cpu_check, and the saving that the
                      measured history leaves of all claims together is at least 0.2 ms per step.
VJ_KIND='trace|exact|load|fix: reason'  run without a speed claim: a timeline, an exactness check, loading, or the search for a fault.
              trace: clmri clmega clprefill; load: clload; exact: lanes whose task is a result, not a speed (list below);
              fix: 'fix: FAILED_RUN reason', FAILED_RUN = a failed run of this lane in CARD-LOG.tsv.
              screen: 'screen: SLUG reason', clprefill only: ONE card measures an approximate prompt kernel whose proof still rests on an estimate; no credit for a merge.
              quality: 'quality: SLUG[,SLUG] reason', clprefill only: whole prompt on three cards against float, after a passed screen of every SLUG; no credit.
              quality: 'quality: SLUG[,SLUG] reason', clprefill only: whole prompt on three cards against float, after a passed screen of every SLUG; no credit.
Order of the owner (2026-12-25 00:16, no tests without need): at most 3 finished runs per lane and hour (6 for clmri clprefill clload cldraft), at most 2 per proof (GATE-PASSES.tsv).
In both cases: the last failed run of the lane has a written cause (card.sh explain NAME "cause")."""
import hashlib, json, os, re, subprocess, sys, tempfile, time
from pathlib import Path
R = Path(__file__).resolve().parent; L = sys.argv[1]; MIN_US = 1000; PROMPT_US = 50; START = '12-25 00:05:55'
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
tr = (R/'TRACK').read_text().split() if (R/'TRACK').exists() else []     # reset by the user 2026-12-25: one track at a time; line: NAME lane lane ...
if tr and L not in tr[1:]: no(f'track {tr[0]} is running (TRACK.md, order of the user), only for: {" ".join(tr[1:]) or "the coordinator"}. Commit, note the state, wait for your track.')
proof, kind = os.environ.get('VJ_PROOF', ''), os.environ.get('VJ_KIND', '')
run = os.environ.get('VJ_RUN', '')
KINDS = {'trace': 'astra1 astra2 astra3 clctx cldense clrace3 clmri clmega clprefill clrule clpipe clprose', 'load': 'clload', 'exact': 'astra1 astra2 astra3 clrace1 clrace2 clrace3 clrace4 clrace5 clrace6 clrace7 clrace8 clint clmega clprefill clload cldraft clprose dspark dshead astra accept prefill2'}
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
    if L == 'noram': sys.exit(0)      # another session: measures quality for the owner
    # User, 2026-12-26 11:1x ("run the real-prose no-draft measurements at short context and 1M", "measure real prose ... for both raw and drafted decode"): levels for the scoreboard,
    # no before/after claim, no verdict, no credit. Exactly these four names, each finished once; a repeat only through GATE-ALLOW.tsv: clprefill<TAB>level<TAB>NAME<TAB>reason.
    if kind.startswith('level: '):
        e = [] if L == 'clprefill' and run.removesuffix('_r') in ('score1m_on', 'score1m_stack', 'scoresh_on', 'scoresh_stack', 'score1n_on', 'score1n_stack') else ['level is only for the scoreboard runs score1m_on, score1m_stack, scoresh_on, scoresh_stack, score1n_on, score1n_stack (novel at 1M) of clprefill']
        if len(kind) < 27: e.append('give the reason in 20 characters or more')
        if os.environ.get('VJ_CARDS') != '0,1,2': e.append('a scoreboard run needs all three cards')
        if run.endswith('_r') and not any(x[:3] == [L, 'level', run] and len(x) > 3 and len(x[3]) > 19 for x in rows('GATE-ALLOW.tsv')): e.append('a repeat needs a line with its reason in GATE-ALLOW.tsv')
        if any(x[1] == L and x[2] == run for x in done): e.append(f'{run} has already run')
        if e: no(*e)
        passed(kind); print('iron gate: level for the scoreboard, no speed claim, no credit,', kind); sys.exit(0)
    # User, 2026-12-26 ("accept to all of it"): the direct quality check of the finished 8-bit prompt bundle against full normal math, at most THREE runs, exactly these names, lane main.
    # Every finished run counts, also a failed one. A FAIL keeps the bundle out of main and chat servers; no further runs without the user. No credit for a merge.
    if kind.startswith('bundle-quality: '):
        e = [] if L == 'main' and run in ('bundleq1', 'bundleq2', 'bundleq3') else ['bundle-quality is only for the runs bundleq1, bundleq2 and bundleq3 of lane main']
        if len(kind) < 36: e.append('give the reason in 20 characters or more')
        if os.environ.get('VJ_CARDS') != '0,1,2': e.append('the bundle check needs all three cards')
        if sum(x[1] == 'main' and x[2].startswith('bundleq') for x in done) >= 3: e.append('three bundle quality runs used. Decide with what they measured.')
        if e: no(*e)
        passed(kind); print('iron gate: bundle quality check approved by the user, no credit for a merge,', kind); sys.exit(0)
    if L == 'main' and re.match(r'(trace|exact|load|fix): \S.{19,}', kind): passed(kind); print('iron gate: no speed claim,', kind); sys.exit(0)   # the supervisor too needs a reason or a proof (user, 2026-12-25: nothing past the gate)
    # Screen (coordinator, 2026-12-25): the proof of an APPROXIMATE prompt kernel (8-bit, approved by the user for the prompt only) rests on an ESTIMATE until one card
    # has measured it. ONE card, committed proof that says "approximate": true and path prompt, CPU log with PASS, two runs at most. Gives no credit: -p, three cards and merge_gate stay as strict as before.
    z = re.match(r'screen: ([a-z0-9][a-z0-9_-]*) (\S.{19,})', kind)
    if z:
        q = z[1]; e = []
        if L != 'clprefill': e.append('a screen is only for clprefill (approximate prompt kernels)')
        if os.environ.get('VJ_CARDS') not in ('0', '1', '2'): e.append('a screen runs on ONE named card (-c 0)')
        r = subprocess.run(['git', '-C', str(R/L/'src'), 'show', f'HEAD:proofs/{q}/proof.json'], capture_output=True, text=True)
        try: p = json.loads(r.stdout)
        except ValueError: p = {}; e.append(f'proofs/{q}/proof.json is not committed in {L}/src')
        if p and (p.get('approximate') is not True or (p.get('impact') or {}).get('path') != 'prompt'): e.append('the proof must say "approximate": true and impact path "prompt"')
        f = R/str((p.get('cpu_check') or {}).get('log') or 'missing'); t = f.read_text(errors='replace') if f.is_file() else ''
        if 'PASS' not in t or re.search(r'\bFAIL', t): e.append(f'cpu_check: {f} must contain PASS and no FAIL')
        if sum(len(x) > 3 and x[1] == L and x[3].startswith(f'screen: {q} ') for x in rows('GATE-PASSES.tsv')) >= 2: e.append(f'{q}: two screens used. Decide with what they measured.')
        if e: no(*e)
        passed(kind); print('iron gate: one-card screen, no credit for a merge,', kind); sys.exit(0)
    # Quality (coordinator, 2026-12-25): the user approved 8-bit math for the prompt if the WHOLE MODEL keeps its answers. This is that test: three cards, against the float prompt.
    # Every named proof is approximate, has passed its one-card screen, and says in "refuted_if" which quality fails it. Six runs per set of proofs. No credit for a merge.
    z = re.match(r'quality: ([a-z0-9][a-z0-9_,-]*) (\S.{19,})', kind)
    if z:
        e = [] if L == 'clprefill' else ['a quality run is only for clprefill (approximate prompt kernels)']
        for q in z[1].split(','):
            r = subprocess.run(['git', '-C', str(R/L/'src'), 'show', f'HEAD:proofs/{q}/proof.json'], capture_output=True, text=True)
            try: p = json.loads(r.stdout)
            except ValueError: e.append(f'proofs/{q}/proof.json is not committed in {L}/src'); continue
            if p.get('approximate') is not True or (p.get('impact') or {}).get('path') != 'prompt': e.append(f'{q}: the proof must say "approximate": true and impact path "prompt"')
            if not re.search(r'KL|top-1|five criteria', str(p.get('refuted_if'))): e.append(f'{q}: "refuted_if" names no quality limit')
            ok = {x[2] for x in ran if x[1] == L and x[4] == 'rc=0' and x[3] in ('cards=0', 'cards=1', 'cards=2')}
            if not any(len(x) > 3 and x[1] == L and x[2] in ok and x[3].startswith(f'screen: {q} ') for x in rows('GATE-PASSES.tsv')): e.append(f'{q}: no passed one-card screen')
        # User, 2026-12-25 23:15: one seventh and last run, qual5c.
        # User, 2026-12-25 22:4x: the run qual5b was cancelled while it waited and never started; this ONE entry does not count, one replacement run. The limit of six stays.
        if sum(len(x) > 3 and x[1] == L and x[3].startswith(f'quality: {z[1]} ') and x[:3] != ['12-25 22:23:15', 'clprefill', 'qual5b'] for x in rows('GATE-PASSES.tsv')) >= (7 if run == 'qual5c' else 6): e.append('six quality runs used. Decide with what they measured.')
        if e: no(*e)
        passed(kind); print('iron gate: quality test of an approved approximation, no credit for a merge,', kind); sys.exit(0)
    # Quality (coordinator, 2026-12-25): the user approved 8-bit math for the prompt if the WHOLE MODEL keeps its answers. This is that test: three cards, against the float prompt.
    # Every named proof is approximate, has passed its one-card screen, and says in "refuted_if" which quality fails it. Six runs per set of proofs. No credit for a merge.
    z = re.match(r'quality: ([a-z0-9][a-z0-9_,-]*) (\S.{19,})', kind)
    if z:
        e = [] if L == 'clprefill' else ['a quality run is only for clprefill (approximate prompt kernels)']
        for q in z[1].split(','):
            r = subprocess.run(['git', '-C', str(R/L/'src'), 'show', f'HEAD:proofs/{q}/proof.json'], capture_output=True, text=True)
            try: p = json.loads(r.stdout)
            except ValueError: e.append(f'proofs/{q}/proof.json is not committed in {L}/src'); continue
            if p.get('approximate') is not True or (p.get('impact') or {}).get('path') != 'prompt': e.append(f'{q}: the proof must say "approximate": true and impact path "prompt"')
            if not re.search(r'KL|top-1|five criteria', str(p.get('refuted_if'))): e.append(f'{q}: "refuted_if" names no quality limit')
            ok = {x[2] for x in ran if x[1] == L and x[4] == 'rc=0' and x[3] in ('cards=0', 'cards=1', 'cards=2')}
            if not any(len(x) > 3 and x[1] == L and x[2] in ok and x[3].startswith(f'screen: {q} ') for x in rows('GATE-PASSES.tsv')): e.append(f'{q}: no passed one-card screen')
        if sum(len(x) > 3 and x[1] == L and x[3].startswith(f'quality: {z[1]} ') for x in rows('GATE-PASSES.tsv')) >= 6: e.append('six quality runs used. Decide with what they measured.')
        if e: no(*e)
        passed(kind); print('iron gate: quality test of an approved approximation, no credit for a merge,', kind); sys.exit(0)
    m = re.match(r'(trace|exact|load|fix): (\S.{19,})', kind)
    if m and m[1] == 'fix':
        name = m[2].split()[0].strip(',:;')
        if not any(x[1] == L and x[2] == name and x[4] != 'rc=0' for x in done):
            no(f'"fix:" must start with the failed run it repairs: -m "fix: RUN_NAME what is checked". {name!r} is no failed run of {L} in CARD-LOG.tsv.',
               'A test for a new idea needs a proof (-p). A search for a fault starts on the CPU.')
    elif m and L not in KINDS[m[1]].split():
        no(f'-m {m[1]} is only for: {KINDS[m[1]]}. Your run is a test of an idea and needs a proof (-p), or belongs into the combined run of clmega.')
    if m and m[1] == 'exact':     # seven Opus lanes had never recorded a step (audit 2026-12-25): exactness runs belong to a running cycle too
        lp = [x for x in rows(f'{L}/work/LOOP.tsv') if len(x) > 2 and x[2] != 'RESULT']
        if not lp or lp[-1][2] in ('LEARN', 'JOIN', 'MEASURE'): no(f'an exactness run belongs to a running loop cycle with a ranked idea. {L} has none: run python3 {R}/loop.py {L} and do the step it names.')
    if m: passed(kind); print('iron gate: no speed claim,', kind); sys.exit(0)
    no('no proof named. Speed test: card.sh -p SLUG[,SLUG] (proofs/SLUG/proof.json committed in your src).',
       'No speed claim: card.sh -m "trace|exact|load|fix: reason of at least 20 characters". Timings of such a run may not be used as a gain.')
import merge_gate as g
from engine import lessons
git = lambda *a: subprocess.run(['git', '-C', str(R/L/'src'), *a], check=True, capture_output=True, text=True).stdout
WRONG_VALUES = '''bf16_k4_m6 bf16_m6 bf16_multi_m6 bf16_row1_pub_m1 compress_ikey_m6 compress_kv_m6 csa_f32 csa_m1_f32 csa_m6_f32 csa_m6_f32_t3 dense_q5k_m6_f32 fp4_row fp4_row_fast gu_m1_f32_q1_0_pl hc_mix_m6 idx_q_prep_m6 idx_q_prep_pack_m6 idx_score_mx4 idx_score_mx4_m idx_score_mx4_m12 ikey_mx4_write ikey_mx4_write_m ikey_mx4_write_m12 lut_gu_q1_0 lut_gu_q1_0_r1 mixpair_gu mixpair_m6_q5 mixpair_qa post_hc_m6 post_y_m6 prepare prepare_m6 rope_ring_fused rope_tail rope_tail_multi state_mix_m1 state_mix_m6 state_post_y state_router wave_score wave_score_m6'''.split()   # kernels in which b7528db12e72 and 0fe5a0f709ec compute wrong values (clrule, 2026-12-25)
from sim_version import old_simulator
total, bad, paths = 0.0, [], set()
for s in dict.fromkeys(proof.split(',')):
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]*', s): bad.append(f'{s!r}: not a proof name'); continue
    with tempfile.TemporaryDirectory() as d:
        try:
            for f in git('ls-tree', '--name-only', 'HEAD', f'proofs/{s}/').split():
                if f.endswith('.json'): (Path(d)/Path(f).name).write_text(git('show', f'HEAD:{f}'))
            if not (Path(d)/'proof.json').exists(): bad.append(f'{s}: proofs/{s}/proof.json is not committed in {L}/src'); continue
            raw = (Path(d)/'proof.json').read_bytes(); p = json.loads(raw); p['_dir'] = d; p['_sha'] = hashlib.sha256(raw).hexdigest()
            e = g.check(p, True) + lessons.check(p, R); c = p.get('cpu_check') or {}
            e += old_simulator(p, s, R, L)
            if not isinstance(c, dict): c = {}
            if c.get('log'):
                f = R/str(c['log'])
                if not f.is_file(): e.append(f'cpu_check: {f} does not exist')
                else:
                    t = f.read_text(errors='replace')
                    w = [v for v in ('b7528db12e72', '0fe5a0f709ec') if v in t]; k = sorted({n for n in WRONG_VALUES if re.search(r'(?<![a-z0-9])(?:vj_ds41_(?:iq1m_|tile_)?)?'+n+r'(?![a-z0-9_])', t)}) if w else []
                    if k: e.append(f'cpu_check: {f} compares values of {", ".join(k[:4])} with simulator {w[0]}, which computes wrong values there (COMMON.md UPDATE 145). Repeat the comparison with the newest version; the times stay valid')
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
            us, why = lessons.credit(p, slug=s, root=R); total += us; paths.add((p.get('impact') or {}).get('path') or 'step')
            for x in why: print('iron gate:  ', x)
            print(f'iron gate: {s} PASS, claim {p["impact"]["step_us_saved"]:.0f} us, {us:.0f} us left by the calculation and the measured history')
            # A run with wrong values: the next one needs a CPU comparison made after it (pipe2, pipe2d).
            w = [x for x in ran if x[1] == L and x[4] == 'rc=1' and any(len(y) > 3 and y[1] == L and y[2] == x[2] and s in y[3].split(',') for y in rows('GATE-PASSES.tsv'))]
            sv = R/str(p.get('same_values') or c.get('log') or '')
            if w and not (sv.is_file() and sv.stat().st_mtime > time.mktime(time.strptime(time.strftime('%Y ')+w[-1][0], '%Y %m-%d %H:%M:%S'))): bad.append(f'{s}: run {w[-1][2]} failed after the last CPU comparison. Reproduce the error on the CPU first, then a new comparison.')
        except Exception as x: bad.append(f'{s}: {type(x).__name__}: {x}')
seen = {(x[1], x[2]) for x in ran if x[4] in ('rc=0', 'rc=75')}     # a run that stopped before its result has measured nothing
for q in dict.fromkeys(proof.split(',')):
    n = len({x[2] for x in rows('GATE-PASSES.tsv') if len(x) > 3 and x[1] == L and q in x[3].split(',') and (x[1], x[2]) in seen})
    if n >= 2 and not any(len(x) > 3 and x[0] == L and x[1] == q and x[2] == run for x in rows('GATE-ALLOW.tsv')): bad.append(f'{q}: already measured in {n} card runs. Merge it, hand it to clmega, or write it down as refuted; a changed idea needs its own proof.')
# One loop for all lanes (order of the user, 2026-12-25): a speed test needs the steps MEASURE to CPU of the running cycle.
lp = [x for x in rows(f'{L}/work/LOOP.tsv') if len(x) > 2 and x[2] != 'RESULT']; cy = lp[-1][1] if lp and lp[-1][2] not in ('LEARN', 'DROP', 'JOIN') else ''
okd = {q for x in lp if x[1] == cy and x[2] == 'CPU' for q in x[3].split(',')}
if set(proof.split(',')) - okd: bad.insert(0, f'loop: {", ".join(sorted(set(proof.split(","))-okd))} not through the steps MEASURE > RANK > LOOKUP > PROVE > CPU of the running cycle. Run ../../loop.py {L} and do the next step it names.')
for x in rows('GATE-DENY.tsv'):
    if len(x) > 2 and x[0] in ('*', L):
        for q in proof.split(','):
            if re.search(x[1], q): bad.insert(0, f'{q}: blocked, {x[2]}')
# Every candidate alone on ONE real card before three cards (user, 2026-12-25): a passed one-card run under the same proof, or the proof says why that is impossible.
if os.environ.get('VJ_CARDS') == '0,1,2':
    solo = {q for x in ran if x[4] == 'rc=0' and x[3] in ('cards=0', 'cards=1', 'cards=2') for y in rows('GATE-PASSES.tsv') if len(y) > 3 and y[1] == x[1] and y[2] == x[2] for q in y[3].split(',')}
    for q in dict.fromkeys(proof.split(',')):
        try: why = str((json.loads(git('show', f'HEAD:proofs/{q}/proof.json')).get('screen') or {}).get('none', ''))
        except Exception: why = ''
        if q not in solo and len(why) < 40: bad.append(f'{q}: no passed one-card run yet. Screen it alone with card.sh -c 0 -p {q} (exact and faster), or commit "screen": {{"none": "why one card cannot show it"}} in the proof.')
if bad: no(*bad[:10])
# User, 2026-12-25 23:15: a prompt change needs 10 ms per 1,200-token prompt after the discount = 50 us per six input tokens (merge_gate's unit). Decode and mixed bundles keep 1,000 us.
if paths == {'prompt'}: MIN_US = PROMPT_US
if total < MIN_US: no(f'the measured history leaves {total:.0f} us per step of this claim, a card run needs {MIN_US}.',
    'Bundle several proven changes into one run (-p a,b,c), or hand the switch to clmega for the combined run.')
passed(proof)
