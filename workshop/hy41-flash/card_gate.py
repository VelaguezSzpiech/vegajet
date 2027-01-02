#!/usr/bin/env python3
"""card_gate.py LANE SLUG[,SLUG]: IronGate before a speed test on the cards. Every slug: proofs/SLUG/proof.json committed in the lane with claim, refuted_if,
baseline_us, forecast_us, labelled inputs, iron_rule calls (run again here, exit code 0 needed) and
"cpu_check": {"log": "/abs/or/LANE/work/x.log"} (PASS, no FAIL) or {"none": "why the CPU cannot check it"},
"simulator": {"version": "b7528db12e72", "log": "file of base and new in which this version stands"} (the LAST version in irongate/sim/VERSIONS) or {"none": "why no kernel was simulated"}. Together at least 200 us per step (impact.step_us_saved)."""
import json, re, subprocess, sys, tempfile
from pathlib import Path
R = Path(__file__).resolve().parent; lane, slugs = sys.argv[1], sys.argv[2].split(','); EARLY = '--early' in sys.argv; NEED = 50 if '--small' in sys.argv else 200; src = R/lane/'src'; bad = []; saved = 0
def git(*a): return subprocess.run(['git', '-C', str(src), *a], capture_output=True)
for s in slugs:
    g = git('show', f'HEAD:proofs/{s}/proof.json')
    if g.returncode: bad.append(f'{s}: proofs/{s}/proof.json is not committed'); continue
    try: p = json.loads(g.stdout)
    except ValueError as e: bad.append(f'{s}: proof.json: {e}'); continue
    for k in ('claim', 'refuted_if', 'baseline_us', 'forecast_us', 'inputs', 'iron_rule'):
        if not p.get(k): bad.append(f'{s}: "{k}" is missing')
    if any(i.get('label') not in ('MEASURED', 'DERIVED', 'ESTIMATE') or not i.get('source') for i in p.get('inputs') or []): bad.append(f'{s}: every input needs a label and a source')
    v = (p.get('impact') or {}).get('step_us_saved')
    if not isinstance(v, (int, float)): bad.append(f'{s}: impact.step_us_saved is missing')
    else: saved += v
    for a in p.get('iron_rule') or []:           # audit 12-25: 11 of 42 proofs had been calculated for another model
        if '--model' in a and a[a.index('--model')+1] != 'hy41_iq3s_tp3': bad.append(f'{s}: iron_rule is calculated for {a[a.index("--model")+1]}, not for hy41_iq3s_tp3')
    c = p.get('cpu_check') or {}
    if EARLY: pass
    elif c.get('log'):
        f = Path(c['log']); f = f if f.is_absolute() else R/f
        t = f.read_text(errors='replace') if f.is_file() else ''
        if not re.search(r'\bPASS\b', t) or re.search(r'\bFAIL(ED)?\b', t): bad.append(f'{s}: CPU log {f} has no PASS, has a FAIL, or does not exist')
    elif len(c.get('none', '')) < 20: bad.append(f'{s}: "cpu_check" is missing')
    z = p.get('simulator') or {}                # owner's question of 2026-12-25: does everybody use the new simulator?
    if EARLY: pass
    elif z.get('version'):
        ok = {[l.split()[0] for l in Path('/srv/dev/projects/irongate/sim/VERSIONS').read_text().splitlines() if l.strip() and l[0] != '#'][-1]}   # newest only: older ones miss faults or compute wrong values
        f = Path(z.get('log') or '-'); f = f if f.is_absolute() else R/f
        if z['version'] not in ok: bad.append(f'{s}: simulator version {z["version"]} is not the newest one, {min(ok)}: repeat base and new with it')
        elif not f.is_file() or z['version'] not in f.read_text(errors='replace'): bad.append(f'{s}: simulator log {f} does not exist or does not name version {z["version"]}')
    elif len(z.get('none', '')) < 20: bad.append(f'{s}: "simulator" is missing (version and log, or none with the reason)')
    with tempfile.TemporaryDirectory() as d:
        for n in git('ls-tree', '--name-only', f'HEAD:proofs/{s}').stdout.decode().split(): (Path(d)/n).write_bytes(git('show', f'HEAD:proofs/{s}/{n}').stdout)
        for a in p.get('iron_rule') or []:
            if a[0] not in ('prove', 'what-if', 'ram', 'ram-prove', 'inspect', 'compose'): bad.append(f'{s}: iron_rule call {a[0]} is not allowed'); continue
            r = subprocess.run([str(R/'gate/math_engine/iron-rule'), *map(str, a)], cwd=d, capture_output=True, text=True, timeout=100)
            if r.returncode: bad.append(f'{s}: iron-rule {" ".join(map(str, a))[:80]} ended with {r.returncode}: {(r.stderr or r.stdout).strip()[-160:]}')
if not bad and saved < NEED: bad.append(f'together only {saved:.0f} us per step, at least {NEED} needed: bundle small ones')
for b in bad: print('IronGate:', b)
if not bad: print(f'IronGate: PASS, {saved:.0f} us per step claimed')
sys.exit(7 if bad else 0)
