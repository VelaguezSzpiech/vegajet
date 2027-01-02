#!/usr/bin/env python3
"""merge_gate.py LANE_REPO BASE HEAD: no speed-relevant commit is merged without an Iron Rule proof.
Each commit that touches a hot path needs a trailer 'Proof: <slug>' (or a line '<sha> <slug>' in proofs/COMMITS), with proofs/<slug>/proof.json,
or 'Proof: none <reason>' when it claims no speed gain. The gate runs the Iron Rule calls again itself; it never runs code of a lane.
Since UPDATE 68 proof.json also needs the effect on the whole step (layers x delta, not one layer):
  "impact": {"rows": 1 or 6, "parts": [{"op": "gate_up", "format": "Q1_0", "layers": 24, "delta_us": 12.5}], "step_us_saved": 300.0}
delta_us = microseconds saved per layer. Every part also names "block": the kernel(s) on the critical path it shortens
(engine/critpath.py); the claim may not exceed their time there. ops: gate_up, down (format required), every other name is a per-layer part of the chain
(layers <= 40), "head", "prepare", "router", "draft_*" with their own count per step in "layers".
Prompt speed: impact "path": "prompt", "rows": 6; blocks come from catalogs/critpath/pos1200_tile.txt ("copy", "host experts", "host*"), all
times in us per six input tokens = prompt time / 200, so 200 us are 40 ms of a 1,200-token prompt. Never mix it with a step proof in one run.
"larger_done": {"Q1_0": "<sha or measured reason>"} is needed when a smaller format is worked on before a larger one."""
import hashlib, json, re, subprocess, sys
from pathlib import Path
G = Path(__file__).resolve().parent
RULE = G/'math_engine/iron-rule'
HOT = re.compile(r'^(ops/|core/|models/|planner/|include/)')
CALLS = {'prove', 'what-if', 'compose', 'inspect', 'ram', 'ram-prove', 'ram-replay'}
LABELS = {'MEASURED', 'DERIVED', 'ESTIMATE'}
MODEL = 'ds41_iq1m_tp3'

# layers per format in deepseek-v4.1-flash-1214-iq1_s, counted from the GGUF headers (UPDATE 67)
FORMATS = {'gate_up': {'Q1_0': 24, 'IQ1_S': 14, 'IQ2_XS': 2}, 'down': {'IQ1_S': 26, 'IQ1_M': 4, 'IQ2_XS': 4, 'Q1_0': 4, 'IQ2_XXS': 2}}

def impact(p):
    i = p.get('impact')
    if not isinstance(i, dict) or not isinstance(i.get('parts'), list) or not i['parts'] or i.get('rows') not in (1, 2, 3, 4, 5, 6) or not isinstance(i.get('step_us_saved'), (int, float)):
        return ['missing impact block {rows, parts[{op, format, layers, delta_us}], step_us_saved}: see the docstring of gate/merge_gate.py']
    e, total, best = [], 0.0, {}
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)
    for q in i['parts']:
        if not isinstance(q, dict) or not q.get('op') or not num(q.get('layers')) or not num(q.get('delta_us')): e.append(f'impact part incomplete: {q}'); continue
        op, n = q['op'], q['layers']
        if op in FORMATS:
            f = q.get('format')
            if f not in FORMATS[op]: e.append(f'{op}: format {f} is not in our file {FORMATS[op]}'); continue
            if n != FORMATS[op][f]: e.append(f'{op} {f} runs in {FORMATS[op][f]} layers, not {n}')
            best.setdefault(op, []).append(f)
        elif not 0 < n <= 40: e.append(f'{op}: {n} layers, the model has 40')
        total += n*q['delta_us']
    if abs(total-i['step_us_saved']) > max(1.0, .02*abs(total)): e.append(f'step_us_saved {i["step_us_saved"]} is not layers x delta_us = {total:.1f}')
    if total <= 0: e.append('no gain in the whole step')
    done = p.get('larger_done') or {}
    for op, fs in best.items():
        for f, n in FORMATS[op].items():
            if n > max(FORMATS[op][x] for x in fs) and len(str(done.get(f, ''))) < 7: e.append(f'{op}: {f} ({n} layers) is larger and untouched; do it first or give larger_done["{f}"]')
    return e

def critical_path(p):
    """(errors, notes): the credit of a proof is limited to the time of its blocks on the measured critical path."""
    old = G/'math_engine/catalogs/PROOFS_BEFORE_CRITPATH.txt'
    if old.exists() and p.get('_sha') in old.read_text().split(): return [], []
    sys.path.insert(0, str(G/'math_engine'))
    try:
        from engine import critpath
        data = critpath.load()
        e, warns, credit = critpath.judge(p['impact'], data)
        notes = [f'WARN {w}' for w in warns + [critpath.stale()] if w]
        if credit: notes.insert(0, 'critical path credit: ' + ', '.join(f'{max(0, v)/1000:.2f} ms at position {pos}' for (pos, _), v in credit.items()))
    except Exception as x: return [f'critical path unavailable: {type(x).__name__}: {x}'], []
    return e, notes

def check(p, ready):
    e = impact(p)
    if not e:
        e, p['_notes'] = critical_path(p)
    for k in ('claim', 'baseline_us', 'forecast_us', 'inputs', 'iron_rule', 'refuted_if'):
        if not p.get(k): e.append(f'missing {k}')
    if [x for x in e if x.startswith('missing') and 'impact' not in x]: return e
    b, f = p['baseline_us'], p['forecast_us']
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0 for x in (b, f)): return ['baseline_us and forecast_us must be positive numbers']
    if f >= b: e.append(f'no gain: {f} us is not below {b} us')
    for i in p['inputs']:
        if not isinstance(i, dict) or i.get('label') not in LABELS or 'value' not in i or not i.get('source'): e.append(f'input without value, label or source: {i}')
    kinds = set()
    for c in p['iron_rule']:
        if not isinstance(c, list) or not c or c[0] not in CALLS or not all(isinstance(a, str) for a in c): e.append(f'call not allowed: {c}'); continue
        kinds.add(c[0])
        if '--model' not in c or c[c.index('--model')+1:][:1] != [MODEL] or c.count('--model') != 1 or any(a.startswith('--model=') for a in c): e.append(f'proof must be calculated for {MODEL}: {c}'); continue
        r = subprocess.run([str(RULE), *c], capture_output=True, text=True, timeout=60, cwd=p['_dir'])
        if r.returncode: e.append(f'Iron Rule exit {r.returncode} for {" ".join(c)}: {(r.stdout+r.stderr).strip()[:300]}')
        if c[0] == 'ram-prove' and not r.returncode:
            o = json.loads(r.stdout)
            for k, v in (('baseline_us', b), ('forecast_us', f)):
                if abs(o[k]-v) > .01*o[k]: e.append(f'{k} {v} differs from the rule: {o[k]:.0f}')
    if not kinds & {'prove', 'ram-prove'}: e.append('only prove or ram-prove proves a gain')
    if ready and not any(c[0] in ('prove', 'ram-prove') and MODEL in c for c in p['iron_rule'] if isinstance(c, list) and c): e.append(f'needs a prove or ram-prove call on {MODEL}')
    return e

def attention_cpu_check(p, text):
    """Card admission only: a dispatch test alone does not check long-context math."""
    impact = p.get('impact') or {}
    def attention(q):
        blocks = q.get('block') or []
        if isinstance(blocks, str): blocks = [blocks]
        return any(str(x).lower().startswith(('csa_', 'idx_', 'wave_score_', 'sparse attention'))
                   for x in [q.get('op'), *blocks])
    if not any(attention(q) for q in impact.get('parts', []) if isinstance(q, dict)):
        return []
    rows = impact.get('rows')
    for line in (text or '').splitlines():
        fields = dict(re.findall(r'\b(\w+)=([^\s,]+)', line.lower()))
        if not re.search(r'\bPASS\b', line) or fields.get('real') != '1': continue
        if fields.get('pos') != '1200' or fields.get('m') != str(rows): continue
        if fields.get('biteq') == '1': return []
        try: error = float(fields['rell2'])
        except (KeyError, ValueError): continue
        if 0 <= error <= 1e-6: return []
    return [f'cpu_check: attention needs a real-data numerical comparison: PASS real=1 pos=1200 m={rows} bitEq=1 (or relL2 <= 1e-6) on one line']


def expected(p, slug=None):
    """What the measured history says about the claim. Information only: it changes no verdict."""
    try:
        sys.path.insert(0, str(G/'math_engine'))
        from engine import step_model
        r = step_model.predict(p['impact']['parts'], slug=slug)
    except Exception as x: return f'       step model unavailable: {type(x).__name__}: {x}'
    out = f'       from measured history: expect -{r["expected_us"]/1000:.2f} ms (seen range {-r["low_us"]/1000:+.2f} .. {-r["high_us"]/1000:+.2f} ms)'
    for q in r['parts']:
        if q['kind'] == 'kernel_small': out += f'\n       WARN {q["op"]}: under 10 us per layer, a probe cannot show it (attn v3: 8.7 us faster in the probe, 0.47 ms slower in the step); only a whole-step run counts'
        if q['kind'] == 'kernel_few_layers': out += f'\n       WARN {q["op"]}: runs in few layers; the one measured case gave under a fifth of layers x delta'
    return out

def main():
    repo, base, head = sys.argv[1:4]
    git = lambda *a: subprocess.run(['git', '-C', repo, *a], check=True, capture_output=True, text=True).stdout
    ready = (G/'math_engine/specs/models'/f'{MODEL}.json').exists() and (G/'BASELINE_MEASURED').exists()
    try: late = dict(l.split()[:2] for l in git('show', f'{head}:proofs/COMMITS').splitlines() if len(l.split()) > 1)
    except subprocess.CalledProcessError: late = {}
    import tempfile
    bad = 0; seen = {}
    for sha in git('rev-list', '--reverse', '--no-merges', f'{base}..{head}').split():
        files = git('show', '--format=', '--name-only', sha).split('\n'); title = git('log', '-1', '--format=%h %s', sha).strip()
        if not any(HOT.match(f) for f in files): print('skip ', title); continue
        m = re.search(r'^Proof:\s*(\S+)\s*(.*)$', git('log', '-1', '--format=%B', sha), re.M)
        slug, why = (m[1], m[2]) if m else (next((v for k, v in late.items() if len(k) >= 7 and sha.startswith(k)), None), '')
        if slug == 'none' and len(why) > 10: print('none ', title, '|', why); continue
        if not slug or not re.fullmatch(r'[a-z0-9][a-z0-9_-]*', slug) or slug == 'none': err = ['no proof named']
        elif slug in seen: err = seen[slug]
        else:
            with tempfile.TemporaryDirectory() as d:
                try:
                    for f in git('ls-tree', '--name-only', head, f'proofs/{slug}/').split():
                        if f.endswith('.json'): (Path(d)/Path(f).name).write_text(git('show', f'{head}:{f}'))
                    raw = (Path(d)/'proof.json').read_bytes(); p = json.loads(raw); p['_dir'] = d; p['_sha'] = hashlib.sha256(raw).hexdigest(); err = check(p, ready)
                    if not err: print(f'      {slug}: {p["baseline_us"]} -> {p["forecast_us"]} us FORECAST (x{p["baseline_us"]/p["forecast_us"]:.2f}), whole step -{p["impact"]["step_us_saved"]/1000:.2f} ms at {p["impact"]["rows"]} rows')
                    if not err: print(expected(p, slug), *(f'\n       {n}' for n in p.get('_notes', [])), sep='')
                except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as x: err = [f'proof.json unreadable: {x}']
            seen[slug] = err
        print('PASS ' if not err else 'FAIL ', title, *(f'\n       - {x}' for x in err)); bad += bool(err)
    print('strict: prove on', MODEL if ready else '(not yet: model or measured baseline missing)'); return 1 if bad else 0
if __name__ == '__main__': raise SystemExit(main())
