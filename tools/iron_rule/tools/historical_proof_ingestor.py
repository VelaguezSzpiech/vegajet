#!/usr/bin/env python3
"""Offline VegaJet evidence compiler. No imports from the captured system.

One run per live directory; retain intra-process arms/cases.  A PASS is not
necessarily an improvement or a reference check. See the emitted conventions.
"""
import argparse
import ast
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
import re
from statistics import median

ROOT = Path(__import__("os").environ.get("VJ_SWARM_ROOT", __import__("os").path.expanduser("~/.local/state/vegajet-ds41")))
OUT = Path(__file__).resolve().parent.parent / 'catalogs'
LEDGER = ROOT/'OPTIMIZATION-LEDGER-2026-12-14.md'
SPEC = 's3_lanes_w36/live_baseline_w33'
RAW = 's3_lanes_w36/live_raw_m1_base'
METRICS = ('prose64', 'code64', 'repeat128', 'raw_m1', 'prefill3200', 'warm_ttft_ms')
WORK = ('Prose64', 'Code64', 'Repeat128')
TERMS = {
    'HBM_bytes': 'cold routed B(m)=expert_bytes/TP * sum_e e*(1-(1-k/e)^m); iid rows, one read per unique expert, not a counter',
    'waves/SIMD': 'formal BW=stream*w/(w+8), w=SIMDs*w_SIMD effective waves/CU; roof=max(HBM,L2,VALU)',
    'BAR0_bytes': 'extra bytes=(m-1)*2*layers*width*2*(TP-1); ms=bytes/(1e6*GB/s) at fixed startup',
    'dispatch_count': 'launch prior ms=D*gap_us/1000; packets are not necessarily kernel launches',
    'empty_wg_count': 'legacy W=sum_t sum_r (ceil(cap/r)-floor(t/r)); ms=W*empty_ns/1e6',
    'E_accepted': 'E=accepted/steps; R=1000*(1+E+boundary/steps)/(decode_ms/steps), boundary=N-steps-accepted',
    'tracing_overhead': 'T_observed=T_uninstrumented+T_trace; not separable if code or path also changed',
    'unwired_dispatch': 'required kernel must have observed calls>0; flag alone earns zero speed credit',
    'sha_reduction_order': 'required: N=N_ref AND output_sha256=ref. Inequality refutes parity, not proof of a particular reduction order',
}


def encoded(data):
    return json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + '\n'


def digest(data):
    return sha256(encoded(data).encode()).hexdigest()


class Archive:
    def __init__(self, root):
        self.root, self.files = root, {}

    def read(self, path):
        # Never follow symlinks exported by a worktree or paths in a log.
        if path.is_symlink() or not path.is_file() or path.resolve() != path.absolute():
            raise ValueError(f'not a regular unsymlinked input: {path}')
        data = path.read_bytes()
        name = str(path.relative_to(self.root)) if path.is_relative_to(self.root) else str(path)
        self.files[name] = sha256(data).hexdigest()
        try:
            return data.decode('utf-8')
        except UnicodeDecodeError as error:
            raise UnicodeDecodeError(error.encoding, error.object, error.start, error.end,
                                     f'{error.reason}: {path}') from error

    def discover(self):
        dirs = set()
        for lane in sorted(self.root.glob('s3_lanes_w*')):
            if lane.is_symlink() or not lane.is_dir():
                continue
            for parent, _, names in os.walk(lane, followlinks=False):
                for name in {'summary.json', 'server.log', 'rpc_results.jsonl'}.intersection(names):
                    f = Path(parent)/name
                    if not f.is_symlink() and f.is_file():
                        dirs.add(f.parent)
        return sorted(dirs)


def ledger_entries(text):
    """Keep the literal negative statement, not an inferred global flag ban."""
    heading, entries = '', []
    pattern = r'\b(fail\w*|regress\w*|slower|reject\w*|mismatch\w*|crash\w*|hangs?|fault\w*|timeout\w*|revert\w*|lost|loss|avoid|do not|dead.end|no.go|unwired|broken|incorrect|wrong|negative)\b'
    for i, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if line.startswith('#'):
            heading = line.lstrip('# ')
            continue
        if not line or not re.search(pattern, line, re.I):
            continue
        if re.fullmatch(r'[| :\-]+', line):
            continue
        entries.append(dict(line=i, section=heading, text=line, negative_evidence_rule={
            'action': 'REVIEW_BEFORE_REUSE', 'statement_sha256': digest([heading, line]),
            'mentioned_flags': sorted(set(re.findall(r'\b(?:VEGAJET|VJ)_[A-Z0-9_]+(?:=[\w.-]+)?', line))) }))
    return entries


def fields(line):
    out = {}
    for k, s in re.findall(r'([\w+]+)=([^\s,]+)', line):
        if re.fullmatch(r'-?\d+', s):
            out[k] = int(s)
        elif re.fullmatch(r'-?\d+\.\d+(?:ms)?', s):
            out[k] = float(s.removesuffix('ms'))
        else:
            out[k] = s
    return out


def stats(values):
    return dict(n=len(values), median=median(values), min=min(values), max=max(values))


def parse_log(text):
    groups, submits = defaultdict(list), defaultdict(list)
    verify, tags, emitted, prefill, arenas, hits, cascades, evidence = ([] for _ in range(8))
    fences, counts, unavailable = Counter(), Counter(), []
    cap = None
    block_max = []
    for i, line in enumerate(text.splitlines(), 1):
        low = line.lower().replace('_', '-')
        if 'verify-mri' in low or 'tag-mri' in low:
            tag = 'tag-mri' in low
            counts['TAG_MRI' if tag else 'VERIFY_MRI'] += 1
            row = fields(line.split('|', 1)[0])
            row['line'] = i
            m = str(row.get('M', '?'))
            if 'total=' in line:
                row['kernels'] = {name: dict(calls=int(n), ms=float(ms)) for name, n, ms in
                                  re.findall(r'([\w.:-]+)\((\d+)x\)\s*=\s*([\d.]+)ms', line)}
                (tags if tag else verify).append(row)
            elif 'dispatches' in row:
                emitted.append(row)
            elif 'rank' in row:
                submits[m, row['rank']].append(row)
            elif 'route' in row or 'verify_span_ms' in row:
                groups[m].append(row)
            else:
                unavailable.append(dict(line=i, text=line))
        elif '[ds41-prefill]' in low or 'prefill-trace' in low:
            prefill.append(dict(fields(line), line=i, kind='seed' if 'prompt_seed' in line else 'wide' if 'wide=1' in line else 'other'))
        elif 'VJ_DS41_FAST_PREFILL rank=' in line:
            a = fields(line)
            a['margin_bytes'] = a['cap'] - a['used'] - a['extra'] - a['reserve']
            arenas.append(dict(a, line=i))
        elif 'FITQ prompt seed capacity:' in line:
            cap = int(re.search(r'M<=(\d+)', line)[1])
        elif 'spec_cascade: zero-tax' in line:
            block_max.append(0)
        elif 'spec_cascade: steps=' in line:
            cascades.append(dict(fields(line), line=i))
        elif 'k_hist={' in line and cascades:
            cascades[-1]['k_hist'] = {k:int(n) for k,n in re.findall(r'(\d+):(\d+)', line.split('k_hist={')[1])}
        elif 'smart_v2: verify_ms' in line and cascades:
            cascades[-1]['smart_ms'] = fields(line)
        elif 'prefix cache HIT:' in line:
            match = re.search(r'\), ([\d.]+) ms', line)
            if match:
                hits.append(dict(fields(line), line=i, restore_ms=float(match[1])))
        elif 'fence-report rank=0 verify' in line:
            n = fields(line)['packets']
            fences[n] += 1
            if block_max:
                block_max[-1] = max(block_max[-1], n)
        elif any(t in line for t in ('completion failed GPU', 'wait snapshot rank=', 'pack VM attach failed',
                                      'unknown option for serve:', 'dynamic shortlist: prompt_tokens=',
                                      'W36 flags:', 'DS4.1 policy requested:', 'DRAFT_OVERLAY:')):
            evidence.append(dict(line=i, text=line))
    if len(block_max) == len(cascades):
        for c,n in zip(cascades, block_max):
            c['max_logged_verify_packets_rank0'] = n or None
    # Width statistics keep stamped observations distinguishable; ranks are not extra steps.
    def summarize(rows):
        cols = defaultdict(list)
        for r in rows:
            for k, v in r.items():
                if k not in ('pos', 'M', 'line', 'rank') and isinstance(v, (int, float)):
                    cols[k].append(v)
        return {'n': len(rows), 'stats': {k:stats(v) for k,v in cols.items()}}
    spans = {}
    for m, rows in groups.items():
        spans[m] = summarize(rows)
        spans[m]['routes'] = dict(Counter(r.get('route', '?') for r in rows))
        for stamped in (False, True):
            times = [r['verify_span_ms'] for r in rows if 'verify_span_ms' in r and ('stamped' in r.get('route', '')) == stamped]
            if times:
                spans[m]['stamped_ms' if stamped else 'plain_ms'] = stats(times)
    return {'VERIFY_MRI': dict(lines=counts['VERIFY_MRI'], by_M=spans, emitted=emitted, gpu=verify, unavailable=unavailable,
                               submissions={f'M{m}/rank{r}': summarize(v) for (m,r),v in submits.items()}),
            'TAG_MRI': tags, 'PREFILL_TRACE': prefill, 'arena': arenas, 'seed_capacity': cap,
            'cascades': cascades, 'prefix_hits': hits, 'diagnostics': evidence,
            'rank0_verify_packet_histogram': {str(k):v for k,v in fences.items()}}


RUNNERS = {'w28_00_giga_mri_xray':'run_xray.py', 'w29a_hotswap_ab':'../run_w29_hotswap_ab.py',
           'w30_clean':'../run_w30_clean_cert.py', 'w30_full':'../run_w30_live_full.py',
           **dict.fromkeys(('aql_concurrent','prose_tree_m6'), '../run_w31_live_sweep.py'),
           **dict.fromkeys(('lossless_nvme','coprune_turbo'), '../run_w33_live_bench.py')}


def static_flags(source, mode):
    """Extract literal declarations, never run a historical launcher."""
    flags = {}
    def visit(nodes):
        for n in nodes:
            if isinstance(n, ast.If) and isinstance(n.test, ast.Compare) and ast.unparse(n.test.left) == 'MODE':
                visit(n.body if ast.literal_eval(n.test.comparators[0]) == mode else n.orelse)
            elif isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and ast.unparse(n.value.func) == 'env.update':
                for kw in n.value.keywords:
                    if kw.arg:
                        flags[kw.arg] = kw.value.value if isinstance(kw.value, ast.Constant) else 'expr:' + ast.unparse(kw.value)
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef):
            visit(node.body)
    return flags


def diff(flags, base):
    return {k: {'from':base.get(k), 'to':flags.get(k)} for k in sorted(flags.keys() | base.keys()) if flags.get(k) != base.get(k)}


def normalize(name):
    return name.removeprefix('GIGA.').replace('prose_64','Prose64').replace('code_64','Code64').replace('repeat_long_128','Repeat128').replace('repeat_128','Repeat128')


def measured(cases, mode):
    out, sources = dict.fromkeys(METRICS), {}
    def take(key, names, column):
        for name in names:
            row = cases.get(name, {})
            if row.get('ok') and row.get(column) is not None:
                out[key], sources[key] = row[column], [name, column]
                break
    for w in WORK:
        names = [w+'_'+a for a in ('warm','clean','p20','raw','mri')] + ['w29_all_'+w]
        take(w.lower(), names, 'tok_s')
    take('warm_ttft_ms', ['Code64_warm'], 'prefill_ms')
    take('prefill3200', ['Prefill3200w_cold'], 'prefill_tok_s')
    take('raw_m1', (['Prose64_warm','Prose64_clean'] if mode.startswith('raw_m1') else []) + ['raw_m1_clean','raw_m1_64'], 'tok_s')
    return out, sources


def attach(cases, mri):
    """Only join ordinal traces when counts and per-request token accounting agree.

    Every refused join is recorded in mri['join_diagnostics'] rather than
    silently dropping the trace attachment.
    """
    diagnostics = []
    rows = [r for k,r in cases.items() if not k.startswith('raw_m1') and r.get('ok')]
    casc = mri['cascades']
    if rows:
        if len(casc) not in (len(rows), len(rows)+1):
            diagnostics.append(dict(join='cascade', reason='count_mismatch',
                                    row_count=len(rows), cascade_count=len(casc),
                                    cases=sorted(k for k in cases if not k.startswith('raw_m1') and cases[k].get('ok'))))
        else:
            traces = casc[-len(rows):]  # possible 8-token startup probe
            bad = [k for (k,r),c in zip([(k,r) for k,r in cases.items()
                                         if not k.startswith('raw_m1') and r.get('ok')], traces)
                   if not (c.get('steps',0) > 0 and
                           r.get('completion_tokens',0)-c.get('steps',0)-c.get('accepted',0) in (0,1))]
            if bad:
                diagnostics.append(dict(join='cascade', reason='token_accounting_mismatch',
                                        cases=bad, row_count=len(rows), cascade_count=len(casc)))
            else:
                for (k,r),c in zip([(k,r) for k,r in cases.items()
                                    if not k.startswith('raw_m1') and r.get('ok')], traces):
                    r['cascade'] = c
    warm = [(k,r) for k,r in cases.items() if k.endswith('_warm')]
    hits = mri['prefix_hits']
    if warm:
        if len(hits) < len(warm):
            diagnostics.append(dict(join='prefix_hit', reason='insufficient_hits',
                                    warm_count=len(warm), hit_count=len(hits),
                                    cases=[k for k,_ in warm]))
        else:
            tail = hits[-len(warm):]
            bad = [k for (k,r),h in zip(warm,tail)
                   if h.get('matched') != r.get('prompt_tokens')]
            if bad:
                diagnostics.append(dict(join='prefix_hit', reason='prompt_match_mismatch',
                                        cases=bad, warm_count=len(warm), hit_count=len(hits)))
            else:
                for (k,r),h in zip(warm,tail):
                    r['restore_ms'] = h['restore_ms']
    mri['join_diagnostics'] = diagnostics


def ingest(ar, folder):
    rid = str(folder.relative_to(ar.root))
    def load(name, fallback):
        file = folder/name
        return json.loads(ar.read(file)) if file.is_file() else fallback
    s = load('summary.json', {})
    mode = s.get('mode', folder.name.removeprefix('live_'))
    flags, source = s.get('flags', {}), 'summary' if 'flags' in s else 'not captured'
    log = ar.read(folder/'server.log') if (folder/'server.log').exists() else ''
    cases, arms, errors = {}, [], list(s.get('failures', []))
    if s.get('error'):
        errors.append(s['error'])
    wrong = set(s.get('mismatched', []) + s.get('mismatches', []))
    rows = s.get('results', [])
    if 'arms' in s:
        for a in s['arms']:
            name = a['name']
            arm = {k:v for k,v in a.items() if k != 'results'}
            arm['results'] = {k:{f:v for f,v in row.items() if f!='output'} for k,row in a['results'].items()}
            if re.fullmatch(r'[\w-]+', name) and (folder/(name+'.log')).exists():
                arm['diagnostics'] = parse_log(ar.read(folder/(name+'.log')))['diagnostics']
            arms.append(arm)
        if arms:
            flags, source = arms[-1]['env'], 'target arm env'
            for k,r in arms[-1]['results'].items():
                b = arms[0]['results'].get(k, {})
                if not b or (r.get('tokens'),r.get('output_sha256')) != (b.get('tokens'),b.get('output_sha256')):
                    wrong.add(k)
    if not s:
        launch = load('launch.json', {})
        if launch:
            flags, source = launch['env'], 'launch.json'
        elif mode in RUNNERS:
            path = folder / RUNNERS[mode] if not RUNNERS[mode].startswith('../') else folder.parent / RUNNERS[mode][3:]
            if path.exists():
                flags, source = static_flags(ar.read(path), mode), 'static declarations only: '+path.name
        if (folder/'rpc_results.jsonl').is_file():
            rpc = [json.loads(l) for l in ar.read(folder/'rpc_results.jsonl').splitlines() if l.strip()]
            rows = [r for r in rpc if r.get('_tag') not in ('ping','shutdown')]
            if not rpc or rpc[-1].get('_tag') != 'shutdown' or not all(r.get('ok') for r in rpc):
                errors.append('incomplete or unsuccessful RPC sequence')
    if 'completion failed GPU' in log:
        errors.append('GPU completion failed')
    for r in rows:
        name = normalize(r.get('name') or r['_tag'])
        row = {k:v for k,v in r.items() if k not in ('mri_lines','spec_lines','_request','name')}
        if name in cases:
            raise ValueError(f'duplicate case: {rid} {name}')
        if not r.get('ok'):
            errors.append('failed request: '+name)
        if r.get('sha_status')=='MISMATCH' or (r.get('sha_ref') and r['sha_ref']!=r.get('output_sha256')):
            wrong.add(name)
        cases[name] = row
    if not arms and not cases:
        errors.append('no completed benchmark rows')
    mri = parse_log(log)
    attach(cases, mri)
    metrics, src = measured(cases, mode)
    build = {k:s[k] for k in ('binary_sha256','manifest_sha256','hsaco_count') if k in s}
    modules = sorted(set(re.findall(r'hsaco manifest ok: \([^,]*/([^,/]+\.hsaco), ([a-f0-9]{64})\)', log)))
    if modules:
        build.update(logged_module_count=len(modules), logged_module_set_sha256=digest(modules))
    return dict(run_id=rid, mode=mode, recorded_verdict=s.get('verdict'), flags=flags, flag_source=source,
                build=build,
                summary_gates={k:s[k] for k in ('reference_arm','lossless_gate','unreferenced','aggregate_tok_s','agent_tok_s') if k in s},
                cases=cases, arms=arms, errors=errors, mismatches=sorted(wrong), mri=mri,
                measured_tok_s=metrics, metric_sources=src)


def global_raw(ar):
    path = ar.root/'s3_lanes_w33/global_bench_w33.log'
    if not path.is_file():
        raise ValueError(f'missing W33 raw evidence log: {path}')
    log = ar.read(path)
    header = 'RUN 3: W33 RAW M=1'
    if header not in log:
        raise ValueError(f'W33 raw evidence log missing {header!r} header: {path}')
    tail = log.partition(header)[2]
    m = re.search(r'(\d+) prompt \+ (\d+) generated, wall ([\d.]+) ms \(prefill ([\d.]+), decode ([\d.]+), ([\d.]+) tok/s',tail)
    if not m:
        raise ValueError(f'W33 raw evidence run 3 unparseable: {path}')
    # The first two blocks duplicate RPC sessions. The third is a separate CLI run.
    case = dict(ok=True, prompt_tokens=int(m[1]), completion_tokens=int(m[2]), wall_ms=float(m[3]),
                prefill_ms=float(m[4]), decode_ms=float(m[5]), tok_s=float(m[6]))
    cases = {'raw_m1_64':case}
    metrics, src = measured(cases,'raw_m1_w33')
    note = path.with_name('run_w33_raw_m1.sh')
    prior = re.search(r'FUSE_BRIDGE=1 regressed ([\d.]+) -> ([\d.]+) tok/s', ar.read(note)) if note.exists() else None
    return dict(run_id=str(path.relative_to(ar.root))+'#3', mode='raw_m1_w33', recorded_verdict=None,
                flags={'VJ_DS41_FITQ_RAW_FUSE_BRIDGE':'1'} if prior else {}, flag_source='run header + launcher historical comment only',
                build={}, summary_gates={}, cases=cases, arms=[], errors=[], mismatches=[], mri=parse_log(tail),
                reported_control_tok_s=float(prior[1]) if prior and float(prior[2])==case['tok_s'] else None,
                measured_tok_s=metrics, metric_sources=src)


# Explicit cohort edges, never nearest path or fastest result. Legacy cross-session
# comparisons are descriptive; they cannot establish a controlled intervention.
CONTROLS = {
    'run05_recipe_e_w23_1m_m12':'run04_recipe_e_1m_m12_clean',
    'run07_giga_fitq_w26_1m_m12':'run06_giga_fitq_1m_m12',
    'run10_giga_fitq_w27_1m_m12':'run07_giga_fitq_w26_1m_m12',
    'run11_giga_fitq_w27_turbo_1m_m12':'run10_giga_fitq_w27_1m_m12',
    'run12_recipe_e_w27_turbo_1m_m12':'run05_recipe_e_w23_1m_m12',
    'w30_full':'w30_clean', 'aql_concurrent':'w30_clean', 'prose_tree_m6':'aql_concurrent',
    'lossless_nvme':'aql_concurrent', 'coprune_turbo':'lossless_nvme',
}


def paired(row, base):
    return bool(row.get('output_sha256') and row['output_sha256']==base.get('output_sha256') and
                row.get('completion_tokens')==base.get('completion_tokens') and row.get('prompt_tokens')==base.get('prompt_tokens'))


def step_proof(r):
    n, t = r['completion_tokens'], r['decode_ms']
    proof = dict(tokens=n, time_ms=t, reconstructed_tok_s=1000*n/t)
    if 'cascade' in r:
        c = r['cascade']
        s, a = c['steps'], c['accepted']
        proof.update(steps=s, accepted=a, E_accepted=a/s, boundary=n-s-a, ms_per_step=t/s, tokens_per_step=n/s)
    return proof


def compare(name, row, ref_name, base):
    """One exact, non-overlapping decomposition per measured endpoint.

    A negative gain is never recorded when output parity is false: tokens/s
    across different outputs is not a valid regression comparison.
    """
    result = []
    if not (row.get('ok') and base.get('ok')):
        return result
    kind = 'prefill' if name.startswith('Prefill') else 'decode'
    col = 'prefill_tok_s' if kind=='prefill' else 'tok_s'
    parity = paired(row, base)
    if row.get(col) and base.get(col):
        gain = 100*(row[col]/base[col]-1)
        if not (parity is False and gain < 0):
            x = dict(case=name, control_case=ref_name, endpoint=kind, parity=parity,
                     baseline=base[col], observed=row[col], gain_pct=gain)
            if kind=='decode' and 'cascade' in row and 'cascade' in base:
                a,b = step_proof(row), step_proof(base)
                x.update(work_ratio=a['tokens_per_step']/b['tokens_per_step'], cost_ratio=a['ms_per_step']/b['ms_per_step'],
                         delta_E=a['E_accepted']-b['E_accepted'], steps=[b['steps'],a['steps']],
                         identity='R1/R0=(N1/S1)/(N0/S0) / ((T1/S1)/(T0/S0))')
            else:
                x.update(ms_per_token=[1000/base[col],1000/row[col]], identity='R=1000/(ms/token)')
            result.append(x)
    if name.endswith('_warm') and row.get('prefill_ms') and base.get('prefill_ms'):
        a,b = row['prefill_ms'],base['prefill_ms']
        gain = 100*(1-a/b)
        if not (parity is False and gain < 0):
            x = dict(case=name,control_case=ref_name,endpoint='warm_ttft_ms',parity=parity,
                     baseline=b,observed=a,gain_pct=gain,delta_ms=a-b)
            if 'restore_ms' in row and 'restore_ms' in base:
                d = row['restore_ms']-base['restore_ms']
                x.update(delta_restore_ms=d, delta_nonrestore_ms=a-b-d, identity='delta TTFT=delta restore+delta residual')
            result.append(x)
    return result


def configuration(run):
    return {k:run[k] for k in ('flags','build')} | {
        'arms':[{k:a.get(k) for k in ('slots','cmd','env')} for a in run['arms']],
        'overlays':{k:v['swapped'] for k,v in run['cases'].items() if v.get('swapped')}}


def blocked(rule, config, endpoint):
    """Fail closed. A changed configuration requires fresh gates and is blocked."""
    if not rule:
        return False
    if rule['match']['config_sha256'] != digest(config):
        return True
    return '*' in rule['deny_endpoints'] or endpoint in rule['deny_endpoints']


def translate(run, index, modes):
    mode, cases, log = run['mode'],run['cases'],run['mri']
    ref_mode = run['summary_gates'].get('reference_arm') or CONTROLS.get(mode)
    ref = modes.get(ref_mode)
    if ref_mode in ('baseline_w33','raw_m1_base'):
        ref = index.get(RAW if ref_mode=='raw_m1_base' else SPEC)
    comparisons, terms, observations = [], {}, []
    errors, wrong = run['errors'],set(run['mismatches'])
    baseline = ref or run
    flag_base = baseline['flags']
    if run['arms']:
        b,a = run['arms'][0],run['arms'][-1]
        flag_base = b['env'] | {'--slots':b['slots']}
        for arm in run['arms']:
            for d in arm.get('diagnostics',[]):
                if 'failed' in d['text'] or 'unknown option' in d['text']:
                    errors.append(d['text'])
        if a.get('rc') != 0:
            terms['unwired_dispatch'] = {'admission_failed':True,'target_measurements':len(a['results']),
                                           'proof':'initialization is a prerequisite; target did not complete startup'}
        observations.append({'arm_exit_codes':{x['name']:x.get('rc') for x in run['arms']},
                             'parity':{k:{'tokens':[b['results'][k]['tokens'],v['tokens']],
                                          'hash_equal':b['results'][k]['output_sha256']==v['output_sha256']}
                                       for k,v in a['results'].items() if k in b['results']}})
        if a['results']:
            results = list(a['results'].values())
            observations.append({'aggregate_formula':'sum(tokens)/(max(end)-min(start))',
                                 'tok_s':sum(x['tokens'] for x in results)/(max(x['end'] for x in results)-min(x['start'] for x in results))})
    elif mode=='w29a_hotswap_ab':
        for w in WORK:
            for k in ('base1_', 'base2_'):
                n = 'w29_all_'+w
                comparisons.extend(compare(n,cases[n],k+w,cases[k+w]))
                if not paired(cases[n],cases[k+w]):
                    wrong.add(n)
        observations.append('same process A/B/A; overlay is indivisible, MRI arm excluded from timing comparison')
    elif ref:
        for name,r in cases.items():
            k = name
            if mode=='w30_full' and name.endswith(('_p20','_raw')):
                k = name.split('_')[0]+'_clean'
            if k not in ref['cases'] or k=='warmup':
                continue
            b = ref['cases'][k]
            comparisons.extend(compare(name,r,k,b))
            if (run['summary_gates'].get('reference_arm') or mode=='coprune_turbo') and not paired(r,b):
                wrong.add(name)
        if ref['build'] != run['build']:
            observations.append('build evidence differs: no single-flag causal identification')
    elif run.get('reported_control_tok_s'):
        b = run['reported_control_tok_s']
        v = run['measured_tok_s']['raw_m1']
        comparisons.append(dict(case='raw_m1_64', control_case='historical launcher comment', endpoint='decode',
                                observed=v,baseline=b,parity=None,gain_pct=100*(v/b-1),ms_per_token=[1000/b,1000/v]))
    elif ref_mode:
        errors.append('missing control: '+ref_mode)
    flags = run['flags'] | ({'--slots':run['arms'][-1]['slots']} if run['arms'] else {})
    run['flags_diff_vs_baseline'] = diff(flags,flag_base)
    run['baseline_id'] = baseline['run_id'] + ('#baseline' if run['arms'] else '#base1,base2' if mode=='w29a_hotswap_ab' else '#historical_note' if run.get('reported_control_tok_s') else '')
    if not ref and not run['arms'] and mode!='w29a_hotswap_ab':
        observations.append('no independent flag control; captured flags are the local anchor')
    accounting = {k:step_proof(v) for k,v in cases.items() if v.get('ok') and v.get('decode_ms') and v.get('completion_tokens')}
    if any('steps' in a for a in accounting.values()):
        terms['E_accepted'] = 'observed; see per-case steps, boundary and cost ratio'
    if log['rank0_verify_packet_histogram'] or log['VERIFY_MRI']['lines']:
        terms['dispatch_count'] = {'observed':'mri.VERIFY_MRI and rank0 packet samples; not whole-run totals'}
        if ref and log['rank0_verify_packet_histogram'] and ref['mri']['rank0_verify_packet_histogram']:
            terms['dispatch_count']['first_logged_rank0_packets'] = [int(next(iter(l['rank0_verify_packet_histogram']))) for l in (ref['mri'],log)]
    if log['TAG_MRI'] or log['VERIFY_MRI']['lines'] or log['PREFILL_TRACE'] or any(k.endswith('_TRACE') and v=='1' for k,v in flags.items()):
        terms['tracing_overhead'] = 'instrumented session; stamps/trace cost not isolated from code, cache state or width'
    if log['TAG_MRI']:
        terms['waves/SIMD'] = 'not measured: TAG time alone cannot distinguish occupancy and traffic'
        terms['HBM_bytes'] = 'raw M1 model only; TAG kernel times include instrumentation'
    if log['arena']:
        granted = {str(a['rank']):a['M'] for a in log['arena'] if a['rejected']=='none'}
        terms['HBM_bytes'] = {'capacity_not_traffic':'margin=cap-used-extra-reserve', 'rank_grants':granted,
                              'common_M':min(granted.values()) if len(granted)==3 else None,
                              'observed_wide_rows':sum(x['M'] for x in log['PREFILL_TRACE'] if x['kind']=='wide')}
    if wrong:
        terms['sha_reduction_order'] = {'parity_violations':sorted(wrong), 'root_cause':'unidentified; order change not implied'}
    for err in errors:
        if 'missing dispatch:' in err:
            name = err.split('missing dispatch:')[-1].strip()
            terms['unwired_dispatch'] = {'required':name,'observed_in_emissions':sum(v for e in log['VERIFY_MRI']['emitted'] for k,v in e.items() if name in k)}
            terms['BAR0_bytes'] = 'intended wire savings not demonstrated; do not credit'
    if 'GPU completion failed' in errors:
        observations.extend(d['text'] for d in log['diagnostics'] if 'wait snapshot' in d['text'] or 'completion failed GPU' in d['text'])
        terms['dispatch_count'] = 'queue did not drain; no timing inference from a failed completion'
    if mode=='ep3_w37':
        terms['BAR0_bytes'] = 'EP3 changes dispatch path; bytes not identified from span times'
        observations.append({'verify_span_ms_medians':{m:v['stats']['verify_span_ms']['median'] for m,v in log['VERIFY_MRI']['by_M'].items() if 'verify_span_ms' in v['stats']}})
    if not comparisons and not accounting:
        observations.append('no comparable decode endpoint; no speed credit')
    if 'kld' in mode:
        terms['E_accepted'] = 'N=1, N-1=0 subsequent steps; no steady-state estimate'
        observations.append('single-token KLD evaluation, not sustained decode')
    if mode.startswith('raw_m1'):
        terms['E_accepted'] = {'speculation':False,'identity':'R=1000*N/((N-1)*ms_per_step); no drafts',
            'ms_per_step':{k:x['time_ms']/(x['tokens']-1) for k,x in accounting.items() if x['tokens']>1}}
    recorded = run['recorded_verdict']
    fail = bool(errors or wrong or (recorded is not None and recorded!='PASS'))
    run.update(verdict_silicon='FAIL' if fail else 'PASS', mismatches=sorted(wrong),
               verdict_basis='summary + consistency checks' if recorded else 'inferred execution; not a lossless certificate' + ('; paired parity required' if mode in ('coprune_turbo','w29a_hotswap_ab') else ''))
    losses = sorted({x['case']+':'+x['endpoint'] for x in comparisons if x['gain_pct']<0})
    gains = sorted({x['case']+':'+x['endpoint'] for x in comparisons if x['gain_pct']>0})
    outcome = 'GATE_FAILURE' if fail else 'MIXED' if gains and losses else 'REGRESSION' if losses else 'FASTER' if gains else 'ANCHOR_OR_UNPAIRED'
    run['equation_attribution'] = dict(outcome=outcome,terms=terms, accounting=accounting,comparisons=comparisons,
        observations=observations,unidentified_terms=sorted(TERMS.keys()-terms.keys()),gains=gains,regressions=losses)
    rule = None
    if fail or losses:
        requires = ['successful_execution','reference_token_count_and_hash_match','matched_clean_AB_no_regression']
        if 'required' in terms.get('unwired_dispatch',{}):
            requires.append('dispatch_count>0:'+terms['unwired_dispatch']['required'])
        if log['arena']:
            requires.append('all_ranks_admit_requested_M')
        if run['arms']:
            requires.append('all_slots_equal_single_slot')
        if 'GPU completion failed' in errors:
            requires.append('safe_queue_completion')
        rule = dict(action='DENY_PROMOTION',match={'config_sha256':digest(configuration(run)), 'mode':mode},
                    deny_endpoints=['*'] if fail else losses, reasons=errors+['parity:'+k for k in sorted(wrong)]+losses,
                    requires_new_evidence=requires)
    run['negative_evidence_rule'] = rule


def physics(ar, index):
    """Replay the formal model's cold, no-L2-reuse branch from the supplied specs.

    Use the newer workstation link, not the formal source's Gen3 fallback. No
    import of the archived program (its Model reads out-of-scope live inputs).
    """
    root = ar.root/'math_engine'
    hw = json.loads(ar.read(root/'specs/hw/3x_mi50_gfx906.json'))
    model = json.loads(ar.read(root/'specs/models/ds41_giga_fitq_tp3.json'))
    tree = ast.parse(ar.read(root/'engine/formal_mi50_model.py'))
    priors = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            target = node.targets[0]
            names = ('EMPTY_NS','GAP_US','RATIOS','SEED_ROW_MS','INDEX_ROW_MS','DRAFT_EXPOSURE',
                     'RAW_WAVES','GROUP_WAVES')
            if isinstance(target, ast.Name) and target.id in names:
                priors[target.id] = ast.literal_eval(node.value)
            elif isinstance(target, ast.Tuple):
                labels = [ast.unparse(element) for element in target.elts]
                if labels and all(label in names for label in labels):
                    values = ast.literal_eval(node.value)
                    priors.update(zip(labels, values))
    priors['RATIOS'] = list(priors['RATIOS'])
    # The frozen engine exposes launch-gap and empty-WG priors either as
    # module constants or through the sealed hardware launch_overhead block.
    if 'GAP_US' not in priors:
        priors['GAP_US'] = hw['launch_overhead']['aql_launch_us']
    if 'EMPTY_NS' not in priors:
        priors['EMPTY_NS'] = hw['launch_overhead']['empty_wg_launch_ns']
    arch, bank = model['architecture'], model['prune_summary']
    experts = bank['kept_experts_per_layer']
    tp, cap = model['serving_config']['tp'], model['serving_config']['ctx']
    layers, k = arch['n_layer'],arch['n_expert_used']
    if not (tp==hw['topology']['tp']==len(hw['gpus'])==3 and len(experts)==layers and sum(experts)==bank['kept_total_experts']):
        raise ValueError('incompatible TP or expert census')
    eb = bank['avg_bytes_per_routed_expert_full']
    ops = 2*sum(t['count']*t['rows']*t['cols'] for t in model['patterns'] if not t['drafter'] and t['format']=='VJ_FMT_FITQ_T3')/sum(experts)
    stream = min(g['bw_hbm_gbs'] for g in hw['gpus'])
    valu = min(g['n_cu']*64*g['sclk_ghz']*2/1000 for g in hw['gpus'])
    simd = hw['isa_constants']['simd_per_cu']
    link = hw['pcie_bar0']['unidirectional_gbs']
    payload = 2*layers*arch['d_model']*2*(tp-1)
    def unique(m):
        return sum(e*(1-(1-k/e)**m) for e in experts)
    def roof(m, waves, root_rows=0):
        traffic = (unique(m)-unique(root_rows))*eb/tp
        return max(traffic/(stream*waves/(waves+8)*1e6),traffic/(2*stream*1e6),
                   (m-root_rows)*layers*k*ops/(tp*valu*1e9))
    base, raw = index[SPEC], index[RAW]
    if any(r['verdict_silicon']!='PASS' for r in (base,raw)):
        raise ValueError('invalid calibration anchor')
    rw,gw = priors['RAW_WAVES'], priors['GROUP_WAVES']
    spec = dict(hardware=hw['spec_id'],model=model['spec_id'],priors=priors,stream_GBs=stream,simd_per_CU=simd,
                VALU_TOPs=valu,ops_per_expert=ops,expert_bytes=eb,incremental_BAR0_bytes_per_row=payload,
                BAR0_GBs=link, alternative_priors_not_used=hw['launch_overhead'],
                assumptions=['Formal cold routed roof: no L2 hits, one read per expected distinct expert, full VALU efficiency.',
                             'Use formal calibrated gap/empty tax and effective waves, not spec launch costs or empirical occupancy table.',
                             'Use hardware Gen4 one-direction BAR0 instead of older formal Gen3 x8. No additional fixed startup per extra row.',
                             'Measured endpoint denominators; individual buckets are scenarios, not counters. No summing across scenarios.'],
                active_bytes_spec=model['active_bytes_per_step'],
                modeled_routed_bytes_per_rank={str(m):unique(m)*eb/tp for m in (1,12,128)})
    scenarios = []
    def add(endpoint, lever, total, bucket, after, derivation, evidence):
        if not (0 <= after < bucket < total):
            raise ValueError(f'infeasible budget {endpoint} {lever}: {total}, {bucket}, {after}')
        scenarios.append(dict(endpoint=endpoint, lever=lever, measured_ms=total, bucket_ms=bucket, after_ms=after,
                              fraction=bucket/total, ceiling_x=total/(total-bucket), scenario_x=total/(total-bucket+after),
                              equation=derivation, inputs=evidence))
    raw_case = raw['cases']['Prose64_warm']
    step = raw_case['decode_ms']/(raw_case['completion_tokens']-1)
    add('raw_m1_step','routed occupancy',step,roof(1,rw),roof(1,rw+simd),
        'roof(1,w) -> roof(1,w+SIMDs); effective +1 wave/SIMD, no extra spills',{'waves_CU':rw,'anchor':RAW})
    tagrun = index.get('s3_lanes_w36/live_raw_m1_h128_w38')
    if tagrun and tagrun['mri']['TAG_MRI']:
        tags = tagrun['mri']['TAG_MRI']
        calls = median(sum(v['calls'] for v in x['kernels'].values()) for x in tags)
        spec['TAG_diagnostic_only'] = dict(source=tagrun['run_id'], calls=calls, total_ms=median(x['total'] for x in tags),
            stamp_prior_ms=calls*priors['GAP_US']/1000,
            kernel_medians_ms={k:median(x['kernels'][k]['ms'] for x in tags) for k in sorted(set.intersection(*(set(x['kernels']) for x in tags)))})
    for w in WORK:
        row = base['cases'][w+'_warm']
        c = row['cascade']
        hist = {int(depth):v for depth,v in c.get('k_hist',{}).items()}
        if sum(hist.values()) != c['neural']:
            raise ValueError('inconsistent neural histogram')
        total = row['decode_ms']
        requested = sum(d*n for d,n in hist.items())
        if requested:
            draft = requested*priors['DRAFT_EXPOSURE']*c['smart_ms']['draft']
            add(w+'_warm','draft critical path',total,draft,draft/2,'sum(k*n_k)*draft_ms*exposure; halve exposed cost, unchanged acceptance',
                dict(requested=requested,draft_ms=c['smart_ms']['draft']))
        # Suffix rows use the same M=K+1 grouping as neural verifies.
        if c['suffix_only']:
            q,r = divmod(c['suffix_tokens'],c['suffix_only'])
            if r:
                raise ValueError('mixed suffix depths')
            hist[q] = hist.get(q,0)+c['suffix_only']
        def routed(waves):
            return sum(n*roof(d+1,waves,1) for d,n in hist.items())
        add(w+'_warm','grouped routed occupancy',total,routed(gw),routed(gw+simd),
            'sum n_k*roof(k+1,w,root_rows=1); +1 effective wave/SIMD, same grid and hashes',dict(depth_histogram={str(d):n for d,n in hist.items()},waves_CU=gw))
        wire = (requested+c['suffix_tokens'])*payload/(link*1e6)
        add(w+'_warm','hide incremental BAR0',total,wire,wire/2,'overlap half the extra row wire time; preserve byte values and ordering',
            dict(extra_rows=requested+c['suffix_tokens']))
    warm = base['cases']['Code64_warm']
    add('warm_ttft_ms','prefix restore',warm['prefill_ms'],warm['restore_ms'],warm['restore_ms']/2,
        'halve measured restore; replay, residual and exact-hit state unchanged',dict(case='Code64_warm',anchor=SPEC))
    pre = base['cases']['Prefill3200w_cold']
    n,t = pre['prompt_tokens'],pre['prefill_ms']
    m = base['mri']['seed_capacity']
    s,d = (base['cases'][key]['cascade']['max_logged_verify_packets_rank0'] for key in ('Prose64_clean','Repeat128_warm'))
    rows = n-1
    indexed = rows-arch['index_topk']//m*m if rows>arch['index_topk'] else 0
    for name,bucket,eq in [('index path',indexed*priors['INDEX_ROW_MS'],'indexed*INDEX_ROW_MS'),
                           ('seed path',rows*priors['SEED_ROW_MS'],'(N-1)*SEED_ROW_MS'),
                           ('seed launch gap',rows/m*(s-d)*priors['GAP_US']/1000,'(N-1)/M*(seed_packets-suffix_packets)*gap_us/1000; packet proxy')]:
        add('prefill3200',name,t,bucket,bucket/2,eq+'; halve this term',dict(N=n,M=m,indexed=indexed,seed_packets=s,suffix_packets=d))
    full,tail = divmod(rows,m)
    def batch_cost(w):
        return full*roof(m,w,1)+(roof(tail,w,1) if tail else 0)
    add('prefill3200','grouped routed occupancy',t,batch_cost(gw),batch_cost(gw+simd),
        'full*roof(M,w,1)+tail_batch_roof; +1 effective wave/SIMD',dict(full=full,M=m,tail=tail,waves_CU=gw))
    empty = sum(ceil(cap/r)-pos//r for pos in range(n-indexed,n) for r in priors['RATIOS'])
    tax = empty*priors['EMPTY_NS']/1e6
    spec['legacy_grid_counterfactual'] = dict(not_an_open_lever=True,empty_wg_count=empty,added_ms=tax,
        first_visible=n-indexed,last_visible=n-1,capacity=cap, predicted_legacy_tok_s=1000*n/(t+tax),
        warning='Conditional full-capacity grid only; no matched pre-C session here.')
    return spec, sorted(scenarios,key=lambda x:(-x['scenario_x'],x['endpoint'],x['lever']))


def certificate(r):
    """Archive an inseparable recipe, not a list of independent recommendations."""
    return {k:r[k] for k in ('run_id','flags','build','measured_tok_s')} | {
        'case_gate':{k:v.get('sha_status','NOREF') for k,v in r['cases'].items()},
        'identity':digest(configuration(r))}


def component_audit(index, decisions):
    """Necessary-condition check for *individual* credit, not a causal fit."""
    flags, kernels = defaultdict(list), defaultdict(list)
    for rid,r in index.items():
        d = decisions[rid]
        ref = index.get(d['baseline_id'])
        changes = d['changed_flags']
        for key in sorted(r['flags'].keys() | changes.keys()):
            value = changes[key]['to'] if key in changes else r['flags'][key]
            if key not in changes:
                code = 'CONSTANT'
            elif r['verdict_silicon']!='PASS':
                code = 'FAILED'
            elif len(changes)>1:
                code = 'BUNDLED'
            elif not ref or not r['build'].get('binary_sha256') or ref['build'] != r['build']:
                code = 'BUILD'
            elif r['equation_attribution']['regressions']:
                code = 'REGRESSED'
            else:
                code = 'NO_REPLICATION'
            flags[key].append([rid,value,code])
        for key in d['observed_or_required_kernels']:
            code = 'PROFILE_ONLY'
            if key == r['equation_attribution']['terms'].get('unwired_dispatch',{}).get('required'):
                code = 'UNWIRED'
            elif any(key in row.get('swapped',[]) for row in r['cases'].values()):
                code = 'BUNDLED'
            kernels[key].append([rid,code])
    return dict(flags=flags, kernels=kernels, layout='flag: [run_id,value,reason]; kernel: [run_id,reason]. See decisions for joint witness.',
        interpretation='Disproof of eligibility for independent promotion, not disproof of intrinsic speed. A constant column has no paired contrast. For a joint change y=a+b, (a+c,b-c) gives the same y for every c, so individual signs are not determined.',
        reasons={'CONSTANT':'No change against local anchor, delta x = 0.',
                 'BUNDLED':'More than one change; one timing delta does not identify their separate contributions.',
                 'FAILED':'Execution, dispatch or output gate false for this recipe.',
                 'BUILD':'Same-build control absent or different: inseparable build effect.',
                 'REGRESSED':'A signed gain < 0 refutes uniform improvement.',
                 'UNWIRED':'Required dispatch not demonstrated.',
                 'PROFILE_ONLY':'Observed cost t does not determine new cost t_next or even sign(t-t_next).',
                 'NO_REPLICATION':'No repeated clean isolated trial.'})


def select_bundle(candidates, base):
    """Maximin on a fixed common panel, retaining all original flags as a unit."""
    scores = {}
    for r in candidates:
        ratios = {}
        for work in WORK:
            for arm in ('clean','warm'):
                case = work+'_'+arm
                a,b = r['cases'].get(case,{}),base['cases'][case]
                if a.get('ok') and a.get('sha_status')=='MATCH' and paired(a,b):
                    ratios[case] = a['tok_s']/b['tok_s']
                    if arm=='warm':
                        ratios[case+':ttft'] = b['prefill_ms']/a['prefill_ms']
        if len(ratios)==9:
            scores[r['run_id']] = dict(ratios=ratios,score=min(ratios.values()))
    winner = max(scores,key=lambda rid:scores[rid]['score']) if scores else None
    return dict(selected=winner,scores=scores,proof='argmax over passing summary bundles with six matching hashes of min(R/R_ref, TTFT_ref/TTFT) on all nine common endpoints. No slicing or merging. Long prefill and raw outside this panel.')


def synthesize(ar, runs, ledger):
    index = {x['run_id']:x for x in runs}
    spec, levers = physics(ar,index)
    rules = {x['run_id']:x['negative_evidence_rule'] for x in runs if x['negative_evidence_rule']}
    decisions, wins = {}, []
    for r in runs:
        rid = r['run_id']
        e = r['equation_attribution']
        comps = e['comparisons']
        decision = 'UNPROVEN'
        reason = 'No independent matched clean counterfactual for this component; delta not identifiable.'
        if r['verdict_silicon']!='PASS':
            decision = 'REJECT_FAILED_BUNDLE'
            reason = '; '.join(r['errors'] + ['parity failed: '+k for k in r['mismatches']]) or 'failed summary gate'
        elif rid in (SPEC,RAW):
            decision = 'REFERENCE_ONLY'
            reason = 'Frozen comparator; no component ablation. NOREF rows are observations, not parity certificates.'
        elif e['regressions']:
            loss = min(comps,key=lambda x:x['gain_pct'])
            decision = 'REJECT_UNIVERSAL_GAIN'
            reason = f"{loss['case']} {loss['endpoint']} signed gain {loss['gain_pct']:.6f}% < 0; observed counterexample, not an isolated kernel effect."
        elif r['mode']=='w29a_hotswap_ab' and len(comps)==6 and all(x['parity'] and x['gain_pct']>0 and x.get('work_ratio')==1 for x in comps):
            decision = 'HISTORICAL_BUNDLE_WIN'
            reason = 'Six same-process comparisons: equal hashes, lengths and emitted tokens/step; all cost ratios < 1. No cross-build transfer.'
            wins.append(dict(run_id=rid, scope='historical A/B/A only', proof=reason, comparisons=comps,
                             inseparable_overlay=r['cases']['w29_all_Prose64']['swapped']))
        if r['recorded_verdict']=='PASS' and r['baseline_id']==SPEC and r['verdict_silicon']=='PASS':
            for w in WORK:
                pair = [x for x in comps if x['endpoint']=='decode' and x['case'] in (w+'_clean',w+'_warm')]
                if len(pair)==2 and all(x['parity'] and x['gain_pct']>0 and r['cases'][x['case']].get('sha_status')=='MATCH' for x in pair):
                    wins.append(dict(run_id=rid,scope=w+' only, single observations; binary confounded',comparisons=pair,
                                     proof='R1/R0=work_ratio/cost_ratio>1 in both clean and warm; not sufficient for general promotion.'))
        delta = r['flags_diff_vs_baseline']
        kernels = set()
        for row in r['mri']['VERIFY_MRI']['emitted']:
            kernels.update(k for k in row if k.startswith('vj_'))
        for row in r['mri']['TAG_MRI']+r['mri']['VERIFY_MRI']['gpu']:
            kernels.update(row['kernels'])
        for row in r['cases'].values():
            kernels.update(row.get('swapped',[]))
        if 'required' in e['terms'].get('unwired_dispatch',{}):
            kernels.add(e['terms']['unwired_dispatch']['required'])
        decisions[rid] = dict(decision=decision,proof_or_counterexample=reason,baseline_id=r['baseline_id'],
                              changed_flags=delta,observed_or_required_kernels=sorted(kernels),
                              proof_path=f"runs[run_id={rid}].equation_attribution")
    # Global objective: same candidate must satisfy every benchmark gate.
    candidates = [r for r in runs if r['recorded_verdict']=='PASS' and r['baseline_id']==SPEC and r['verdict_silicon']=='PASS']
    checks = {}
    for r in candidates:
        checks[r['run_id']] = dict(missing=[k for k,v in r['measured_tok_s'].items() if v is None and k!='raw_m1'],
            regressions=r['equation_attribution']['regressions'],non_match=[k for k,v in r['cases'].items() if v.get('sha_status')!='MATCH'])
    for rank,lever in enumerate(sorted(levers,key=lambda x:-x['ceiling_x']),1):
        lever['ceiling_rank'] = rank
    return dict(schema_version=1,objective='No loss on any clean/warm decode, warm prefill latency or 3200w cold prefill; require matched outputs, real dispatch, no tracing, isolated causal evidence. Raw is separate.',
        matched_panel=select_bundle(candidates,index[SPEC]), component_audit=component_audit(index,decisions),
        conclusion='No certified global optimum. Freeze mode-specific comparators; no independently proven portable delta.',
        reference_recipes={'spec':certificate(index[SPEC]),'raw':certificate(index[RAW])},
        included_optimization_deltas=[],joint_checks=checks, historical_wins=wins,decisions=decisions,
        rule_scope='Match config_sha256 over flags, recorded build, arm commands/settings and overlay switches, independent of mode label. Require fresh evidence for different configurations; absence of a deny is not permission.',
        component_rule='Each flag and kernel inherits only its run-level decision. No independent proof/disproof from a composite switch. Reference flags are reproduction metadata, not credited gains.',
        negative_evidence_rules=rules,ledger_constraints=[x['negative_evidence_rule'] for x in ledger],
        model=spec,open_levers=levers, ranking='Descending conditional Amdahl scenario_x=T/(T-B+B_new); ceiling_x=T/(T-B). Different endpoints, not additive or guaranteed.',
        promotion_gates=['match target hashes and lengths for every case and slot','verify emitted kernel and actual grid, clocks and build identities',
                         'repeat interleaved clean A/B/A; collect instrumented MRI separately','check arena on every rank; packets plus barriers <2048 per chunk, ordered TP completion'])


def compile_archive(root=ROOT, ledger_path=LEDGER):
    ar = Archive(root)
    runs = [ingest(ar,d) for d in ar.discover()]
    extra = global_raw(ar)
    if extra:
        runs.append(extra)
    runs.sort(key=lambda x:x['run_id'])
    index = {x['run_id']:x for x in runs}
    modes = {x['mode']:x for x in runs}
    for r in runs:
        translate(r,index,modes)
    present = ledger_path.is_file()
    ledger = ledger_entries(ar.read(ledger_path)) if present else []
    blueprint = synthesize(ar,runs,ledger)
    index[SPEC]['equation_attribution']['observations'].append({
        'legacy_grid_counterfactual':blueprint['model']['legacy_grid_counterfactual']})
    proofs = dict(schema_version=1, root=str(root), inputs_sha256=ar.files, ledger=dict(path=str(ledger_path),present=present,entries=ledger),
        conventions=['One record per directory plus unique W33 CLI block. Ordinal cascade join requires token closure. All arms retained.',
            'Metric sources name exact rows. Warm preferred, Code64_warm prefill_ms proxies TTFT; null = unavailable. Do not mix RPC, CLI and multislot throughput.',
            'Flag diff from explicit control or local anchor. Static runner values are declarations, not runtime proof. Missing key means not listed.',
            'Any negative signed gain is a scoped block on claiming improvement, not evidence of statistical significance. Positive latency gain means lower latency.',
            'Terms not identifiable are not zero. SHA means output digest, not a token-level oracle. Stamped rows include overhead.',
            'Configuration fingerprint = SHA256 of encoded(configuration(run)); rules gate promotion, not execution.'],
        equations=TERMS,runs=runs)
    blueprint['proofs_sha256'] = digest(proofs)
    return proofs,blueprint


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out-dir', type=Path, default=OUT,
                     help='directory for retrospective_proofs.json and OPTIMAL_BUILD_BLUEPRINT.json (default: ../catalogs/)')
    args = cli.parse_args(argv)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    proofs,bp = compile_archive()
    for name,obj in [('retrospective_proofs.json',proofs),('OPTIMAL_BUILD_BLUEPRINT.json',bp)]:
        path = out_dir/name
        if path.is_symlink():
            raise ValueError('refusing output symlink')
        path.write_text(encoded(obj), encoding='utf-8')
    print(len(proofs['runs']), 'runs',dict(Counter(x['verdict_silicon'] for x in proofs['runs'])),
          len(bp['negative_evidence_rules']),'negative rules; ledger present:', proofs['ledger']['present'])
    print('proofs SHA256:',bp['proofs_sha256'])


if __name__=='__main__':
    main()
