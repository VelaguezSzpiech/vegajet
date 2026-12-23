#!/usr/bin/env python3
"""CPU replay by default design; live requires an explicit owner guard and pre-gated base."""
import argparse
import collections
from decimal import Decimal as D
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess as sp
import sys
import time

from vj_paths import REPO, WORK, MODELS
CASES = {
    'prose_64': ('Prose64', 64, 'Explain step by step how to find the eigenvalues and eigenvectors of a 3x3 real symmetric matrix, including the characteristic polynomial and orthogonality.'),
    'code_64': ('Code64', 64, '```python\nclass LRUCache:\n    def __init__(self, capacity: int):\n        self.capacity = capacity\n        self.cache = {}\n\n    def get(self, key: int) -> int:\n'),
    'repeat_long_128': ('Repeat LONG128', 128, ('alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu ' * 6).strip()),
}
PHASES = 'gpu_wait_ms gather_ms submit_ms expansion_ms readback+undo_ms preflight_ms upload_ms'.split()
MARKERS = ('[ds41-verify-mri]', '[vj-dspark-mri]', 'dspark_prof:')


def require(ok, why):
    if not ok:
        raise ValueError(why)


def fields(line):
    return dict(re.findall(r'([\w+]+)=([^\s]+)', line.split(' | ')[0]))


def records(root):
    replies = [json.loads(x) for x in (root/'rpc_results.jsonl').read_text().splitlines()]
    require(all(x['ok'] for x in replies), 'failed RPC in input')
    evals = [x for x in replies if 'decode_ms' in x]
    lines = (root/'server.log').read_text().splitlines()
    starts = [i for i, x in enumerate(lines) if 'spec_cascade: zero-tax match mode' in x]
    require(len(starts) == len(evals) > 0, 'cascade start/RPC mismatch')
    require(not any(m in x for x in lines[:starts[0]] for m in MARKERS), 'unassigned records')
    raw, rows = [], {}
    for r, start, end in zip(evals, starts, starts[1:]+[len(lines)]):
        tag = r['_tag']
        require(tag not in rows, 'duplicate tag')
        block = lines[start:end]
        summary, = [fields(x) for x in block if 'spec_cascade: steps=' in x]
        steps = int(summary['steps'])
        gov = next((fields(x)['draft_ms'] for x in block if 'depth_gov: raw_steps=' in x and 'draft_ms=' in x), None)
        mirrored = collections.defaultdict(collections.deque)
        for key in ('mri_lines', 'spec_lines'):
            for i, line in enumerate(r.get(key, [])):
                if any(m in line for m in MARKERS):
                    mirrored[line].append([key, i])
        events = []
        for lineno, line in enumerate(block, start+1):
            kind = next((m for m in MARKERS if m in line), None)
            if kind:
                events.append(dict(tag=tag, server_line=lineno, kind=kind, raw=line,
                                   rpc=mirrored[line].popleft() if mirrored[line] else None,
                                   fields=fields(line)))
        require(not any(mirrored.values()), f'{tag}: RPC records not found in server block')
        raw.extend(events)
        timings = [x['fields'] for x in events if x['kind']==MARKERS[0] and 'gpu_wait_ms' in x['fields']]
        require(len(timings)==steps or (not timings and tag.endswith('_clean')), f'{tag}: incomplete verify coverage')
        totals = {k:sum(D(x[k]) for x in timings) for k in PHASES} if timings else {}
        prof = [x['fields'] for x in events if x['kind']==MARKERS[2]]
        samples = [x['fields']['total'].removesuffix('ms') for x in events if x['kind']==MARKERS[1]]
        draft = sum(D(x['total']) for x in prof) if prof else (D(0) if not int(summary['neural']) else None)
        decode = D(str(r['decode_ms']))
        remainder = decode-sum(totals.values()) if timings else None
        host = remainder-draft if remainder is not None and draft is not None else None
        rows[tag] = dict(rpc=r, summary=summary, steps=steps, decode=decode, totals=totals,
                         gov=gov, samples=samples, draft=draft, remainder=remainder, host=host,
                         counts=[sum(x['kind']==m for x in events) for m in MARKERS],
                         mirrors=sum(x['rpc'] is not None for x in events))
    return rows, raw


def fmt(v, places=6):
    return 'N/A' if v is None else f'{v:.{places}f}'


def table(out, header, data):
    out.extend(['', header, '|'.join(['---']*(header.count('|')+1))])
    out.extend(' | '.join(map(str, row)) for row in data)
    out.append('')


def sensors(root, out):
    def value(x):
        return x.get('value','N/A') if isinstance(x,dict) else x
    data = []
    files = [root/'amd-smi-pre.json', *sorted(root.glob('amd-smi-step*.json')), root/'amd-smi-post.json']
    for file in files:
        for gpu in json.loads(file.read_text()):
            clocks = ', '.join(f"{k}={value(v['clk'])}" for k,v in gpu['clock'].items() if value(v['clk'])!='N/A')
            data.append([file.stem[8:], gpu['gpu'], *(value(gpu['temperature'][k]) for k in ('edge','hotspot','mem')),
                         clocks or 'N/A', value(gpu['power']['socket_power'])])
    out.append('## Sensor snapshots (not in-flight peaks)')
    table(out, 'Sample | GPU | edge °C | hotspot °C | mem °C | reported clocks MHz | socket W', data)
    out.append('Unlisted clocks unavailable. Pre/post cannot assign clocks or power to a workload. RPC max_tmem_c is the higher boundary reading, not continuous sampling.')


def board(root, dest):
    rows, raw = records(root)
    pairs, detail, coverage, swaps, gaps = [], [], [], [], []
    hashes = {}
    for tag, row in rows.items():
        s, r, n = row['summary'], row['rpc'], row['steps']
        name, mode = tag.rsplit('_',1)
        case = name.split('.')[-1]
        hashes.setdefault(case, set()).add(r['output_sha256'])
        avg = lambda v: fmt(v/n if v is not None else None)
        detail.append([tag, avg(row['decode']), *(avg(row['totals'].get(k)) for k in PHASES),
                       avg(row['draft']), avg(row['remainder']), avg(row['host'])])
        coverage.append([tag, *row['counts'], row['mirrors'], s['neural'], s['suffix_only'], ', '.join(row['samples']) or '—', row['gov'] or '—'])
        if r.get('swapped'):
            swaps.append([tag, ', '.join(r['swapped']), fmt(D(str(r['_wall_s']))*1000), r['wall_ms']])
        if mode=='clean':
            require(name+'_mri' in rows, 'unpaired clean')
            continue
        c = rows[name+'_clean']
        cr = c['rpc']
        require(r['completion_tokens']==cr['completion_tokens'], 'token counts differ')
        delta = row['decode']/n-c['decode']/c['steps']
        if row['totals'] and c['totals']:
            diff = {k:row['totals'][k]/n-c['totals'][k]/c['steps'] for k in PHASES}
            diff['outside verify'] = delta-sum(diff.values())
            gaps.append((delta, [name, *(f'{k}: {v:+.6f}' for k,v in sorted(diff.items(), key=lambda item:-item[1]))]))
        def both(fn):
            return ' / '.join(str(fn(x)) for x in (row,c))
        def accept(x):
            a = x['summary']
            return f"{a['accepted']}/{a['verified']}" + ('='+fmt(D(a['accepted'])/D(a['verified'])) if int(a['verified']) else '')
        pairs.append((delta, [name.replace(case, CASES[case][0]), fmt(delta), both(lambda x:x['steps']), both(accept),
                              both(lambda x:fmt(D(x['rpc']['completion_tokens'])/x['steps'])), r['tok_s'], cr['tok_s'],
                              both(lambda x:x['rpc']['max_tmem_c']), 'match' if r['output_sha256']==cr['output_sha256'] else 'MISMATCH']))
    out = [f'# Hot VRAM MRI — {root.name}', '', '## Ranked by wasted ms/step (paired decode gap)',
           '', 'Wasted = MRI decode_ms/steps − clean decode_ms/steps. This observed gap includes warm-up, cache and governor changes; it is not guaranteed recoverable. Pairs are MRI / clean. Decode tok/s excludes prefill.']
    table(out, 'Workload | wasted ms/step | steps | mean_accept (accepted/verified) | E tok/step | actual MRI tok/s | clean tok/s | max_tmem_c | output SHA', [x for _,x in sorted(pairs,reverse=True)])
    if any(x['totals'] for t,x in rows.items() if t.endswith('_clean')):
        out.append('**Clean is nominal only:** verify MRI records are present even without RPC capture. Do not treat this as an instrumentation-free baseline.')
    if gaps:
        out.append('\n### Contributions to the paired gap, largest first (ms/step)')
        table(out,'Workload | '+' | '.join(str(i) for i in range(1,9)),[x for _,x in sorted(gaps,reverse=True)])
    out.append('\n## Decode accounting — ms per cascade step')
    table(out, 'RPC | decode | verify gpu_wait | Engram gather | submit | expansion | readback+undo | preflight | upload | DSpark | outside verify | host residual', detail)
    out += ['Outside verify = decode minus all seven logged verify phases. Host residual subtracts dspark_prof total as well; this accounting remainder is not a CPU timer. N/A means unidentifiable, not zero. Suffix-only runs have no neural draft. E = completions / all cascade steps, including K=0, not 1 + mean_accept.', '', '## Record coverage']
    table(out, 'RPC | verify lines | DSpark MRI | dspark_prof | RPC mirrors | neural | suffix | stamped DSpark ms | gov draft_ms', coverage)
    out.append(f"{len(raw)} server records; RPC mirrors counted once. Stamped DSpark totals are individual rank/submission samples, not all-step averages. Governor draft_ms is a cost estimate, not a measured total. See `{dest.stem}.jsonl` for every line, including rank, packet and kernel detail.")
    if swaps:
        comparisons = []
        for case in hashes:
            speeds = [D(str(rows[f'{arm}.{case}_clean']['rpc']['tok_s'])) for arm in ('base','cand','restore')]
            comparisons.append([case,*speeds,fmt(200*speeds[1]/(speeds[0]+speeds[2])-100,3)])
        table(out,'Clean tok/s | base | candidate | restore | candidate vs mean base %',comparisons)
        table(out,'Transition eval | swapped | full RPC ms | generation wall ms',swaps)
        out.append('No isolated swap latency in this protocol. Cross-phase SHA parity: '+', '.join(k+(' match' if len(v)==1 else ' MISMATCH') for k,v in hashes.items()))
    sensors(root,out)
    dest.with_suffix('.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in raw))
    dest.write_text('\n'.join(out)+'\n')
    print(dest.read_text(),end='')
    return rows, raw


def manifest(directory):
    entries = {}
    for line in (directory/'SHA256SUMS').read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        sha, size, name = line.split()
        require(name==Path(name).name and name not in entries, 'invalid manifest name')
        entries[name] = sha, int(size)
    files = {f.name for f in directory.glob('*.hsaco')}
    require(files and files <= entries.keys(), 'incomplete manifest')
    for name in files:
        data = (directory/name).read_bytes()
        require(entries[name]==(hashlib.sha256(data).hexdigest(),len(data)), f'bad manifest: {name}')
    return {k:entries[k] for k in files}


def transitions(a):
    base = manifest(a.base)
    if not a.swap_one and not a.hsaco_dir:
        return [('base', {})]
    if a.swap_one:
        module, path = a.swap_one
        name = module.removesuffix('.hsaco')+'.hsaco'
        path = Path(path).resolve(strict=True)
        require(name in base and path.suffix=='.hsaco', 'unknown module or bad candidate')
        require(manifest(path.parent)[path.name]!=base[name], 'unchanged candidate')
        changed = [path, a.base/name]
        cand, restore = [dict(swap_one=dict(module=name,path=str(p))) for p in changed]
    else:
        other = manifest(a.hsaco_dir)
        require(base.keys()==other.keys(), 'different module sets')
        diff = sorted(k for k in base if base[k]!=other[k])
        require(diff, 'unchanged candidate')
        changed = [directory/k for directory in (a.hsaco_dir,a.base) for k in diff]
        cand, restore = [dict(hsaco_dir=str(p)) for p in (a.hsaco_dir,a.base)]
    sp.run([sys.executable, '-B', REPO/'tools/vj_strict_gate.py', '--gate-bin-dir', a.binary.parent, *changed], check=True)
    return [('base',{}), ('cand',cand), ('restore',restore)]


def plan(arms, workloads):
    for arm, transition in arms:
        for case in workloads:
            _, n, text = CASES[case]
            for mode in ('mri','clean'):
                request = dict(cmd='eval',prompt=text,n=n,raw_prompt=True,sweep=1,mri=mode=='mri',**transition)
                if request['mri']:
                    # Server scopes VJ_SPEC_PROF to this request. Keep the same policy for clean.
                    request['dspark_p_min'] = 0.20
                yield f'{arm}.{case}_{mode}', request
                transition = {}


def snapshot(label):
    result = sp.run(['amd-smi','metric','-t','-c','-p','--json'],capture_output=True,timeout=15,check=True)
    Path(f'amd-smi-{label}.json').write_bytes(result.stdout)
    cards = json.loads(result.stdout)
    require(len(cards)==3, 'expected three cards')
    for card in cards:
        t = card['temperature']['mem']['value']
        require(isinstance(t,(int,float)) and 0<t<(65 if label=='pre' else 75), 'missing/unsafe TMem')


def session(a, proc, arms):
    deadline = time.monotonic()+360
    while not Path('bench.sock').is_socket():
        require(proc.poll() is None and time.monotonic()<deadline, 'server failed to start')
        time.sleep(.2)
    with socket.socket(socket.AF_UNIX) as sock, Path('rpc_results.jsonl').open('x') as log:
        sock.settimeout(120)
        sock.connect('bench.sock')
        with sock.makefile('rb') as stream:
            def rpc(tag, request):
                start = time.monotonic()
                sock.sendall((json.dumps(request)+'\n').encode())
                reply = json.loads(stream.readline())
                reply.update(_tag=tag, _wall_s=time.monotonic()-start, _request=request)
                print(json.dumps(reply),file=log,flush=True)
                require(reply['ok'], f'{tag}: {reply.get("error")}')
                return reply
            try:
                info = rpc('ping',{'cmd':'ping'})
                require(info.get('loaded') and info.get('dspark_p_min_eval'), 'need loaded server with scoped profiler')
                for i,(tag,request) in enumerate(plan(arms,a.workloads)):
                    if i:
                        time.sleep(a.pause)
                    sp.run([a.guard,'eval',tag],check=True,timeout=20)
                    r = rpc(tag,request)
                    snapshot(f'step{i:02}-{tag}')
                    require(0<r['max_tmem_c']<75, 'unsafe RPC temperature')
                    require(r['completion_tokens']==request['n'], 'short generation')
                    require(bool(r['swapped'])==bool({'swap_one','hsaco_dir'} & request.keys()), 'unexpected swap result')
                    print(tag, r['tok_s'], r['swapped'],flush=True)
            finally:
                reply = rpc('shutdown',{'cmd':'shutdown'})
                require(reply.get('shutdown'), 'missing shutdown acknowledgement')


def live(a, out):
    require(a.pause>=0 and len(set(a.workloads))==len(a.workloads), 'invalid pause/workloads')
    a.base, a.guard, a.binary = (p.resolve(strict=True) for p in (a.base,a.guard,a.binary))
    if a.hsaco_dir:
        a.hsaco_dir = a.hsaco_dir.resolve(strict=True)
    if a.swap_one:
        a.swap_one[1] = str(Path(a.swap_one[1]).resolve(strict=True))
    out.mkdir(mode=0o700)
    os.chdir(out)  # short relative AF_UNIX name, even in a deeply nested workspace
    arms = transitions(a)
    env = {k:v for k,v in os.environ.items() if not any(x in k for x in ('MRI','FAST_PREFILL','DSPARK_Q2_EXPERTS','SPEC_PROF','DSPARK_FIXED_STATS'))}
    env.update(VJ_ALLOW_GPU='1', VEGAJET_VRAM_ARENA_GIB='30.2',
               VEGAJET_DSPARK_SHORTLIST=str(REPO/'tests/data/dspark_shortlist_32k.bin'),
               VJ_DS41_DSPARK='1', VEGAJET_DS41_VERIFY='12', VEGAJET_SPEC_CASCADE='1',
               VEGAJET_PREFIX_CACHE_DECODE='0', VJ_DS41_COMPACT_VERIFY_ARENA='1',
               VJ_DS41_TIGHT_ROUTER='1', VJ_HOTSWAP_ALLOW_DYNAMIC_M='1',
               VEGAJET_DSPARK_P_MIN='0.20', VJ_DS41_FAST_PREFILL='0')
    cmd = [a.binary,'bench',a.pack,'--tp','3','--ctx','4096','--arena-gib','30.2','--raw','-n','1',
           '--hsaco-dir',a.base,'--serve-socket','bench.sock','--idle-timeout','180']
    snapshot('pre')
    sp.run([a.guard,'preload'],check=True,timeout=20)
    with open('server.log','xb') as log:
        proc = sp.Popen(cmd,env=env,stdout=log,stderr=sp.STDOUT)
        try:
            session(a,proc,arms)
        finally:
            # Never force-kill a resident TP group. Escalate an unconfirmed drain to owner.
            if proc.poll() is None:
                try:
                    proc.wait(timeout=45)
                except sp.TimeoutExpired:
                    proc.terminate()
                    proc.wait(timeout=45)
            snapshot('post')
    require(proc.returncode==0, f'server exit {proc.returncode}')
    rows,_ = board(out,out/'MRI_BOARD.md')
    for case in a.workloads:
        require(len({x['rpc']['output_sha256'] for t,x in rows.items() if '.'+case+'_' in t})==1, f'{case}: output mismatch')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action',required=True)
    replay = sub.add_parser('parse',help='offline only')
    replay.add_argument('source',type=Path)
    replay.add_argument('--name', default='MRI_BOARD.md')
    run = sub.add_parser('live',help='owner only; one previously gated base, fresh guard required')
    run.add_argument('--out',required=True,help='new directory name under VJ_SWARM_ROOT/mri')
    run.add_argument('--guard',type=Path,required=True,help='owner admission executable: preload or eval TAG; fail closed')
    run.add_argument('--base',type=Path,required=True,help='immutable pre-gated base HSACO directory')
    run.add_argument('--binary',type=Path,default=REPO/'build-gpu/vegajet')
    run.add_argument('--pack',type=lambda x:Path(x).resolve(),default=MODELS/'v4.1-flash-1214-recipe-d')
    run.add_argument('--pause',type=float,default=3.5)
    run.add_argument('--workloads',nargs='+',choices=list(CASES),default=list(CASES))
    ab = run.add_mutually_exclusive_group()
    ab.add_argument('--swap-one',nargs=2,metavar=('MODULE','CANDIDATE'))
    ab.add_argument('--hsaco-dir',type=Path,help='complete candidate tree')
    a = parser.parse_args()
    name = a.name if a.action=='parse' else a.out
    require(re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*',name), 'use a simple output name')
    WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
    dest = WORK/name
    if a.action=='parse':
        require(dest.suffix=='.md' and not dest.is_symlink() and not dest.with_suffix('.jsonl').is_symlink(), 'invalid output')
        board(a.source,dest)
    else:
        live(a,dest)


if __name__=='__main__':
    main()
