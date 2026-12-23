#!/usr/bin/env python3
"""Iron Gate for kernel rewrites: source rules plus a card receipt.

Added after Neon's three v2 kernels passed every offline check and failed on a card (2026-12-22).
  source   refuses a buffer descriptor chosen per lane (one SRD per wave: the other lanes read wrong weights)
  receipt  refuses a rewrite without a matching one-card run: exact output, alternating order, faster, same binary
  engine   a one-card gain is not an engine gain: kernels that run beside a longer one save almost nothing
           (three kernels, 0.50 ms on one card, about 0.1-0.2 ms at full speed). Needs a base run before AND after.
  launch   refuses a full-speed run whose engine binary does not know a kernel it will load: the loader stops at
           start-up after the cards are reserved (raw_wob_mega_v2, 2026-12-22: symbol missing in hsaco_gates.txt)
"""
import argparse, hashlib, json, re, sys
from pathlib import Path

LANE = re.compile(r'\b(threadIdx|__shfl\w*|swz)\b')
UNIFORM = re.compile(r'readfirstlane|csa_ultra_uniform|uniform_u(?:32|64)|blockIdx')
WAVE = 64


def strip(src):
    return re.sub(r'//[^\n]*|/\*.*?\*/', lambda m: re.sub(r'[^\n]', ' ', m[0]), src, flags=re.S)


def divergent(src):
    """Names assigned from thread ids without a uniform read, to a fixed point."""
    defs = re.findall(r'\b(?:const\s+)?(?:auto|bool|int|unsigned|uint32_t|uint64_t)\s+([^;(){}]*?=[^;]*);', src)
    pairs = []
    for d in defs:
        parts, depth, cur = [], 0, ''
        for ch in d:
            depth += ch in '([{<' and ch != '<'
            depth -= ch in ')]}'
            if ch == ',' and not depth:
                parts.append(cur); cur = ''
            else:
                cur += ch
        for p in parts + [cur]:
            m = re.match(r'\s*(\w+)\s*=(?!=)(.*)', p, re.S)
            if m:
                pairs.append((m[1], m[2]))
    bad, grew = set(), True
    while grew:
        grew = False
        for n, e in pairs:
            if n in bad or UNIFORM.search(e):
                continue
            m = re.fullmatch(r'\s*(\w+)\s*(>>|/)\s*(\d+)u?\s*', e)
            if m and m[1] in ('tid', 't') and (1 << int(m[3]) if m[2] == '>>' else int(m[3])) >= WAVE:
                continue  # whole waves share it
            if LANE.search(e) or any(re.search(rf'\b{b}\b', e) for b in bad):
                bad.add(n); grew = True
    return bad


def functions(src):
    """(offset, text) per top-level function, so equal names in different functions stay apart."""
    cuts = [m.start() for m in re.finditer(r'^(?:extern "C"|template\b|__device__|VJ_\w*DEV\b|static\b)', src, re.M)]
    cuts = sorted({0, *cuts, len(src)})
    return [(i, src[i:j]) for i, j in zip(cuts, cuts[1:])]


def source_errors(text):
    src, out = strip(text), []
    for base, body in functions(src):
        bad = divergent(body)
        for m in re.finditer(r'\b(?:\w*make_srd|srd|__builtin_amdgcn_make_buffer_rsrc)\s*\(', body):
            i, depth = m.end(), 1
            while i < len(body) and depth:
                depth += (body[i] == '(') - (body[i] == ')'); i += 1
            arg = body[m.end():i-1]
            hit = sorted(b for b in bad if re.search(rf'\b{b}\b', arg))
            if hit or (LANE.search(arg) and not UNIFORM.search(arg)):
                line = src.count('\n', 0, base + m.start()) + 1
                out.append(f'line {line}: buffer descriptor depends on per-lane {hit or "threadIdx"}: {" ".join(arg.split())[:80]}')
    return out


def receipt_errors(row, runs, min_speedup=1.02):
    out = []
    if row.get('bit_exact') is not True:
        out.append('output differs from the current kernel')
    if len(runs) < 4 or {r['first'] for r in runs} != {'old', 'new'}:
        out.append('needs at least 4 rounds with alternating order')
    slow = [r for r in runs if r['new'] * min_speedup > r['old']]
    if slow:
        out.append(f'{len(slow)} of {len(runs)} rounds are not at least {min_speedup:.2f}x faster')
    return out


def parse_runs(text, key):
    for line in text.splitlines():
        if line.startswith(key + ' ABBA:'):
            return [dict(first=a, old=float(b), new=float(c)) for a, b, c in
                    re.findall(r'\[(old|new) first\] old=([\d.]+) new=([\d.]+)', line)]
    return []


def launch_errors(manifest, kernels, engine_time, manifest_time):
    """manifest: text of hsaco_gates.txt. The table is compiled in, so the engine must be newer than the file.
    (Searching the binary for the name is not enough: the launch code contains it too.)"""
    known = {l.split()[0] for l in manifest.splitlines() if l.strip() and not l.startswith('#')}
    out = [f'{k}: not in the gate manifest (classify it, then rebuild the engine)' for k in kernels if k not in known]
    if engine_time < manifest_time:
        out.append('the engine is older than the gate manifest: rebuild it')
    return out


def exported_kernels(path):
    """Kernel names from the ELF symbol table (every kernel has a <name>.kd descriptor)."""
    return sorted({m[1].decode() for m in re.finditer(rb'\0([A-Za-z_]\w*)\.kd(?=\0)', path.read_bytes())})


def ms_per_token(summary):
    rows = [r for r in summary['results'] if 'Prefill' not in r['name']]
    return sum(r['decode_ms'] / r['completion_tokens'] for r in rows) / len(rows)


def engine_errors(bases, cand):
    """bases: summaries of the unchanged engine around the candidate run. Gain must exceed their spread."""
    if len(bases) < 2:
        return ['needs a base run before and after the candidate'], {}
    if cand.get('verdict') != 'PASS' or cand.get('mismatched'):
        return ['full-speed output differs from the base'], {}
    b, c = [ms_per_token(x) for x in bases], ms_per_token(cand)
    info = dict(base_ms=[round(x, 3) for x in b], candidate_ms=round(c, 3), gain_ms=round(sum(b) / len(b) - c, 3), noise_ms=round(max(b) - min(b), 3))
    return ([] if min(b) - c > 0 and info['gain_ms'] > info['noise_ms'] else ['engine gain is not larger than the noise between the base runs']), info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', type=Path); ap.add_argument('--hsaco', type=Path)
    ap.add_argument('--json', type=Path); ap.add_argument('--log', type=Path)
    ap.add_argument('--row'); ap.add_argument('--log-key'); ap.add_argument('--min-speedup', type=float, default=1.02)
    ap.add_argument('--engine-base', type=Path, nargs='+'); ap.add_argument('--engine-candidate', type=Path)
    ap.add_argument('--launch-engine', type=Path); ap.add_argument('--gate-manifest', type=Path); ap.add_argument('--launch-hsaco', type=Path, nargs='+')
    a = ap.parse_args(argv)
    if a.launch_engine:
        if not a.gate_manifest:
            ap.error('--launch-engine needs --gate-manifest')
        errs = [] if a.launch_hsaco else ['no kernel files given']
        names = []
        for p in a.launch_hsaco or []:
            n = exported_kernels(p); names += n
            errs += launch_errors(a.gate_manifest.read_text(), n, a.launch_engine.stat().st_mtime, a.gate_manifest.stat().st_mtime) if n else [f'{p}: no kernels found']
        print(json.dumps(dict(ok=not errs, status='LAUNCH_READY' if not errs else 'REFUSED', errors=errs, kernels=names)))
        return 0 if not errs else 2
    if a.engine_candidate:
        errs, info = engine_errors([json.loads(p.read_text()) for p in a.engine_base or []], json.loads(a.engine_candidate.read_text()))
        print(json.dumps(dict(ok=not errs, status='ENGINE_VERIFIED' if not errs else 'NOT_PROVED_IN_ENGINE', errors=errs, **info)))
        return 0 if not errs else 2
    errs, info = [], {}
    if a.src:
        errs += source_errors(a.src.read_text())
    if a.json:
        if not (a.log and a.row and a.log_key and a.hsaco):
            ap.error('--json needs --log, --row, --log-key and --hsaco')
        log, sha = a.log.read_text(), hashlib.sha256(a.hsaco.read_bytes()).hexdigest()
        if f'{a.hsaco.name}, {sha})' not in log:
            errs.append('the card run used a different binary')
        row = json.loads(a.json.read_text() or '{}').get(a.row, {})
        runs = parse_runs(log, a.log_key)
        errs += receipt_errors(row, runs, a.min_speedup)
        info = dict(sha256=sha, speedup=row.get('speedup'), rounds=len(runs))
    else:
        errs.append('no card receipt: offline checks alone prove neither speed nor output')
    print(json.dumps(dict(ok=not errs, status='CARD_VERIFIED' if not errs else 'REFUSED', errors=errs, **info)))
    return 0 if not errs else 2


if __name__ == '__main__':
    sys.exit(main())
