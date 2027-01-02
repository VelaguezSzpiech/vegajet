"""What earlier card runs teach about a new proof, checked before a card is asked (owner, 2026-12-25). Used by loop.py and card_gate.py.

A proof names for every part its "mechanism" (one or a list):
  fuse_dependent    several launches become one and a group waits for another inside it
  fuse_independent  launches that need nothing from each other share one launch
  instruction_cut   same bytes and same launches, fewer or cheaper instructions, table or local memory accesses, deeper look-ahead
  second_queue      work runs at the same time on another hardware queue
  less_work | placement | host_copy | fewer_launches | policy | other
  parallelize | compute_once | share_read | look_ahead | grid_waves | fewer_waves | overlap | split | one_pass | fewer_barriers
                    what they mean and how often each was faster on five engines: python3 -m engine.outcomes
Credit: the median of measured / claimed in catalogs/LESSONS.json, never above the class model of step_model.py. An own card measurement
replaces it: "probe": {"log": "lane/work/cards/x.log", "delta_us": 3.1}.
The saving itself is calculated, not claimed: "change": {"launches": 2, "bytes": 0, "weights": 0, "format": "Q5_K", "rows": 1} says what is
physically gone per layer, engine/kernel_model.py turns it into microseconds, and a claim above that earns nothing more. ram-prove only
subtracts the claim from the baseline: its PROVED is a consistency check, no forecast.
A kind without claims in LESSONS.json is multiplied by the share of its cases in catalogs/OUTCOMES.json that were faster; a kind that
usually was not faster earns nothing without its own card measurement.
A new kernel also names "now_us" (its measured time per layer) and "after", the work it still has to do per layer:
{"launches": 1, "bytes": N, "weights": N, "format": "Q5_K", "rows": 1}. No claim earns more than now_us minus the time that the best
kernels of all engines need for this work (engine/general.py), or what a diagnosis run showed: "ceiling": {"log": "lane/work/cards/x.log",
"base_us": 8041.6, "without_us": 6695.9}, the same kernel with and without the suspected cost, numbers as in the MEASURED lines.
"rows" of experts means rows per expert.
Evidence, read or computed here:
  "active": "regex"        text the program prints when the change really runs; gate/run_check.py looks for it after the run
  "same_values": "log"     line with PASS, real=1 and bitEq=1 (or relL2 <= 1e-6) from the new kernel source on real weights; every new kernel
  "build": {"new": "file with the compile line", "old": "..."}   the setting of -ffp-contract must be the same; every new kernel
  "order": "dump.tsv"      second_queue: every launch with reads, writes and waits; gate/order_check.py computes the races
"""
import json
import re
import statistics
import sys
from pathlib import Path

from engine import general, outcomes

GATE = Path(__file__).resolve().parents[2]
ROOT = GATE.parent
FILE = Path(__file__).resolve().parents[1]/'catalogs/LESSONS.json'
MECHANISMS = ('fuse_dependent', 'fuse_independent', 'instruction_cut', 'second_queue', 'less_work', 'placement', 'host_copy', 'fewer_launches', 'policy', 'other',
              'parallelize', 'compute_once', 'share_read', 'look_ahead', 'grid_waves', 'fewer_waves', 'overlap', 'split', 'one_pass', 'fewer_barriers')
CODE_ONLY = {'parallelize', 'compute_once', 'share_read', 'look_ahead', 'grid_waves', 'fewer_waves', 'split', 'one_pass', 'fewer_barriers'}
PHYSICAL = {'fuse_dependent', 'fuse_independent', 'fewer_launches', 'less_work'}
KERNEL = {'fuse_dependent', 'fuse_independent', 'instruction_cut'} | CODE_ONLY
READS_LIKE = {
    'second_queue': re.compile(r'\b2q\b|_2q|two.queue|aux\w*[ _-]?(kfd |aql |compute )*queue|(second|2nd|auxiliary)[ -](\w+ ){0,3}queue', re.I),
    'fuse': re.compile(r'\bfus(e|es|ed|ing|ion)\b|fusion|pair_launch|mix_launch|co-?dispatch|\bfold(s|ed|ing)?\b', re.I),
    'instruction_cut': re.compile(r'unroll|hoist|speciali[sz]|tuples? ahead|s_load|smem|waitcnt|pre-shifted|fewer (instructions|valu)|\bLDS\b', re.I)}


def load(path=FILE):
    return json.loads(Path(path).read_text())


def names(part):
    m = part.get('mechanism')
    return [m] if isinstance(m, str) else list(m) if isinstance(m, (list, tuple)) else []


def ratio(mechanism, data, path='step'):
    cases = [c for c in data['cases'] if c['mechanism'] == mechanism]
    # reading a prompt and decoding are judged by their own cases where there are any (second queue: 52 % in the prompt, side1, nothing in the fast decode step)
    if path == 'prompt': cases = [c for c in cases if c.get('path') == 'prompt'] or cases
    else: cases = [c for c in cases if c.get('path') != 'prompt']
    # a measurement on the current base replaces those on a base that is gone (second queue: 0.75 to 1.0 before, nothing on the fast build)
    r = [c['measured']/c['claimed'] for c in [c for c in cases if c.get('base') != 'old'] or cases]
    return (max(0.0, min(1.0, statistics.median(r))), len(r)) if r else (None, 0)


def credit(p, data=None, slug=None, root=ROOT):
    """(us per step, notes)."""
    from engine import kernel_model, step_model
    data, total, notes, seen = data or load(), 0.0, [], outcomes.load()
    for q in p['impact']['parts']:
        probe = q.get('probe')
        if isinstance(probe, dict) and not probe_error(probe, root):
            d = min(q['delta_us'], probe['delta_us'])
            us = step_model.predict([dict(q, delta_us=d, basis='probe', kind='kernel')], slug=slug)['expected_us']
            total += us
            notes.append(f'{q["op"]}: {us:.0f} us from its own card measurement')
            continue
        worth, why = simulated(q, root)
        if not why:                              # the real kernels, instruction by instruction: better than any rule about kinds of change
            us = q['layers']*min(q['delta_us'], worth)
            total += us
            notes.append(f'{q["op"]}: {us:.0f} us from the simulated kernels')
            continue
        class_model = step_model.predict([q], slug=slug)
        us = class_model['expected_us']
        r = class_model['parts'][0]
        if r['kind'] == 'placement':
            notes.append(f'{q["op"]}: class placement in card memory, factor {us/r["booked_us"] if r["booked_us"] else 0:.3f} from {"one entry" if r["seen"] == 1 else str(r["seen"])+" entries"}')
        booked = q['layers']*q['delta_us']
        if q.get('change'):
            try:
                can = q['layers']*kernel_model.saving_us(q['change'])
            except (ValueError, TypeError, AttributeError):
                can = 0.0
            if can < booked:
                notes.append(f'{q["op"]}: what is gone is worth {can:.0f} us, not {booked:.0f}')
            # calculated from what is gone: the blanket factor of the class is not needed, a refuted idea stays refuted
            booked = min(booked, can)
            us = booked if class_model['high_us'] > 0 else 0.0
        # one or two old cases of the size class say less than a kind that was faster on several engines
        kinds = [m for m in names(q) if m in outcomes.KINDS]
        if kinds and len(kinds) == len(names(q)) and not q.get('change') and class_model['high_us'] > 0 and all(outcomes.verdict(m, seen) == 'yes' for m in kinds):
            usual = min(usual_us(m, q.get('block'), p['impact'], seen, data) for m in kinds)
            if usual > us:
                us = min(booked, usual)
                notes.append(f'{q["op"]}: {us:.0f} us, the usual gain of {", ".join(kinds)} on this block')
        for m in names(q):
            r, n = ratio(m, data, p['impact'].get('path') or 'step')
            if r is not None and r*booked < us:
                us = r*booked
                notes.append(f'{q["op"]}: {m} left {100*r:.0f}% of the claim in {n} measured cases')
            if r is None and m in outcomes.KINDS:
                share, why = outcomes.weight(m, seen)
                if share*booked < us:
                    us = share*booked
                    notes.append(f'{q["op"]}: {m} {why}')
        if q.get('after') and q.get('now_us'):
            try:
                gap = q['layers']*max(general.reachable(q['now_us'], q['after']), ceiling(q, root))
            except (ValueError, TypeError):
                gap = 0.0
            if gap < us:
                us = gap
                notes.append(f'{q["op"]}: the best kernels of all engines leave only {gap:.0f} us here')
        total += us
    return total, notes


def ceiling(q, root=ROOT):
    """us per layer that a diagnosis run showed to be there: the same kernel with the suspected cost taken away. This can be more than the
    distance to the best kernel so far. 0 when the log does not show both numbers in MEASURED lines of a run with rc=0."""
    c = q.get('ceiling')
    if not isinstance(c, dict) or probe_error(dict(log=c.get('log'), delta_us=0.0), root):
        return 0.0
    lines = [l for l in (Path(root)/c['log']).read_text(errors='replace').splitlines() if l.startswith('MEASURED')]
    base, without = c.get('base_us'), c.get('without_us')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0 or not any(re.search(rf'(?<![\d.]){re.escape(str(v))} us', l) for l in lines) for v in (base, without)):
        return 0.0
    return q['now_us']*max(0.0, 1-without/base)


SIM_ERROR = 0.03     # two versions of a kernel: the simulator's difference was within 3 % of the kernel's time (irongate/sim/README.md)


def simulated(q, root=ROOT):
    """(us per layer, '') from two runs of the real kernels on the simulated card, or (0, reason).
    "simulated": {"base": {"log": SUMMARY.json, "kernels": {"NAME@GROUPS": launches per layer}}, "new": {...}}"""
    c, t = q.get('simulated'), []
    if not isinstance(c, dict):
        return 0.0, 'no simulation'
    now = q.get('now_us')
    if isinstance(now, bool) or not isinstance(now, (int, float)) or now <= 0:
        return 0.0, 'simulated: "now_us", the measured time per layer, is missing'
    versions, first = set(), {}
    for k in ('base', 'new'):
        try:
            d = json.loads((Path(root)/c[k]['log']).read_text())
            if d.get('tool') != 'irongate-sim' or d['failed'] or d['rc'] or d['stopped'] or d['parameters'] not in ({}, {'fetch': 545}, {'fetch': 100}):   # code from card memory / level 2, one serial group only (irongate/sim/README.md)
                return 0.0, f'simulated: {k} did not run to its end with rc=0 and unchanged parameters'
            n = c[k]['kernels']
            if not n or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in n.values()):
                return 0.0, f'simulated: {k} needs "kernels": {{"NAME@GROUPS": launches per layer}}'
            t.append(sum(d['kernels'][x]['us']*v for x, v in n.items()))
            versions.add(d['model'])
            if d['parameters'] and any(not x.endswith('@1') for x in n):
                return 0.0, 'simulated: "fetch" holds only for launches with one group (NAME@1)'
            if k == 'new' and d['parameters'] != first and not (first == {'fetch': 545} and d['parameters'] == {'fetch': 100}):
                return 0.0, 'simulated: new may differ from base only by fetch 100 (code read into level 2 before)'
            first = d['parameters'] if k == 'base' else first
        except (KeyError, TypeError, ValueError, OSError) as x:
            return 0.0, f'simulated: {k}: {type(x).__name__} {x}'
    if len(versions) != 1 or t[0] <= 0:
        return 0.0, 'simulated: both runs need the same version of the simulator'
    if abs(t[0]/now-1) > .3:
        return 0.0, f'simulated: the current kernel comes out at {t[0]:.1f} us, measured {now:.1f}: not the same work, or the simulator is wrong here'
    return max(0.0, now*(1-t[1]/t[0]-SIM_ERROR)), ''


def probe_error(probe, root=ROOT):
    log, d = str(probe.get('log', '')), probe.get('delta_us')
    if isinstance(d, bool) or not isinstance(d, (int, float)):
        return 'probe needs a measured delta_us per layer'
    f = Path(root)/log
    if '/work/cards/' not in log or not f.is_file():
        return f'probe: {log!r} is no card log'
    rows = [l.split('\t') for l in open(Path(root)/'CARD-LOG.tsv')]
    if not any(len(x) > 4 and x[1] == log.split('/')[0] and x[2] == f.stem and x[4] == 'rc=0' for x in rows):
        return f'probe: {log} is not a run with rc=0'
    return ''


def text_of(root, name):
    f = Path(root)/str(name)
    return f.read_text(errors='replace') if name and f.is_file() else None


def contract(text):
    """The last -ffp-contract on the compile lines; clang for HIP uses fast-honor-pragmas when nothing is said."""
    x = re.findall(r'-ffp-contract=([\w-]+)', text)
    return set(x) or {'default'}


def current_path(data):
    """The critical path files are older than the fast build: shrink every block to the step time measured now."""
    from engine import critpath
    paths, rows = critpath.load()
    rows = {k: dict(v) for k, v in rows.items()}
    for (pos, m), d in paths.items():
        now, was = data['baseline'].get(f'{pos},{m}'), sum(d.values())
        f = min(1.0, now/was) if now else 1.0
        paths[pos, m] = {k: v*f for k, v in d.items()}
        for r in rows.values():
            if (pos, m) in r:
                r[pos, m] *= f
    return paths, rows


def scaled(p, data):
    from engine import critpath
    return critpath.judge(p['impact'], current_path(data))[0]


def usual_us(kind, block, impact, seen, data):
    """Block time now x the median gain of this kind on all engines; 0 when the block is not on the path."""
    from engine import critpath
    s, b = outcomes.stats(kind, seen), [block] if isinstance(block, str) else block
    if not s or not b:
        return 0.0
    path = current_path(data)
    return max(0.0, s['median'])*min(critpath.share(path, b, c) for c in critpath.cases(impact))


def check(p, root=ROOT, data=None):
    """Reasons to refuse. Everything here cost a card run on 2026-12-24 or 25."""
    data, e = data or load(), []
    parts = p['impact']['parts']
    said = set()
    for q in parts:
        m = names(q)
        if not m or not set(m) <= set(MECHANISMS):
            e.append(f'part {q["op"]}: name its "mechanism", one of {", ".join(MECHANISMS)} (meaning: gate/math_engine/engine/lessons.py)')
        said |= set(m)
        why = simulated(q, root)[1]
        if q.get('simulated') is not None and why:
            e.append(f'part {q["op"]}: {why}')
        if set(m) & PHYSICAL and not isinstance(q.get('probe'), dict) and why:
            from engine import kernel_model
            try:
                kernel_model.saving_us(q.get('change') or {})
            except (ValueError, TypeError, AttributeError) as x:
                e.append(f'part {q["op"]}: "change" says what is physically gone per layer: {x}')
        if set(m) & KERNEL and not isinstance(q.get('probe'), dict) and why:
            try:
                general.law(q.get('after'))
                if isinstance(q.get('now_us'), bool) or not isinstance(q.get('now_us'), (int, float)) or q['now_us'] <= 0:
                    raise ValueError('now_us: measured time per layer')
            except (ValueError, TypeError) as x:
                e.append(f'part {q["op"]}: "now_us" and "after" (work per layer) are needed for a new kernel: {x}')
        if q.get('probe') is not None:
            x = probe_error(q['probe'], root) if isinstance(q['probe'], dict) else 'probe must be {"log", "delta_us"}'
            if x:
                e.append(f'part {q["op"]}: {x}')
    claim, no = str(p.get('claim'))+' '+' '.join(str(q['op']) for q in parts), p.get('not_mechanism') or {}
    for k, pat in READS_LIKE.items():
        hit = pat.search(claim)
        have = said & ({'fuse_dependent', 'fuse_independent'} if k == 'fuse' else {k})
        if hit and not have and len(str(no.get(k, ''))) < 30:
            e.append(f'the claim says "{hit[0]}": name the mechanism {k}, or "not_mechanism": {{"{k}": "why not"}}')
    e += [f'on the fast build: {x}' for x in scaled(p, data)]
    a = p.get('active')
    try:
        ok = isinstance(a, str) and len(a) >= 4 and not re.search(a, '')
    except re.error:
        ok = False
    if not ok:
        e.append('"active" is missing: a text (regex) the program prints only when the change really runs')
    if said & KERNEL:
        t = text_of(root, p.get('same_values'))
        good = False
        for line in (t or '').splitlines():
            f = dict(re.findall(r'\b(\w+)=([^\s,]+)', line.lower()))
            try:
                near = f.get('biteq') == '1' or 0 <= float(f.get('rell2', 'nan')) <= 1e-6
            except ValueError:
                near = False
            good |= bool(re.search(r'\bPASS\b', line)) and f.get('real') == '1' and near
        if not good or re.search(r'\bFAIL', t or ''):
            e.append('"same_values": log of the NEW kernel source against the old one on real weights, a line with PASS real=1 bitEq=1 (or relL2 <= 1e-6), no FAIL. A rewritten model of the kernel does not count')
        b = p.get('build') if isinstance(p.get('build'), dict) else {}
        new, old = text_of(root, b.get('new')), text_of(root, b.get('old'))
        if new is None or old is None:
            e.append('"build": {"new", "old"}: files with the compile lines of the new and the replaced kernel')
        elif contract(new) != contract(old):
            e.append(f'-ffp-contract differs: new {sorted(contract(new))}, old {sorted(contract(old))}; this alone changes last bits (oneattn_p1, pipe2)')
    if 'second_queue' in said:
        f = Path(root)/str(p.get('order'))
        if not p.get('order') or not f.is_file():
            e.append('"order" is missing: dump of all launches with reads, writes and waits (format: gate/order_check.py)')
        else:
            sys.path.insert(0, str(GATE))
            import order_check
            e += [f'order: {x}' for x in order_check.races(f.read_text())[:4]]
    return e
