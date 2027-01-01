"""What a change can save at most: the time of the blocks it shortens on the measured critical path of the step.

Read from files on every call, never kept in code: catalogs/critpath/pos{16,1200}_m{1,6}.txt (crit.py output, written by
gate/crit_refresh.py from a step trace) and the table of DIAGNOSIS.md. Work hidden behind another launch is not on the path
and earns nothing. A part names its block: a kernel as crit.py prints it ("dense_q5k_row1", "gu_*", "X [routed]" for the
routed launches only), "parallel launch", "host", "flag", or a row of the DIAGNOSIS table.
"""
import re
from pathlib import Path

GATE = Path(__file__).resolve().parents[2]
CASES = [(16, 1), (16, 6), (1200, 1), (1200, 6)]
DIRS = dict(paths=GATE/'math_engine/catalogs/critpath', table=GATE.parent/'DIAGNOSIS.md', traces=GATE.parent/'clstep/work')
LINE = re.compile(r'^\s*([\d.]+) us\s+[\d.]+%\s+(.+?)\s*$')
UNASSIGNED = 'parallel launch'


def load(paths=None, table=None):
    """{case: {entry: us}}, {row name: {case: us}}. Raises ValueError when a case is missing: the gate then refuses."""
    paths, table = Path(paths or DIRS['paths']), Path(table or DIRS['table'])
    out = {}
    for pos, m in CASES:
        f = paths/f'pos{pos}_m{m}.txt'
        if not f.exists():
            raise ValueError(f'no critical path for position {pos}, {m} rows: {f}')
        d = {}
        for line in f.read_text().splitlines():
            x = LINE.match(line)
            if not x:
                continue
            us, what = float(x[1]), x[2]
            if what.startswith('kernel '):
                key = what.split(' ', 2)[2]
            else:
                key = what if what == UNASSIGNED else what.split()[0].rstrip(':')
            d[key] = d.get(key, 0.0)+us
        if not d:
            raise ValueError(f'empty critical path file {f}')
        out[pos, m] = d
    rows = {}
    if table.exists():
        head = None
        for line in table.read_text().splitlines():
            c = [x.strip() for x in line.strip().strip('|').split('|')]
            if not line.startswith('|') or len(c) != 5:
                continue
            h = [re.findall(r'(\d+) rows?, pos (\d+)', x) for x in c[1:]]
            if all(h):
                head = [(int(x[0][1]), int(x[0][0])) for x in h]
            elif head and all(x.isdigit() for x in c[1:]):
                rows[c[0].lower()] = dict(zip(head, map(float, c[1:])))
    return out, rows


def matches(block, key):
    base = key.replace(' [routed]', '')
    if block.endswith('*'):
        return base.startswith(block[:-1])
    return block in (key, base)


def share(data, blocks, case):
    paths, rows = data
    measured = {k for d in paths.values() for k in d}
    named = [b for b in blocks if b.lower() in rows and b not in measured]  # "host" means the entries of the path
    other = [b for b in blocks if b not in named]
    return sum(rows[b.lower()].get(case, 0.0) for b in named) + sum(us for k, us in paths[case].items() if any(matches(b, k) for b in other))


def judge(impact, data):
    """(errors, warnings, {case: credited us}) for the impact block of a proof."""
    errors, warns, parts = [], [], []
    paths, rows = data
    keys = {k for d in paths.values() for k in d}
    for q in impact['parts']:
        b = q.get('block')
        b = [b] if isinstance(b, str) else b
        if not b or not all(isinstance(x, str) and x for x in b):
            errors.append(f'part {q.get("op")}: name the "block" it shortens (kernel names from the critical path, see engine/critpath.py)')
            continue
        for x in b:
            if x.endswith('*') and len(x) < 4:
                errors.append(f'block {x}: pattern too wide')
            elif x.lower() not in rows and not any(matches(x, k) for k in keys):
                errors.append(f'block {x}: not on any measured critical path, so it earns nothing')
        for op, prefix in (('gate_up', 'gu_'), ('down', 'down_')):
            if q['op'] == op and not all(x.startswith(prefix) for x in b):
                errors.append(f'part {op}: its blocks must be {prefix}* kernels, not {b}')
        parts.append((q['layers']*q['delta_us'], b))
    if errors or not parts:
        return errors, warns, {}
    union = sorted({x for _, b in parts for x in b})
    if union == [UNASSIGNED]:
        errors.append(f'"{UNASSIGNED}" is time crit.py cannot assign; name the kernels too')
    elif UNASSIGNED in union:
        warns.append('part of the credit rests on overlapped time that is not assigned to a kernel: an upper bound only')
    r = impact['rows']
    credit = {}
    for pos, m in CASES:
        if m != (1 if r == 1 else 6):
            continue
        each = sum(min(booked, share(data, b, (pos, m))) for booked, b in parts)
        credit[pos, m] = min(each, share(data, union, (pos, m)))
    best = max(credit.values())
    if best <= 0:
        errors.append(f'blocks {union} take no time on the critical path at {r} rows: no credit')
    elif impact['step_us_saved'] > best+max(1.0, .02*best):
        errors.append(f'claims {impact["step_us_saved"]:.0f} us but its blocks take only {best:.0f} us on the critical path at {r} rows')
    return errors, warns, credit


def stale(paths=None, traces=None):
    paths, traces = Path(paths or DIRS['paths']), Path(traces or DIRS['traces'])
    have = list(paths.glob('pos*.txt'))
    newer = [t.name for t in traces.glob('*.arm0.tsv') if have and t.stat().st_mtime > min(f.stat().st_mtime for f in have)]
    return f'newer step traces than the gate uses: {sorted(newer)}; run gate/crit_refresh.py' if newer else None


def shares(data, blocks):
    return {f'{m}@{pos}': round(share(data, blocks, (pos, m))) for pos, m in CASES}
