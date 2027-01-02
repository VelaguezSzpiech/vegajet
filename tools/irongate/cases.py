"""cases.py: the measured launches the simulator is judged by: name, family, measured us, extra us (HIP launches), traces.
IRONGATE_DATA is a folder with cases.tsv and traces/ (default: the sample unpacked by selftest.py in ./data)."""
import os
DATA = os.environ.get('IRONGATE_DATA', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'))
TABLE, T = DATA+'/cases.tsv', DATA+'/traces/'


def load(check=True, *, strict=False):
    out = []
    if not os.path.isfile(TABLE):
        if strict:
            raise FileNotFoundError('missing IronGate case table: ' + TABLE)
        return out
    with open(TABLE, encoding='utf-8') as rows:
        for l in rows:
            l = l.rstrip('\n')
            if not l or l.startswith('#'):
                continue
            n, fam, us, extra, tr = l.split('\t')
            paths = [t if os.path.isabs(t) else T + t for t in tr.split(',') if t]
            if paths and all(os.path.exists(p) for p in paths):
                out.append((n, fam, float(us), float(extra), paths))
            elif strict:
                raise ValueError(f'{n}: missing required trace(s)')
    return out


def add_case(name, family, measured_us, extra_us, trace_paths):
    """Append a verified in-project trace case to the case table."""
    rel = [p.replace(T, '') if p.startswith(T) else p for p in trace_paths]
    missing = [p for p in trace_paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f'missing trace files: {missing}')
    with open(TABLE, 'a', encoding='utf-8') as fh:
        fh.write(f'{name}\t{family}\t{float(measured_us):.4f}\t{float(extra_us):.4f}\t{",".join(rel)}\n')
