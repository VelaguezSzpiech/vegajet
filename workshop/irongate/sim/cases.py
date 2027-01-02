"""cases.py [collect]: the measured launches the simulator is judged by, one line each in /srv/dev-bulk/irongate/cases.tsv:
name, family, measured us, extra us (HIP launches), traces. 'collect' writes the table from the logs of 25 December; later cases are added by hand."""
import json, os, re, sys
TABLE, T = '/srv/dev-bulk/irongate/cases.tsv', '/srv/dev-bulk/irongate/traces/'


def load(check=True):
    out = []
    if not os.path.isfile(TABLE):
        return out
    for l in open(TABLE, encoding='utf-8'):
        l = l.rstrip('\n')
        if not l or l.startswith('#'):
            continue
        n, fam, us, extra, tr = l.split('\t')
        paths = [t if os.path.isabs(t) else T + t for t in tr.split(',') if t]
        if paths and all(os.path.exists(p) for p in paths):
            out.append((n, fam, float(us), float(extra), paths))
    return out


def add_case(name, family, measured_us, extra_us, trace_paths):
    """Append a verified in-project trace case to `/srv/dev-bulk/irongate/cases.tsv`."""
    rel = [p.replace(T, '') if p.startswith(T) else p for p in trace_paths]
    missing = [p for p in trace_paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f'missing trace files: {missing}')
    with open(TABLE, 'a', encoding='utf-8') as fh:
        fh.write(f'{name}\t{family}\t{float(measured_us):.4f}\t{float(extra_us):.4f}\t{",".join(rel)}\n')


def collect():
    import calib
    S, rows = calib.S, []
    for n, kind, us, tr, k in calib.cases():
        if kind == 2:
            continue
        fam = 'op' if kind == 3 else 'hy41 q8 '+n.split()[1] if n[:2] == 'hy' else ' '.join(n.split()[:3]) if 'iq1_s down' in n else 'ds '+('experts' if 'experts' in n else 'six rows' if 'six' in n else 'row1 dense')
        rows.append((n, fam, us, calib.HIP*k, tr))
    src = open(S+'cmpk.py').read().split('a=rd(')[0]
    env = {}
    exec(src, env)
    a = env['rd']('/srv/dev/projects/hy41-flash/kexp/work/cards/pack_5.log')
    b, tr, seen = [], [], set()
    for l in open(S+'kexp2.out', errors='replace'):
        if l.startswith('## scale'):
            break
        m = re.match(r'MEASURED fmt (\d+) (\w+)\s+(\w+)\s+(\d+) groups\s+([\d.]+) us', l)
        if m:
            b.append((m.groups()[:4], float(m[5])))
    for l in open(S+'kexp.jsonl'):
        r = json.loads(l)
        if r.get('trace') and r['trace'] not in seen and r['name'].startswith('vj_hy41'):
            seen.add(r['trace'])
            tr.append((r['trace'], r['groups'], r['us']))
    i = 0
    for k, us in b:
        j = next((j for j in range(i, min(i+6, len(tr))) if tr[j][1] == int(k[3]) and abs(tr[j][2]-us) < 2), None)
        if j is None or k not in a:
            continue
        i = j+1
        rows.append(('hy41 expert '+' '.join(k), f'hy41 expert {k[0]} {k[1]}'+('' if k[2] == 'c1' else ' part'), a[k][0], 0, [tr[j][0]]))
    for f, us in (('0000-vj_hy41_q8s_one_l16', 24.17), ('0001-vj_hy41_rows_q8s16_k1', 25.61), ('0002-vj_hy41_rows_q8s16_k4', 27.44), ('0003-vj_hy41_ffn_in', 17.52), ('0004-vj_hy41_rows_lane12_k1', 59.65),
                  ('0005-vj_hy41_rows_lane12_k4', 59.2), ('0006-vj_hy41_q8_row1_nb8', 10.71), ('0007-vj_hy41_rows_lane8_k1', 12.71), ('0008-vj_hy41_rows_lane8_k4', 14.87)):
        rows.append(('hy41 rows '+f[5:], 'hy41 rows', us, 0, [T+'lane12/'+f+'.trc']))
    with open(TABLE, 'w') as o:
        for n, fam, us, extra, tr in rows:
            o.write(f'{n}\t{fam}\t{us}\t{extra}\t{",".join(t.replace(T, "") for t in tr)}\n')
    print(len(rows), 'cases,', len(load()), 'with traces')


if __name__ == '__main__':
    collect()
