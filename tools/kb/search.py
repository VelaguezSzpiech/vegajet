#!/usr/bin/env python3
"""search.py WORDS... [--engine NAME] [--kind win|dead_end|failure_cause|hardware_cliff] [-n 15]
Search what was already tried on VegaJet. Run it before starting an idea. Ranked with SQLite full-text search; needs only Python."""
import argparse, json, os, re, sqlite3, sys
from pathlib import Path
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('words', nargs='+'); p.add_argument('--engine'); p.add_argument('--kind'); p.add_argument('-n', type=int, default=15)
p.add_argument('--include-handoffs', action='store_true', help='also search validated, checkout-local public handoffs; no private history or raw logs')
a = p.parse_args()
db = sqlite3.connect(':memory:')
db.execute('CREATE VIRTUAL TABLE e USING fts5(title, summary, impact, arch_tags, engine, kind, source_path)')
K = ('title', 'summary', 'impact', 'arch_tags', 'engine', 'kind', 'source_path')
for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kb.jsonl'), encoding='utf-8'):
    r = json.loads(l); db.execute('INSERT INTO e VALUES (?,?,?,?,?,?,?)', [str(r.get(k) or '') for k in K])
# Query one canonical public file per run; do not copy it into the curated dataset
# or read local judge state. Keep the historical-only search unchanged by default.
if a.include_handoffs or a.kind == 'handoff':
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / 'tools'))
    import vj_handoff
    directory = root / vj_handoff.DIR
    if directory.is_symlink():
        p.error('invalid handoff directory')
    for path in sorted(directory.glob('*.jsonl')):
        try:
            if not vj_handoff.ID.fullmatch(path.stem):
                raise ValueError('invalid run ID')
            rows = vj_handoff.read(path)
            vj_handoff.validate(rows)
        except (ValueError, OSError):
            # Never echo unreviewed content or parser messages into a scout report.
            p.error('invalid public handoff; run tools/vj_handoff.py report to diagnose')
        result = []
        counts = dict.fromkeys(vj_handoff.RESULTS, 0)
        for row in rows[1:]:
            if row['kind'] == 'result':
                counts[row['outcome']] += 1
                result.append(f"{row['scope']}/{row['outcome']}: {row['note']} [{row['evidence']}]")
        state = ('Next: ' + rows[-1]['note']) if rows[-1]['kind'] == 'handoff' else 'OPEN: no final handoff'
        totals = ', '.join(f'{n} {name}' for name, n in counts.items() if n) or 'no results'
        db.execute('INSERT INTO e VALUES (?,?,?,?,?,?,?)', (path.stem + ': ' + rows[0]['note'],
                   '; '.join(result), totals + '; ' + state, '', 'repo', 'handoff', path.relative_to(root).as_posix()))
q = ' OR '.join(f'"{w}"' for w in re.findall(r'\w+', ' '.join(a.words)))
n = 0
for r in db.execute('SELECT title, summary, impact, engine, kind, source_path FROM e WHERE e MATCH ? ORDER BY rank', (q,)):
    if (a.engine and r[3] != a.engine) or (a.kind and r[4] != a.kind): continue
    print(f'[{r[4]}] {r[3]}: {r[0]}\n    {r[1][:400]}' + (f'\n    impact: {r[2]}' if r[2] else '') + f'\n    source: {r[5]}')
    n += 1
    if n >= a.n: break
print(f'{n} result(s)')
