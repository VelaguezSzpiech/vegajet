#!/usr/bin/env python3
"""search.py WORDS... [--engine NAME] [--kind win|dead_end|failure_cause|hardware_cliff|external_benchmark] [-n 15]
Search what was already tried on VegaJet. Run it before starting an idea. Ranked with SQLite full-text search; needs only Python."""
import argparse, json, os, re, sqlite3
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('words', nargs='+'); p.add_argument('--engine'); p.add_argument('--kind'); p.add_argument('-n', type=int, default=15)
a = p.parse_args()
db = sqlite3.connect(':memory:')
db.execute('CREATE VIRTUAL TABLE e USING fts5(title, summary, impact, arch_tags, engine, kind, source_path)')
K = ('title', 'summary', 'impact', 'arch_tags', 'engine', 'kind', 'source_path')
kb_dir = os.path.dirname(os.path.abspath(__file__))
# Keep dated outside evidence out of the generated local experiment ledger.
for name in ('kb.jsonl', 'external_benchmarks.jsonl'):
    path = os.path.join(kb_dir, name)
    if name != 'kb.jsonl' and not os.path.exists(path):
        continue  # Older standalone installations only copy the local ledger.
    with open(path, encoding='utf-8') as rows:
        for line in rows:
            r = json.loads(line)
            db.execute('INSERT INTO e VALUES (?,?,?,?,?,?,?)', [str(r.get(k) or '') for k in K])
q = ' OR '.join(f'"{w}"' for w in re.findall(r'\w+', ' '.join(a.words)))
n = 0
for r in db.execute('SELECT title, summary, impact, engine, kind, source_path FROM e WHERE e MATCH ? ORDER BY rank', (q,)):
    if (a.engine and r[3] != a.engine) or (a.kind and r[4] != a.kind): continue
    print(f'[{r[4]}] {r[3]}: {r[0]}\n    {r[1][:400]}' + (f'\n    impact: {r[2]}' if r[2] else '') + f'\n    source: {r[5]}')
    n += 1
    if n >= a.n: break
print(f'{n} result(s)')
