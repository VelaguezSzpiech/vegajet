#!/usr/bin/env python3
"""Retrieve explicitly evidenced measured gfx906 wins for X-Ray tags."""
import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from vj_opt_store import TAGS


def retrieve(state_dir, tags, limit=3):
    tags = sorted(set(tags))
    if set(tags) - TAGS:
        raise ValueError('unknown stall tag')
    path = (Path(state_dir) / 'vj_opt.db').resolve()
    if not tags or not path.is_file():
        return []
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
        db.row_factory = sqlite3.Row
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        cols = {r[1] for r in db.execute('PRAGMA table_info(runs)')}
        if 'evidence' not in tables or 'valid' not in cols:
            return []
        rows = db.execute('''SELECT r.run_id,r.task_id,r.candidate_sha,r.metric_ms,e.baseline_ms,
            e.tag,e.pattern,(e.baseline_ms-r.metric_ms)/e.baseline_ms AS score
            FROM runs r JOIN evidence e ON e.run_id=r.run_id
            WHERE r.valid=1 AND r.status='PASS' AND r.parity_ok=1 AND r.metric_ms>0
            AND e.baseline_ms>r.metric_ms AND e.architecture='gfx906'
            AND e.tag IN (''' + ','.join('?' for _ in tags) + ''')
            ORDER BY score DESC,r.run_id,e.tag''', tags)
        wins, seen = [], set()
        for row in rows:
            if row['run_id'] not in seen:
                wins.append(dict(row)); seen.add(row['run_id'])
                if len(wins) == limit:
                    break
        return wins


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--state-dir', type=Path, default=Path('state'))
    p.add_argument('--tag', action='append', choices=sorted(TAGS), required=True)
    a = p.parse_args()
    print(json.dumps(retrieve(a.state_dir, a.tag), indent=2))


if __name__ == '__main__':
    main()
