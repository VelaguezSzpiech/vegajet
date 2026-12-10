#!/usr/bin/env python3
"""Maintain explicit hypotheses; actual deltas are measurements, not inferred wins."""
import argparse
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path


def connect(state):
    state = Path(state); state.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(state / 'vj_opt.db', timeout=30)
    db.row_factory = sqlite3.Row
    db.execute('''CREATE TABLE IF NOT EXISTS hypotheses (
        hyp_id TEXT PRIMARY KEY, parent_sha TEXT NOT NULL, task_id TEXT NOT NULL,
        intent_delta TEXT NOT NULL, priority_v REAL NOT NULL, status TEXT NOT NULL,
        actual_delta_ms REAL)''')
    return db


def add(state, hyp_id, parent_sha, task_id, intent_delta, priority_v):
    if not all((hyp_id, parent_sha, task_id, intent_delta)) or not math.isfinite(priority_v):
        raise ValueError('hypothesis fields and finite priority required')
    with closing(connect(state)) as db, db:
        db.execute('INSERT INTO hypotheses VALUES (?,?,?,?,?,?,?)',
                   (hyp_id, parent_sha, task_id, intent_delta, priority_v, 'open', None))


def next_hypothesis(state):
    with closing(connect(state)) as db:
        row = db.execute("SELECT * FROM hypotheses WHERE status='open' ORDER BY priority_v DESC,hyp_id LIMIT 1").fetchone()
        return dict(row) if row else None


def record(state, hyp_id, status, actual_delta_ms=None):
    if status not in ('measured', 'rejected', 'blocked'):
        raise ValueError('status must be measured, rejected, or blocked')
    if status == 'measured' and (actual_delta_ms is None or not math.isfinite(actual_delta_ms)):
        raise ValueError('measured status requires finite actual delta')
    if status != 'measured' and actual_delta_ms is not None:
        raise ValueError('non-measured status cannot carry a delta')
    with closing(connect(state)) as db, db:
        if db.execute('UPDATE hypotheses SET status=?,actual_delta_ms=? WHERE hyp_id=?',
                      (status, actual_delta_ms, hyp_id)).rowcount != 1:
            raise ValueError('unknown hypothesis')


def tree(state):
    with closing(connect(state)) as db:
        return [dict(row) for row in db.execute('SELECT * FROM hypotheses ORDER BY parent_sha,priority_v DESC,hyp_id')]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--state-dir', type=Path, default=Path('state'))
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('add')
    for flag in ('hyp-id', 'parent-sha', 'task-id', 'intent-delta'):
        a.add_argument('--' + flag, required=True)
    a.add_argument('--priority-v', type=float, required=True)
    sub.add_parser('next'); sub.add_parser('tree')
    r = sub.add_parser('record'); r.add_argument('--hyp-id', required=True)
    r.add_argument('--status', choices=('measured','rejected','blocked'), required=True)
    r.add_argument('--actual-delta-ms', type=float)
    args = p.parse_args()
    try:
        if args.command == 'add':
            add(args.state_dir, args.hyp_id, args.parent_sha, args.task_id, args.intent_delta, args.priority_v)
        elif args.command == 'record':
            record(args.state_dir, args.hyp_id, args.status, args.actual_delta_ms)
        else:
            print(json.dumps(next_hypothesis(args.state_dir) if args.command == 'next' else tree(args.state_dir), indent=2))
    except (ValueError, sqlite3.Error) as exc:
        p.exit(4, f'vj_world_model: {exc}\n')


if __name__ == '__main__':
    main()
