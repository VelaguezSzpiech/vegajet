#!/usr/bin/env python3
"""Local experiment history shared by the standalone optimization tools.

Use --evidence RUN_ID --tag TAG --baseline-ms N --architecture gfx906 --pattern TEXT
to attach an explicit, measured comparison to a passing run. --invalidate RUN_ID
removes a bad run from all derived views without deleting the original record.
"""
import json
import argparse
import csv
import math
import os
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

STATUSES = ('PASS', 'BUILD_ISA_FAIL', 'PARITY_FAIL', 'NO_SPEEDUP', 'ENV_BLOCKER')
SCHEMA = '''CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY NOT NULL, timestamp TEXT NOT NULL,
    parent_sha TEXT NOT NULL, candidate_sha TEXT NOT NULL,
    worker_id TEXT NOT NULL, model_id TEXT NOT NULL, task_id TEXT NOT NULL,
    tier INTEGER NOT NULL CHECK(tier BETWEEN 0 AND 3), metric_ms REAL, hbm_gbps REAL,
    vgprs INTEGER, text_bytes INTEGER, parity_ok INTEGER, status TEXT NOT NULL,
    failure_reason TEXT NOT NULL
)'''
COLUMNS = ('run_id', 'timestamp', 'parent_sha', 'candidate_sha', 'worker_id', 'model_id',
           'task_id', 'tier', 'metric_ms', 'hbm_gbps', 'vgprs', 'text_bytes',
           'parity_ok', 'status', 'failure_reason')
RECENT = ' ORDER BY rowid DESC LIMIT ?'
TAGS = frozenset(('HBM_BOUND', 'VGPR_CAPPED', 'L1I_BOXED', 'LOW_WG_STALL', 'BAR0_WAIT', 'AQL_GAP', 'HOST_BOUND',
                  'LAUNCH_BOUND', 'GEMV_STREAM', 'HC_EPILOGUE', 'ALLREDUCE', 'ROUTER', 'ATTN_MIXER', 'GDN_MIXER',
                  'MOE_FFN', 'ENGRAM'))
PLATEAU = 5


def migrate(db):
    db.execute(SCHEMA)
    if 'valid' not in {r[1] for r in db.execute('PRAGMA table_info(runs)')}:
        db.execute('ALTER TABLE runs ADD COLUMN valid INTEGER NOT NULL DEFAULT 1 CHECK(valid IN (0,1))')
    db.execute('CREATE INDEX IF NOT EXISTS runs_task ON runs(task_id)')
    db.execute('''CREATE TABLE IF NOT EXISTS evidence (
        run_id TEXT NOT NULL, tag TEXT NOT NULL, baseline_ms REAL NOT NULL,
        architecture TEXT NOT NULL, pattern TEXT NOT NULL,
        PRIMARY KEY(run_id, tag), FOREIGN KEY(run_id) REFERENCES runs(run_id))''')
    db.execute('''CREATE TABLE IF NOT EXISTS completions (
        task_id TEXT PRIMARY KEY NOT NULL, timestamp TEXT NOT NULL, head_sha TEXT NOT NULL)''')
    # Per-stage wall seconds: judge stages keyed by the judge run, loop stages keyed by the attempt.
    db.execute('''CREATE TABLE IF NOT EXISTS stage_times (
        run_id TEXT NOT NULL, stage TEXT NOT NULL, seconds REAL NOT NULL CHECK(seconds >= 0),
        PRIMARY KEY(run_id, stage))''')
    # Measured baselines of an unchanged commit, reused instead of re-measuring it: key names the gate and its
    # inputs (e.g. 'tier1:<op>:<args digest>'), so a different operator, shape set or toolchain never collides.
    db.execute('''CREATE TABLE IF NOT EXISTS baselines (
        sha TEXT NOT NULL, key TEXT NOT NULL, metric_ms REAL NOT NULL CHECK(metric_ms > 0), timestamp TEXT NOT NULL,
        PRIMARY KEY(sha, key))''')
    db.execute('''CREATE TABLE IF NOT EXISTS loop_attempts (
        attempt_id TEXT PRIMARY KEY NOT NULL, timestamp TEXT NOT NULL, task_id TEXT NOT NULL,
        worker_id TEXT NOT NULL, parent_sha TEXT NOT NULL, outcome TEXT NOT NULL, stages_json TEXT NOT NULL)''')


def readonly(state_dir):
    path = (Path(state_dir) / 'vj_opt.db').resolve()
    if not path.is_file():
        return None
    db = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=30)
    db.row_factory = sqlite3.Row
    return closing(db)


def tables(db):
    return {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def history(state_dir: Path, task_id: str, *, failures_only=False, limit=5):
    handle = readonly(state_dir)
    if handle is None:
        return []
    with handle as db:
        cols = {r[1] for r in db.execute('PRAGMA table_info(runs)')}
        if not cols:
            return []  # Attestation can initialize the database first.
        where = 'WHERE task_id = ?' + (' AND valid = 1' if 'valid' in cols else '')
        where += " AND status != 'PASS'" if failures_only else ''
        return list(db.execute('SELECT * FROM runs ' + where + RECENT, (task_id, limit)))


def plateau(state_dir, task_id):
    rows = history(state_dir, task_id, limit=PLATEAU)
    return len(rows) == PLATEAU and all(row['status'] != 'PASS' for row in rows)


def retrieve(state_dir, tags, limit=3):
    """Top explicitly evidenced, parity-checked gfx906 wins for the given stall tags."""
    tags = sorted(set(tags))
    if set(tags) - TAGS:
        raise ValueError('unknown stall tag')
    handle = readonly(state_dir) if tags else None
    if handle is None:
        return []
    with handle as db:
        if 'evidence' not in tables(db) or 'valid' not in {r[1] for r in db.execute('PRAGMA table_info(runs)')}:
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
                wins.append(dict(row))
                seen.add(row['run_id'])
                if len(wins) == limit:
                    break
        return wins


def completed(state_dir):
    """Task ids a human attested as independently verified (never inferred from PASS rows)."""
    handle = readonly(state_dir)
    if handle is None:
        return set()
    with handle as db:
        if 'completions' not in tables(db):
            return set()
        return {row[0] for row in db.execute('SELECT task_id FROM completions')}


def attest(state_dir: Path, task_id: str, head_sha: str):
    Path(state_dir).mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(Path(state_dir) / 'vj_opt.db', timeout=30)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        migrate(db)
        db.execute('INSERT OR REPLACE INTO completions VALUES (?,?,?)',
                   (task_id, datetime.now(timezone.utc).isoformat(timespec='seconds'), head_sha))


@contextmanager
def atomic_text(path: Path):
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix='.' + path.name + '.')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as stream:
            yield stream
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def export(db, kb_dir, seed):
    kb_dir.mkdir(parents=True, exist_ok=True)
    with atomic_text(kb_dir / 'EXPERIMENT_LEDGER.tsv') as stream:
        writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
        writer.writerow((*COLUMNS, 'valid'))
        writer.writerows(db.execute('SELECT ' + ','.join(COLUMNS) + ',valid FROM runs WHERE valid=1' + RECENT, (40,)))
    dead = db.execute("SELECT timestamp,task_id,substr(candidate_sha,1,12),status,failure_reason "
                      "FROM runs WHERE valid=1 AND status IN ('PARITY_FAIL','NO_SPEEDUP')" + RECENT, (12,))
    with atomic_text(kb_dir / 'DEAD_ENDS.md') as stream:
        stream.write(seed.read_text(encoding='utf-8').rstrip() if seed.is_file() else '# Dead ends')
        stream.write('\n\n## Recent measured dead ends\n\n')
        for stamp, task, sha, outcome, reason in dead:
            clean = lambda text: ' '.join(text.split())[:180].replace('`', "'")
            stream.write(f'- {stamp[:10]} `{clean(task)}` `{sha}` {outcome}: {clean(reason)}\n')


def record(state_dir: Path, kb_dir: Path, seed: Path, *, status: int, **fields):
    row = dict.fromkeys(COLUMNS)
    row.update(fields, run_id=uuid4().hex, status=STATUSES[status],
               timestamp=datetime.now(timezone.utc).isoformat(timespec='seconds'))
    state_dir.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(state_dir / 'vj_opt.db', timeout=30)) as db:
        with db:
            db.execute('BEGIN IMMEDIATE')
            migrate(db)
            db.execute('INSERT INTO runs (' + ','.join(COLUMNS) + ') VALUES (' + ','.join('?' for _ in COLUMNS) + ')',
                       tuple(row[k] for k in COLUMNS))
        with db:
            db.execute('BEGIN IMMEDIATE')
            export(db, kb_dir, seed)
    return row['run_id']


def record_stages(state_dir: Path, run_id: str, stages: dict):
    """Judge stage wall seconds for one judge run (build, tests, tier1, review, tier3, ...)."""
    if not stages:
        return
    with closing(sqlite3.connect(Path(state_dir) / 'vj_opt.db', timeout=30)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        migrate(db)
        db.executemany('INSERT OR REPLACE INTO stage_times VALUES (?,?,?)',
                       [(run_id, k, round(float(v), 3)) for k, v in stages.items()])


def cached_baseline(state_dir: Path, sha: str, key: str):
    """metric_ms measured earlier for this exact commit and gate key, or None."""
    handle = readonly(state_dir)
    if handle is None:
        return None
    with handle as db:
        if 'baselines' not in tables(db):
            return None
        row = db.execute('SELECT metric_ms FROM baselines WHERE sha=? AND key=?', (sha, key)).fetchone()
        return float(row[0]) if row else None


def store_baseline(state_dir: Path, sha: str, key: str, metric_ms: float):
    if not (isinstance(metric_ms, (int, float)) and math.isfinite(metric_ms) and metric_ms > 0) or len(sha) < 40:
        raise ValueError('baseline needs a full commit sha and a positive finite metric')
    Path(state_dir).mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(Path(state_dir) / 'vj_opt.db', timeout=30)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        migrate(db)
        db.execute('INSERT OR REPLACE INTO baselines VALUES (?,?,?,?)',
                   (sha, key, float(metric_ms), datetime.now(timezone.utc).isoformat(timespec='seconds')))


def record_attempt(state_dir: Path, task_id: str, worker_id: str, parent_sha: str, outcome: str, stages: dict):
    """One vj_loop attempt: worker, fast gates, judge, promotion check and total wall seconds."""
    attempt_id = uuid4().hex
    with closing(sqlite3.connect(Path(state_dir) / 'vj_opt.db', timeout=30)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        migrate(db)
        db.execute('INSERT INTO loop_attempts VALUES (?,?,?,?,?,?,?)',
                   (attempt_id, datetime.now(timezone.utc).isoformat(timespec='seconds'), task_id, worker_id,
                    parent_sha, outcome, json.dumps({k: round(float(v), 3) for k, v in stages.items()}, sort_keys=True)))
    return attempt_id


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--state-dir', type=Path, default=Path('state'))
    ap.add_argument('--kb-dir', type=Path, default=Path('docs/kb'))
    ap.add_argument('--seed', type=Path, default=Path(__file__).resolve().parents[1] / 'docs/kb/DEAD_ENDS_SEED.md')
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--invalidate', metavar='RUN_ID')
    group.add_argument('--evidence', metavar='RUN_ID')
    ap.add_argument('--tag', choices=sorted(TAGS))
    ap.add_argument('--baseline-ms', type=float)
    ap.add_argument('--architecture')
    ap.add_argument('--pattern')
    args = ap.parse_args()
    try:
        path = args.state_dir / 'vj_opt.db'
        if not path.is_file():
            raise ValueError('ledger does not exist')
        with closing(sqlite3.connect(path, timeout=30)) as db:
            db.execute('BEGIN IMMEDIATE')
            migrate(db)
            if args.invalidate:
                if db.execute('UPDATE runs SET valid=0 WHERE run_id=?', (args.invalidate,)).rowcount != 1:
                    raise ValueError('unknown run id')
                export(db, args.kb_dir, args.seed)
            else:
                if (not args.tag or args.baseline_ms is None or not math.isfinite(args.baseline_ms)
                        or args.baseline_ms <= 0 or args.architecture != 'gfx906' or not args.pattern
                        or len(args.pattern.encode()) > 240 or '\n' in args.pattern):
                    raise ValueError('evidence requires a tag, positive baseline, gfx906 and compact pattern')
                row = db.execute('SELECT status,metric_ms,parity_ok,valid FROM runs WHERE run_id=?', (args.evidence,)).fetchone()
                if not row or row[0] != 'PASS' or row[1] is None or not math.isfinite(row[1]) or row[1] <= 0 or row[1] >= args.baseline_ms or row[2] != 1 or row[3] != 1:
                    raise ValueError('evidence requires a valid parity-checked measured improvement')
                db.execute('INSERT OR REPLACE INTO evidence VALUES (?,?,?,?,?)',
                           (args.evidence, args.tag, args.baseline_ms, args.architecture, args.pattern))
            db.commit()
    except (ValueError, sqlite3.Error, OSError) as exc:
        ap.exit(4, f'vj_opt_store: {exc}\n')


if __name__ == '__main__':
    main()
