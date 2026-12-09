"""Local experiment history shared by the standalone optimization tools."""

import csv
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


def history(state_dir: Path, task_id: str, *, failures_only=False, limit=5):
    path = state_dir / 'vj_opt.db'
    if not path.is_file():
        return []
    where = 'WHERE task_id = ?' + (" AND status != 'PASS'" if failures_only else '')
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=30)) as db:
        db.row_factory = sqlite3.Row
        return list(db.execute('SELECT * FROM runs ' + where + RECENT, (task_id, limit)))


@contextmanager
def atomic_text(path: Path):
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix='.' + path.name + '.')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as stream:
            yield stream
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def record(state_dir: Path, kb_dir: Path, seed: Path, *, status: int, **fields):
    row: dict[str, object] = dict.fromkeys(COLUMNS)
    row.update(fields, run_id=uuid4().hex, status=STATUSES[status],
               timestamp=datetime.now(timezone.utc).isoformat(timespec='seconds'))
    state_dir.mkdir(parents=True, exist_ok=True)
    kb_dir.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(state_dir / 'vj_opt.db', timeout=30)) as db:
        db.execute(SCHEMA)
        db.execute('CREATE INDEX IF NOT EXISTS runs_task ON runs(task_id)')
        with db:
            db.execute('INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                       tuple(row[k] for k in COLUMNS))
        # Use a second transaction so export failures never erase results, while
        # concurrent writers cannot render a newer view and then overwrite it.
        with db:
            db.execute('BEGIN IMMEDIATE')
            with atomic_text(kb_dir / 'EXPERIMENT_LEDGER.tsv') as stream:
                writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
                writer.writerow(COLUMNS)
                writer.writerows(db.execute('SELECT * FROM runs' + RECENT, (40,)))
            dead = db.execute("SELECT timestamp,task_id,substr(candidate_sha,1,12),status,failure_reason "
                              "FROM runs WHERE status IN ('PARITY_FAIL','NO_SPEEDUP')" + RECENT, (12,))
            with atomic_text(kb_dir / 'DEAD_ENDS.md') as stream:
                stream.write(seed.read_text(encoding='utf-8').rstrip() if seed.is_file() else '# Dead ends')
                stream.write('\n\n## Recent measured dead ends\n\n')
                for stamp, task, sha, outcome, reason in dead:
                    clean = lambda text: ' '.join(text.split())[:180].replace('`', "'")
                    stream.write(f'- {stamp[:10]} `{clean(task)}` `{sha}` {outcome}: {clean(reason)}\n')
    return row['run_id']
