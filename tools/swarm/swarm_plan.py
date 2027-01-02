# SPDX-License-Identifier: AGPL-3.0-only
"""Private, opt-in coordination documents for local swarm workers. No model calls."""

import json
import os
import re
import sqlite3
import stat
import sys
import uuid
from contextlib import closing, contextmanager
from pathlib import Path
from types import SimpleNamespace

from plan_fugue import (MAX_SNAPSHOT, MAX_TEXT, Order, PlanError, checked_text,
                        join, remove, require, unpack, valid_id, wire)


def register(sub):
    p = sub.add_parser('plan', help='edit a private, shared swarm plan (CPU only)')
    p.add_argument('name', help='local plan name, e.g. sprint-1')
    cmd = p.add_subparsers(dest='operation', required=True)
    cmd.add_parser('init', help='create a new plan for this run')
    add = cmd.add_parser('add', help='insert one text block from stdin (default: append)')
    anchor = add.add_mutually_exclusive_group()
    anchor.add_argument('--after', metavar='ID', help='anchor from show --ids')
    anchor.add_argument('--start', action='store_true', help='insert at the beginning')
    for op, description in [('delete', 'remove a block by stable id'),
                            ('replace', 'replace a block with text from stdin')]:
        cmd.add_parser(op, help=description).add_argument('id')
    cmd.add_parser('show', help='render the current plan').add_argument(
        '--ids', action='store_true', help='JSON array of visible {id, text} objects')
    cmd.add_parser('export', help='write a private, complete snapshot to stdout')
    cmd.add_parser('merge', help='merge a complete snapshot from stdin; seed if absent')
    p.set_defaults(func=run)


def storage(name, create):
    require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,62}', name), 'invalid plan name')
    base = Path(os.environ.get('XDG_STATE_HOME') or Path.home() / '.local' / 'state')
    root = Path(os.environ.get('VEGAJET_PLAN_DIR') or base / 'vegajet' / 'swarm-plans')
    require(root.is_absolute() and not root.is_symlink(), 'use an absolute private plan directory')
    root = root.resolve()
    require(not any((p / '.git').exists() for p in (root, *root.parents)),
            'keep the private plan directory outside git checkouts')
    if create:
        root.mkdir(parents=True, mode=0o700, exist_ok=True)
    require(root.is_dir(), 'no local plan; init or merge a snapshot first')
    perm = root.stat()
    require(perm.st_uid == os.getuid() and perm.st_mode & 0o077 == 0,
            'plan directory must be owner-only (0700)')
    path = root / (name + '.sqlite')
    flags = os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK | (os.O_CREAT if create else 0)
    try:
        fd = os.open(path, flags, 0o600)
    except FileNotFoundError:
        raise PlanError('no local plan; init or merge a snapshot first') from None
    try:
        mode = os.fstat(fd)
        require(stat.S_ISREG(mode.st_mode) and mode.st_uid == os.getuid() and
                not mode.st_mode & 0o077 and mode.st_nlink == 1,
                'plan database must be a private regular file')
    finally:
        os.close(fd)
    return path


@contextmanager
def transaction(path, write, create=False):
    # SQLite's rollback journal commits identity/counter and tree together. Concurrent
    # same-host processes share a writer; disconnected replicas sync via snapshots.
    with closing(sqlite3.connect(path, timeout=15, isolation_level=None)) as db:
        db.execute('PRAGMA synchronous=FULL')
        db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
        if create:
            db.execute('CREATE TABLE IF NOT EXISTS plan ('
                       'singleton INTEGER PRIMARY KEY CHECK(singleton=1), '
                       'actor TEXT NOT NULL, seq INTEGER NOT NULL, snapshot BLOB NOT NULL)')
        yield db
        db.commit()  # close without commit rolls back on ANY exception


def read_input(limit):
    data = sys.stdin.buffer.read(limit + 1)
    require(len(data) <= limit, 'input is too large')
    return data


def execute(args, *, supplied_text=None):
    op = args.operation
    # Slow stdin may be a disconnected peer or a pipe: never hold a writer lock for it.
    imported = None
    text = None
    if op == 'merge':
        imported = unpack(read_input(MAX_SNAPSHOT))
        Order(imported[1])  # peers must send a complete dependency-closed snapshot
    if op in ('add', 'replace'):
        text = checked_text(supplied_text if supplied_text is not None else
                            read_input(MAX_TEXT).decode('utf-8'))
    create = op in ('init', 'merge')
    path = storage(args.name, create)
    write = op not in ('export', 'show')
    with transaction(path, write, create) as db:
        row = db.execute('SELECT actor,seq,snapshot FROM plan WHERE singleton=1').fetchone()
        if row is None:
            require(create, 'no local plan; init or merge a snapshot first')
            actor, seq = uuid.uuid4().hex, 0
            doc, nodes = imported if imported is not None else (uuid.uuid4().hex, {})
        else:
            require(op != 'init', 'plan already exists; choose a fresh name')
            actor, seq, snapshot = row
            doc, nodes = unpack(snapshot)
        output = None
        if op == 'merge':
            require(doc == imported[0], 'different document; use a fresh local name')
            nodes = join(nodes, imported[1])
            # A restored local database can learn about its own later edits.
            seq = max([seq] + [int(k[-8:], 16) for k in nodes if k.startswith(actor + ":")])
            Order(nodes)  # invalid merge never commits even a partial update
        elif op == 'export':
            return wire(doc, nodes)
        elif op == 'show':
            visible = Order(nodes).visible()
            if args.ids:
                output = json.dumps([{'id': k, 'text': nodes[k].text} for k in visible],
                                    ensure_ascii=False)
            else:
                output = '\n'.join(nodes[k].text for k in visible)
        elif op in ('add', 'replace'):
            tree = Order(nodes)
            if op == 'replace':
                left = args.id
            elif args.start or args.after is not None:
                left = args.after
            else:
                visible = tree.visible()
                left = visible[-1] if visible else None
            seq += 1
            key = f'{actor}:{seq:08x}'
            require(valid_id(key), 'replica counter exhausted; start a new plan')
            nodes[key] = tree.insert(key, text, left)
            if op == 'replace':
                remove(nodes, args.id)
            output = key
        elif op == 'delete':
            remove(nodes, args.id)
        if write:
            db.execute('INSERT OR REPLACE INTO plan VALUES(1,?,?,?)', (actor, seq, wire(doc, nodes)))
        return output.encode('utf-8') if output is not None else None


def check_existing(name):
    execute(SimpleNamespace(name=name, operation='export'))


def append_receipt(name, text):
    args = SimpleNamespace(name=name, operation='add', after=None, start=False)
    return execute(args, supplied_text=text).decode('ascii')


def run(args):
    try:
        output = execute(args)
        if output is not None:
            # Snapshot size is exact; don't append a byte beyond the specified wire limit.
            sys.stdout.buffer.write(output + (b'' if args.operation == 'export' else b'\n'))
        return 0
    except PlanError as exc:
        print(f'swarm plan: {exc}', file=sys.stderr)
    except (OSError, sqlite3.Error, UnicodeError, RecursionError, ValueError):
        # Do not echo private text, local paths or database contents on parse/IO errors.
        print('swarm plan: invalid input or private storage unavailable', file=sys.stderr)
    return 2
