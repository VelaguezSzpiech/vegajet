"""One disposable worker per patch. No oracle values, files, shell or external tools."""
import ctypes as c
import json
import os
import resource
import sqlite3 as sql
import sys


def seal():
    resource.setrlimit(resource.RLIMIT_AS, (128 << 20,)*2)
    resource.setrlimit(resource.RLIMIT_CORE, (0,0))
    resource.setrlimit(resource.RLIMIT_CPU, (2,2))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0,0))
    lib = c.CDLL('libseccomp.so.2')
    lib.seccomp_init.restype = c.c_void_p
    ctx = c.c_void_p(lib.seccomp_init(0x80000000))  # KILL_PROCESS
    if not ctx:
        raise RuntimeError('seccomp init')
    for name in 'write exit exit_group brk mmap munmap mprotect mremap madvise futex clock_gettime rt_sigreturn'.split():
        nr = lib.seccomp_syscall_resolve_name(name.encode())
        if nr < 0 or lib.seccomp_rule_add(ctx, 0x7fff0000, nr, 0):
            raise RuntimeError(name)
    if lib.seccomp_load(ctx):
        raise RuntimeError('seccomp unavailable')


FUNCTIONS = set('sum min max count avg abs coalesce ifnull lag lead rank dense_rank row_number first_value last_value nth_value round'.split())


def database(file, data):
    db = sql.connect(':memory:', cached_statements=0)
    db.execute('pragma temp_store=memory')
    db.execute('pragma trusted_schema=off')
    table = 'stage' if file == 'report.sql' else 'events'
    fields = 'acct integer,m integer' if table == 'stage' else 'acct integer,seq integer,v integer'
    db.execute(f'create table {table}({fields})')
    db.executemany(f'insert into {table} values ('+','.join('?' for _ in fields.split(','))+')', data)
    db.execute('pragma query_only=on')
    for key, limit in [('LENGTH',32768),('SQL_LENGTH',8192),('COLUMN',32),('EXPR_DEPTH',64),
                       ('COMPOUND_SELECT',8),('VDBE_OP',20000),('ATTACHED',0),('VARIABLE_NUMBER',0)]:
        db.setlimit(getattr(sql,'SQLITE_LIMIT_'+key),limit)

    def authorize(op, a, b, schema, source):
        if (op == sql.SQLITE_SELECT or (op == sql.SQLITE_READ and a == table)
                or (op == sql.SQLITE_FUNCTION and b.lower() in FUNCTIONS)):
            return sql.SQLITE_OK
        return sql.SQLITE_DENY

    db.set_authorizer(authorize)
    budget = iter(range(500))
    db.set_progress_handler(lambda: int(next(budget,None) is None),1000)
    return db


if __name__ == '__main__':
    patch, cases = json.loads(sys.stdin.buffer.read(1 << 20))
    jobs = [(database(f,data),patch[f]) for f,data in cases]
    seal()  # No SQL from the patch is parsed before the filter is active.
    output = []
    for db, query in jobs:
        try:
            rows = db.execute(query).fetchmany(10)
            if len(rows) > 8 or any(type(v) is not int for row in rows for v in row):
                rows = None
        except (sql.Error, ValueError, OverflowError, MemoryError):
            rows = None
        output.append(rows)
    print(json.dumps(output), flush=True)
    os._exit(0)  # Skip CPython's signal-handler restoration after sealing.
