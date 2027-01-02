"""Pinned Q08 repair. No HTTP without explicit opt-in and independent tensor pins."""
import argparse
from contextlib import contextmanager, ExitStack
import ctypes
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import stat
import time
from urllib import error, parse, request

from layout import (BASE, BASE_SHA, BIN_SHA, OLD, REPO, REV, SHARDS, TSV_SHA, WORK,
                    file_sha, layout, require, sha, sources, strict_json, verify_old)

DEST = 'hy4.1-flash-unbound-q8-full-' + REV


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':')) + '\n').encode()


def read_pins(data, expected, rows):
    require(sha(data) == expected, 'untrusted tensor manifest')
    doc = strict_json(data)
    pins = doc['tensors']
    require(isinstance(pins, dict) and canonical(doc) == canonical(dict(revision=REV, shards=SHARDS, tensors=pins)) and
            set(pins) == {r['name'] for r in rows}, 'stale tensor manifest')
    for r in rows:
        digest = pins[r['name']]
        require(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest) and
                (r['size'] != r['prefix'] or digest == r['prefix_sha256']), r['name'])
    return pins


@contextmanager
def verified_inputs(folder, rows):
    """Hold the same read-only descriptors from whole-object hashing through assembly."""
    def stamp(st):
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns

    with ExitStack() as stack:
        require(stat.S_ISDIR(folder.lstat().st_mode), 'unsafe source folder')
        files = {}
        stamps = {}
        def opened(name):
            path = folder / name
            stream = stack.enter_context(open(path, 'rb', opener=lambda p, flags:
                os.open(p, flags | os.O_NOFOLLOW | os.O_NONBLOCK)))
            st = os.fstat(stream.fileno())
            require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1, 'unsafe source file')
            stamps[path] = (stream, stamp(st))
            return stream

        def stable():
            for path, (stream, before) in stamps.items():
                require(stamp(os.fstat(stream.fileno())) == before == stamp(path.lstat()),
                        'source changed: ' + path.name)

        # Cooperate with campaign/q08_source.py without creating a lock or opening partials.
        if os.path.lexists(folder / '.lock'):
            lock = opened('.lock')
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        for s in SHARDS:
            name = Path(s['path']).name
            require(not os.path.lexists(folder / (name + '.partial')), 'unfinished source')
            stream = opened(name)
            require(os.fstat(stream.fileno()).st_size == s['size'], 'wrong shard extent')
            files[s['path']] = stream

        pins = {}
        for i, s in enumerate(SHARDS, 1):
            f = files[s['path']]
            h = hashlib.sha256()
            def consume(end, tensor=None):
                require(f.tell() <= end, 'overlap')
                while f.tell() < end:
                    data = f.read(min(1 << 20, end - f.tell()))
                    require(data, 'short shard')
                    h.update(data)
                    if tensor is not None:
                        tensor.update(data)
            for r in sorted((r for r in rows if r['shard'] == i), key=lambda r: r['source']):
                require(0 < r['prefix'] <= r['size'] and r['source'] + r['size'] <= s['size']
                        and r['name'] not in pins, 'invalid source slice')
                consume(r['source'])
                t = hashlib.sha256()
                consume(r['source'] + r['prefix'], t)
                require(t.hexdigest() == r['prefix_sha256'], r['name'])
                consume(r['source'] + r['size'], t)
                pins[r['name']] = t.hexdigest()
            consume(s['size'])
            require(not f.read(1) and h.hexdigest() == s['sha256'], 'source SHA-256 mismatch')
        require(len(pins) == len(rows), 'missing source slices')
        stable()

        def read(s, start, count):
            bounds(start, count, s['size'])
            body = os.pread(files[s['path']].fileno(), count, start)
            require(len(body) == count, 'short local slice')
            return body

        yield pins, read, stable


def local_pins(folder, rows):
    """One read-only pass over independently obtained full GGUFs. No HTTP."""
    with verified_inputs(folder, rows) as (pins, _, _):
        return canonical(dict(revision=REV, shards=SHARDS, tensors=pins))


def unique(headers, name):
    values = headers.get_all(name, [])
    require(len(values) == 1, 'missing/duplicate ' + name)
    return values[0]


class Linked(request.HTTPRedirectHandler):
    def __init__(self, shard):
        self.shard = shard
        self.checked = False

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = parse.urlsplit(newurl)
        require(url.scheme == 'https' and url.port in (None, 443) and url.username is None
                and url.hostname and (url.hostname == 'huggingface.co' or
                url.hostname.endswith(('.huggingface.co', '.hf.co'))), 'unsafe CDN redirect')
        if not self.checked:
            require(unique(headers, 'X-Repo-Commit') == REV and
                    unique(headers, 'X-Linked-Size') == str(self.shard['size']) and
                    unique(headers, 'X-Linked-Etag') in (self.shard['sha256'], '"'+self.shard['sha256']+'"'),
                    'source identity')
            self.checked = True
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def bounds(start, count, size):
    require(type(start) is type(count) is type(size) is int and
            0 < count <= 32 << 20 and 0 <= start <= size - count, 'range bounds')


def response(h, start, count, size):
    bounds(start, count, size)
    require(h.status == 206 and unique(h.headers, 'Content-Range') ==
            f'bytes {start}-{start+count-1}/{size}' and
            unique(h.headers, 'Content-Length') == str(count) and
            not h.headers.get_all('Transfer-Encoding') and
            h.headers.get_all('Content-Encoding', ['identity']) == ['identity'], 'invalid HTTP range')
    data = h.read(count + 1)
    if len(data) < count:
        raise http.client.IncompleteRead(data, count-len(data))
    require(len(data) == count, 'oversized body')
    return data


def once(s, start, count):
    link = Linked(s)
    opener = request.build_opener(link)
    req = request.Request(f'https://huggingface.co/{REPO}/resolve/{REV}/{s["path"]}',
                          headers={'Range': f'bytes={start}-{start+count-1}', 'Accept-Encoding': 'identity'})
    with opener.open(req, timeout=60) as h:
        require(link.checked, 'missing pinned LFS identity')
        return response(h, start, count, s['size'])


def get(s, start, count, transport=once, sleep=time.sleep):
    bounds(start, count, s['size'])
    for attempt in range(5):
        try:
            body = transport(s, start, count)
            require(isinstance(body, bytes) and len(body) == count, 'wrong body length')
            return body
        except error.HTTPError as e:
            e.close()
            if e.code not in (408, 429, 500, 502, 503, 504) or attempt == 4:
                raise
        except (TimeoutError, ConnectionError, error.URLError, http.client.IncompleteRead):
            if attempt == 4:
                raise
        sleep(2 ** attempt)


def syncdir(p):
    fd = os.open(p, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def private(p, directory=False):
    st = p.lstat()
    require(st.st_uid == os.getuid() and st.st_mode & 0o077 == 0 and
            (stat.S_ISDIR(st.st_mode) if directory else stat.S_ISREG(st.st_mode) and st.st_nlink == 1),
            'unsafe resume path: ' + p.name)


def write_new(p, data):
    with open(p, 'xb', opener=lambda path, flags: os.open(path, flags, 0o600)) as f:
        require(f.write(data) == len(data), 'short write')
        f.flush()
        os.fsync(f.fileno())
    syncdir(p.parent)


def assemble(stage, rows, pins, legacy, fetch=None):
    """Only a verified contiguous prefix is resumable. A torn last row is discarded."""
    binary = stage / 'overlay.bin'
    table = bytearray()
    aggregate = hashlib.sha256()
    size = sum(r['size'] for r in rows)
    if fetch is not None and not binary.exists():
        write_new(binary, b'')
    private(binary)
    mode = 'rb' if fetch is None else 'r+b'
    with binary.open(mode, buffering=0) as out, legacy.open('rb') as old:
        end = os.fstat(out.fileno()).st_size
        require(end == size if fetch is None else end <= size, 'wrong payload extent')
        for r in rows:
            name, at, n = r['name'], r['offset'], r['size']
            require(at == out.tell(), 'non-contiguous plan')
            old.seek(r['legacy'])
            prefix = old.read(r['prefix'])
            require(sha(prefix) == r['prefix_sha256'], 'legacy changed: ' + name)
            if at + n <= end:
                data = out.read(n)
            else:
                if at < end:
                    out.truncate(at)
                data = prefix
                if n != len(prefix):
                    data += fetch(SHARDS[r['shard']-1], r['source']+len(prefix), n-len(prefix))
            require(len(data) == n and data.startswith(prefix) and sha(data) == pins[name],
                    'payload mismatch: ' + name)
            if at + n > end:
                require(out.write(data) == n, 'short write')
                os.fsync(out.fileno())
            aggregate.update(data)
            table.extend(f"{r['base']}\t{n}\t{at}\t{pins[name]}\t{name}\n".encode())
    require(binary.stat().st_size == size and file_sha(binary) == aggregate.hexdigest(), 'disk verification')
    return bytes(table), aggregate.hexdigest()


def publish(stage, final):
    # Linux RENAME_NOREPLACE: never replace even an empty directory or a dangling link.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.renameat2(-100, os.fsencode(stage), -100, os.fsencode(final), 1):
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e))
    syncdir(final.parent)


def identity_for(rows, digest):
    return dict(schema=1, revision=REV, sources=SHARDS, pins=digest, layout=sha(canonical(rows)),
                base=BASE_SHA, historical=[TSV_SHA, BIN_SHA])


def verify_staged(rows, pins, digest):
    final = WORK / DEST
    private(final, True)
    require({p.name for p in final.iterdir()} == {'identity.json', 'overlay.bin', 'overlay.tsv', 'receipt.json'},
            'invalid staged inventory')
    for p in final.iterdir():
        private(p)
    identity = identity_for(rows, digest)
    require((final / 'identity.json').read_bytes() == canonical(identity), 'stale manifest')
    require(file_sha(BASE) == BASE_SHA, 'base mismatch')
    verify_old(rows)
    table, binary = assemble(final, rows, pins, OLD / 'overlay.bin')
    receipt = canonical(dict(**identity, binary=binary, table=sha(table), promoted=False))
    require((final / 'overlay.tsv').read_bytes() == table and
            (final / 'receipt.json').read_bytes() == receipt, 'stale receipt or table')
    return receipt


def repair(rows, pins, digest, local=None):
    final = WORK / DEST
    stage = WORK / ('.' + DEST + '.partial')
    require(not os.path.lexists(final), 'destination exists')
    require(WORK.resolve(strict=True) == WORK, 'unexpected work root')
    if local is not None:
        require(local.resolve(strict=True) not in (WORK, stage), 'source overlaps staging')
    lockfile = WORK / ('.' + DEST + '.lock')
    fd = os.open(lockfile, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'r+b') as lock, ExitStack() as inputs:
        private(lockfile)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not os.path.lexists(final), 'destination exists')
        read = get
        if local is not None:
            actual, read, stable = inputs.enter_context(verified_inputs(local, rows))
            require(actual == pins, 'local tensor manifest mismatch')
        identity = identity_for(rows, digest)
        if not os.path.lexists(stage):
            stage.mkdir(mode=0o700)
            write_new(stage / 'identity.json', canonical(identity))
            syncdir(WORK)
        private(stage, True)
        for p in stage.iterdir():
            private(p)
            require(p.name in ('identity.json', 'overlay.bin', 'overlay.tsv', 'receipt.json'), 'unknown artifact')
        require((stage / 'identity.json').read_bytes() == canonical(identity), 'stale resume')
        require(file_sha(BASE) == BASE_SHA, 'base mismatch')
        verify_old(rows)
        for s in SHARDS:
            require(sha(read(s, 0, 24 << 20)) == s['header_sha256'],
                    'remote header mismatch' if local is None else 'local header mismatch')
        table, binary = assemble(stage, rows, pins, OLD / 'overlay.bin', read)
        receipt = canonical(dict(**identity, binary=binary, table=sha(table), promoted=False))
        for name, data in [('overlay.tsv', table), ('receipt.json', receipt)]:
            p = stage / name
            if not p.exists():
                write_new(p, data)
            require(p.read_bytes() == data, 'stale ' + name)
        if local is not None:
            stable()
        publish(stage, final)
        return receipt


def main(argv=None):
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('metadata', type=Path)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument('--local-shards', type=Path, help='offline: emit trusted tensor hashes to stdout')
    modes.add_argument('--download-revision', choices=[REV])
    modes.add_argument('--assemble-local', type=Path, metavar='DIR',
                       help='offline: assemble from complete pinned shard basenames in DIR')
    p.add_argument('--revision', choices=[REV], help='required only for --assemble-local')
    modes.add_argument('--verify-staged', action='store_true', help='offline: revalidate published staging only')
    p.add_argument('--pins', type=Path)
    p.add_argument('--pins-sha256')
    a = p.parse_args(argv)
    if (a.assemble_local is not None) != (a.revision is not None):
        p.error('--assemble-local and --revision must be supplied together')
    sources(strict_json(a.metadata.read_bytes()))
    rows = layout()
    if a.local_shards:
        require(a.pins is None and a.pins_sha256 is None, 'unexpected tensor pins')
        return local_pins(a.local_shards, rows)
    require(a.pins and a.pins_sha256, 'independent tensor hashes required')
    pins = read_pins(a.pins.read_bytes(), a.pins_sha256, rows)
    if a.verify_staged:
        return verify_staged(rows, pins, a.pins_sha256)
    return repair(rows, pins, a.pins_sha256, a.assemble_local)


if __name__ == '__main__':
    print(main().decode(), end='')
