"""Cooperative, fail-closed lineage gate for offline VJIDX001 working packs."""
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

LANE = Path(__file__).resolve().parent
KD = 'scale-kd'
STAGES = ('refit', 'gain', 'qronos', 'piso', KD)


def digest(data):
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Entry:
    offset: int
    size: int
    rows: int
    cols: int
    group: int
    fmt: int
    disk: int
    flags: int

    def check_w4(self):
        if (self.fmt != 1 or self.group != 32 or self.flags != 2 or not self.rows
                or not self.cols or self.cols % 32 or self.size != self.rows*self.cols//32*18):
            raise ValueError('expected converted, base VJ_Q4_DOT8 g32')

    @property
    def qbytes(self):
        return self.rows*self.cols//2


def role(name):
    if name == 'head.weight':
        return 'head'
    if '.ffn.shared_experts.' in name:
        return 'shared_experts'
    for r in ('wq_b', 'wo_b'):
        if name.endswith('.attn.' + r + '.weight'):
            return r
    raise ValueError('not an F6 W4 target: ' + name)


class Pack:
    def __init__(self, directory):
        self.root = Path(directory).resolve()
        self.data = self.root/'pack-0000.vjdata'
        self.sidecar = self.root/'pack_lineage.json'
        raw = (self.root/'pack.idx').read_bytes()
        self.idx_hash = digest(raw)
        magic, version, count, size = struct.unpack_from('<8sIQQ', raw)
        if (magic, version, size) != (b'VJIDX001', 1, self.data.stat().st_size):
            raise ValueError('need single-shard VJIDX001 v1 with matching file length')
        self.entries = {}
        pos, end = 28, 0
        for _ in range(count):
            n, = struct.unpack_from('<I', raw, pos)
            pos += 4
            name = raw[pos:pos+n].decode()
            pos += n
            e = Entry(*struct.unpack_from('<4Q4I', raw, pos))
            pos += 48
            if not name or name in self.entries or e.offset != end or not e.size:
                raise ValueError('duplicate, empty, overlapping or noncontiguous index')
            end += e.size
            self.entries[name] = e
        if pos != len(raw) or end != size:
            raise ValueError('bad index extent')

    def read_rows(self, name, first=0, rows=None):
        e = self.entries[name]
        e.check_w4()
        rows = e.rows-first if rows is None else rows
        if first < 0 or rows < 1 or first+rows > e.rows:
            raise ValueError('invalid row range')
        with self.data.open('rb') as f:
            def plane(start, stride):
                f.seek(start + first*stride)
                data = f.read(rows*stride)
                if len(data) != rows*stride:
                    raise EOFError('short plane')
                return data
            return plane(e.offset, e.cols//2), plane(e.offset+e.qbytes, e.cols//16)

    def _local(self):
        if (not self.root.is_relative_to(LANE) or self.data.is_symlink()
                or self.data.stat().st_nlink != 1 or self.sidecar.is_symlink()):
            raise PermissionError('only private copies inside the workspace are writable')

    def initialize(self):
        """Explicit bootstrap for known pre-healing packs only. Never auto-reset."""
        self._local()
        with self.sidecar.open('x') as f:
            json.dump({'version': 1, 'index_sha256': self.idx_hash, 'tensors': {}}, f)

    def _load(self):
        obj = json.loads(self.sidecar.read_text())
        if (obj['version'] != 1 or obj['index_sha256'] != self.idx_hash
                or digest((self.root/'pack.idx').read_bytes()) != self.idx_hash
                or 'pending' in obj or not isinstance(obj['tensors'], dict)):
            raise ValueError('stale or pending pack lineage')
        for name, rec in obj['tensors'].items():
            history = rec['fit_lineage']
            if name not in self.entries or rec['role'] != role(name) or not history:
                raise ValueError('invalid tensor lineage')
            for i, step in enumerate(history):
                if (step['stage'] not in STAGES or (i and
                        (history[i-1]['after'] != step['before'] or
                         (history[i-1]['stage'] == KD and step['stage'] != KD)))):
                    raise ValueError('broken fit history')
        return obj

    def _publish(self, obj):
        with tempfile.NamedTemporaryFile('w', dir=self.root, delete=False) as f:
            json.dump(obj, f, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, self.sidecar)
        fd = os.open(self.root, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def require_refit_allowed(self, *, names=None, roles=None):
        """No selectors = whole-pack refit. Selectors are a union."""
        obj = self._load()
        names = None if names is None else set(names)
        roles = None if roles is None else set(roles)
        if names is not None and (not names or names - self.entries.keys()):
            raise ValueError('unknown or empty tensor selection')
        if roles is not None and (not roles or roles - {'head','shared_experts','wo_b','wq_b'}):
            raise ValueError('unknown or empty role selection')
        for name, rec in obj['tensors'].items():
            if ((names is None and roles is None) or name in (names or ())
                    or rec['role'] in (roles or ())):
                if any(step['stage'] == KD for step in rec['fit_lineage']):
                    raise PermissionError('refit would erase KD: ' + name)

    def verify(self, candidate=None):
        """Compare against trusted parent lineage, even if candidate lost its sidecar."""
        target = self if candidate is None else candidate
        for name, rec in self._load()['tensors'].items():
            if rec['role'] != role(name) or self.entries[name] != target.entries[name]:
                raise ValueError('changed role or tensor geometry')
            q, d = target.read_rows(name)
            if (digest(q), digest(d)) != (rec['qs_sha256'], rec['fit_lineage'][-1]['after']):
                raise ValueError('pack diff: protected plane changed: ' + name)

    def commit(self, name, qs, d, *, before_sha256, stage=KD):
        """Full tensor, scale-only write. Earlier stages are blocked after KD.
        An interrupted update leaves a pending marker; restore from a clean copy.
        """
        self._local()
        if stage not in STAGES:
            raise ValueError('unknown stage')
        e = self.entries[name]
        e.check_w4()
        qs, d = bytes(qs), bytes(d)
        with self.data.open('r+b') as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            obj = self._load()
            if stage != KD:
                self.require_refit_allowed(names=[name])
            q0, d0 = self.read_rows(name)
            if qs != q0 or len(d) != len(d0) or digest(d0) != before_sha256:
                raise ValueError('changed codes, wrong size or stale source')
            rec = obj['tensors'].setdefault(name, {'role': role(name), 'qs_sha256': digest(q0),
                                                  'fit_lineage': []})
            history = rec['fit_lineage']
            if (rec['role'] != role(name) or rec['qs_sha256'] != digest(q0)
                    or (history and history[-1]['after'] != before_sha256)):
                raise ValueError('lineage mismatch')
            history.append({'stage': stage, 'before': before_sha256, 'after': digest(d)})
            self._publish(dict(obj, pending=name))
            f.seek(e.offset+e.qbytes)
            if f.write(d) != len(d):
                raise IOError('short write')
            f.flush()
            os.fsync(f.fileno())
            if self.read_rows(name) != (qs, d):
                raise IOError('readback mismatch')
            self._publish(obj)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent', help='trusted working pack with pack_lineage.json')
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--check-refit', action='store_true')
    action.add_argument('--verify', action='store_true')
    action.add_argument('--compare', metavar='CANDIDATE')
    parser.add_argument('--name', action='append')
    parser.add_argument('--role', action='append')
    args = parser.parse_args()
    if not args.check_refit and (args.name or args.role):
        parser.error('selectors are for --check-refit only')
    try:
        parent = Pack(args.parent)
        if args.check_refit:
            parent.require_refit_allowed(names=args.name, roles=args.role)
        parent.verify(Pack(args.compare) if args.compare else None)
    except (OSError, ValueError, KeyError, TypeError, struct.error) as exc:
        parser.exit(1, f'REJECT: {exc}\n')
    print('PASS')
