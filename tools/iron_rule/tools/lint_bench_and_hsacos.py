#!/usr/bin/env python3
"""Offline CI linter for the W36 global benchmark and protected W28-W33 HSACOs.

Exit codes:
  0  CLEAN      no violations found
  2  VIOLATION  one or more violations found (or input unreadable/malformed)

Checks:
  A  Every speed arm in run_w36_global_bench.py has no enabled
     ``*_TRACE=1`` or ``*_MRI=1`` instrumentation flag.
  B  Every protected W28-W33 winner in PROTECTED_HSACOS.json matches its pinned
     SHA-256 and byte size in both SHA256SUMS and the installed .hsaco on disk.
  C  SHA256SUMS is a valid, unique 3-column manifest
     (``<sha256> <bytes> <name>``) that describes exactly the installed .hsaco
     directory, with matching hashes and sizes.

Read-only: this script never writes to the repo, the bench script, or any lane.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__import__("os").environ.get("VJ_SWARM_ROOT", __import__("os").path.expanduser("~/.local/state/vegajet-ds41")))
DEFAULT_BENCH = ROOT / 's3_lanes_w36/run_w36_global_bench.py'
DEFAULT_HSACO_DIR = ROOT / 'repo/build-gpu/hsaco'
DEFAULT_PROTECTED = Path(__file__).resolve().parent.parent / 'catalogs' / 'PROTECTED_HSACOS.json'

EXIT_CLEAN = 0
EXIT_VIOLATION = 2

SHA256_RE = re.compile(r'^[0-9a-f]{64}$')
# Matches VJ_DS41_VERIFY_TRACE, VJ_DS41_VERIFY_MRI, VJ_DS41_TAG_MRI, etc.,
# plus auxiliary *_MRI_* flags such as VJ_DS41_TAG_MRI_POS.
TRACE_MRI_KEY_RE = re.compile(r'(?:^|_)(?:TRACE|MRI)(?:_|$)')


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def safe_name(name: object) -> bool:
    """Loader-safe plain relative filename (core/hsaco_bundle.cpp rules)."""
    if not isinstance(name, str) or not name:
        return False
    if name.startswith('/') or '\\' in name or '/' in name or name in ('.', '..'):
        return False
    return all(0x20 <= ord(ch) <= 0x7E for ch in name) and not any(ch.isspace() for ch in name)


class Linter:
    def __init__(self) -> None:
        self.violations: list[tuple[str, str]] = []
        self.stats: dict[str, int] = {}

    def add(self, code: str, message: str) -> None:
        self.violations.append((code, message))

    # ------------------------------------------------------------------ A
    def check_bench(self, bench_path: Path) -> None:
        try:
            source = bench_path.read_text()
        except OSError as exc:
            self.add('A_BENCH_READ', f'cannot read bench script {bench_path}: {exc}')
            return
        try:
            tree = ast.parse(source, filename=str(bench_path))
        except SyntaxError as exc:
            self.add('A_BENCH_PARSE', f'cannot parse bench script {bench_path}: {exc}')
            return

        # Execute only module-level definitions in an isolated namespace.  The
        # bench script guards its real main() behind __name__ == '__main__', and
        # leaves ARMS as a pure dict of flag layers.
        namespace = {'__name__': '__lint_bench_module__', '__file__': str(bench_path)}
        try:
            exec(compile(tree, str(bench_path), 'exec'), namespace)  # noqa: S102
        except Exception as exc:  # pragma: no cover - defensive fail-closed
            self.add('A_BENCH_LOAD', f'cannot evaluate bench script {bench_path}: {exc!r}')
            return

        arms = namespace.get('ARMS')
        if not isinstance(arms, dict) or not arms:
            self.add('A_BENCH_ARMS', f'{bench_path}: ARMS is missing or not a non-empty dict')
            return
        common = namespace.get('COMMON')
        if not isinstance(common, dict):
            common = {}

        bad_arms = 0
        for arm, spec in arms.items():
            if not isinstance(spec, (list, tuple)) or not spec or not isinstance(spec[0], (list, tuple)):
                self.add('A_BENCH_ARMS', f'{bench_path}: arm {arm!r} has malformed layer list')
                continue
            effective: dict[str, object] = {}
            for layer in [common, *spec[0]]:
                if not isinstance(layer, dict):
                    self.add('A_BENCH_ARMS', f'{bench_path}: arm {arm!r} has a non-dict layer')
                    continue
                for key, value in layer.items():
                    if not isinstance(key, str):
                        continue
                    if value is None:
                        effective.pop(key, None)
                    else:
                        effective[key] = value
            for key, value in sorted(effective.items()):
                if TRACE_MRI_KEY_RE.search(key) and str(value).strip() == '1':
                    bad_arms += 1
                    self.add('A_TRACE_MRI', f'arm {arm!r} enables {key}=1')
        self.stats['arms_checked'] = len(arms)
        self.stats['trace_mri_arms'] = bad_arms

    # ------------------------------------------------------------------ C
    def check_manifest(self, manifest_path: Path, hsaco_dir: Path) -> tuple[dict[str, list[tuple[str, int]]], dict[str, Path]]:
        """Check 3-column manifest integrity; return rows-by-name and disk files."""
        rows_by_name: dict[str, list[tuple[str, int]]] = {}
        disk_files: dict[str, Path] = {}

        try:
            text = manifest_path.read_text()
        except OSError as exc:
            self.add('C_MANIFEST_READ', f'cannot read manifest {manifest_path}: {exc}')
            text = ''

        seen: set[str] = set()
        raw_rows = 0
        for line_no, raw_line in enumerate(text.splitlines(), 1):
            if not raw_line.strip():
                continue
            raw_rows += 1
            fields = raw_line.split()
            if len(fields) != 3:
                self.add('C_MANIFEST_COLUMNS',
                         f'{manifest_path}:{line_no}: expected 3 columns, got {len(fields)}: {raw_line.strip()!r}')
                continue
            digest, size_s, name = fields
            row_ok = True
            if not SHA256_RE.fullmatch(digest):
                self.add('C_MANIFEST_DIGEST', f'{manifest_path}:{line_no}: invalid sha256 {digest!r}')
                row_ok = False
            if not size_s.isdigit():
                self.add('C_MANIFEST_SIZE', f'{manifest_path}:{line_no}: invalid byte count {size_s!r}')
                row_ok = False
                size = 0
            else:
                size = int(size_s)
            if not safe_name(name) or not name.endswith('.hsaco'):
                self.add('C_MANIFEST_NAME', f'{manifest_path}:{line_no}: invalid .hsaco name {name!r}')
                row_ok = False
            if name in seen:
                self.add('C_MANIFEST_DUPLICATE', f'{manifest_path}:{line_no}: duplicate name {name!r}')
                row_ok = False
            seen.add(name)
            if row_ok:
                rows_by_name.setdefault(name, []).append((digest, size))

        if raw_rows == 0:
            self.add('C_MANIFEST_EMPTY', f'{manifest_path}: manifest has no entries')

        if not hsaco_dir.is_dir():
            self.add('C_HSACO_DIR', f'hsaco directory does not exist: {hsaco_dir}')
        else:
            for path in sorted(hsaco_dir.iterdir()):
                if not path.name.endswith('.hsaco'):
                    continue
                if not path.is_file():
                    self.add('C_HSACO_TYPE', f'{path}: .hsaco entry is not a regular file')
                    continue
                disk_files[path.name] = path

        manifest_names = set(rows_by_name)
        disk_names = set(disk_files)
        for name in sorted(disk_names - manifest_names):
            self.add('C_MANIFEST_MISSING', f'installed .hsaco not listed in manifest: {name}')
        for name in sorted(manifest_names - disk_names):
            self.add('C_MANIFEST_EXTRA', f'manifest lists .hsaco not installed on disk: {name}')

        hash_cache: dict[str, str] = {}
        for name in sorted(manifest_names & disk_names):
            path = disk_files[name]
            try:
                actual_size = path.stat().st_size
                if name not in hash_cache:
                    hash_cache[name] = sha256_file(path)
                actual_hash = hash_cache[name]
            except OSError as exc:
                self.add('C_HSACO_READ', f'cannot hash {path}: {exc}')
                continue
            for digest, size in rows_by_name[name]:
                if actual_size != size:
                    self.add('C_MANIFEST_STALE',
                             f'{name}: manifest size {size} != disk size {actual_size}')
                if actual_hash != digest:
                    self.add('C_MANIFEST_STALE',
                             f'{name}: manifest sha256 {digest[:12]}... != disk sha256 {actual_hash[:12]}...')

        self.stats['manifest_rows'] = raw_rows
        self.stats['manifest_names'] = len(manifest_names)
        self.stats['disk_hsacos'] = len(disk_files)
        return rows_by_name, disk_files

    # ------------------------------------------------------------------ B
    def check_protected(self, protected_path: Path,
                        manifest_rows: dict[str, list[tuple[str, int]]],
                        disk_files: dict[str, Path]) -> None:
        try:
            payload = json.loads(protected_path.read_text())
        except OSError as exc:
            self.add('B_PROTECTED_READ', f'cannot read protected pin file {protected_path}: {exc}')
            return
        except (ValueError, TypeError) as exc:
            self.add('B_PROTECTED_JSON', f'cannot parse protected pin file {protected_path}: {exc}')
            return

        if not isinstance(payload, dict) or not isinstance(payload.get('entries'), list):
            self.add('B_PROTECTED_SCHEMA', f'{protected_path}: expected object with an "entries" list')
            return

        pins: list[tuple[str, str, int]] = []
        seen: set[str] = set()
        for idx, entry in enumerate(payload['entries']):
            if not isinstance(entry, dict):
                self.add('B_PROTECTED_SCHEMA', f'{protected_path}: entries[{idx}] is not an object')
                continue
            name = entry.get('name')
            digest = entry.get('sha256')
            size = entry.get('bytes', entry.get('size'))
            if not safe_name(name) or not name.endswith('.hsaco'):
                self.add('B_PROTECTED_SCHEMA', f'{protected_path}: entries[{idx}] has invalid name {name!r}')
                continue
            if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest):
                self.add('B_PROTECTED_SCHEMA', f'{protected_path}: {name}: invalid sha256 {digest!r}')
                continue
            if not isinstance(size, int) or isinstance(size, bool) or size < 0:
                self.add('B_PROTECTED_SCHEMA', f'{protected_path}: {name}: invalid byte size {size!r}')
                continue
            if name in seen:
                self.add('B_PROTECTED_DUPLICATE', f'{protected_path}: duplicate protected name {name}')
                continue
            seen.add(name)
            pins.append((name, digest, size))

        if not pins:
            self.add('B_PROTECTED_EMPTY', f'{protected_path}: no valid protected pins')

        # Self-anchoring metadata checks: a truncated pin set must not pass.
        declared_count = payload.get('count')
        declared_total = payload.get('total_bytes')
        if not isinstance(declared_count, int) or isinstance(declared_count, bool):
            self.add('B_PROTECTED_SCHEMA',
                     f'{protected_path}: missing/invalid integer "count"')
        elif len(pins) != declared_count:
            self.add('B_PROTECTED_COUNT',
                     f'{protected_path}: entry count {len(pins)} != declared count {declared_count}')
        if not isinstance(declared_total, int) or isinstance(declared_total, bool):
            self.add('B_PROTECTED_SCHEMA',
                     f'{protected_path}: missing/invalid integer "total_bytes"')
        elif sum(size for _, _, size in pins) != declared_total:
            self.add('B_PROTECTED_TOTAL_BYTES',
                     f'{protected_path}: pin byte sum {sum(size for _, _, size in pins)} '
                     f'!= declared total_bytes {declared_total}')

        for name, expected_hash, expected_size in pins:
            rows = manifest_rows.get(name, [])
            if not rows:
                self.add('B_PROTECTED_MANIFEST_MISSING',
                         f'protected {name} is absent from SHA256SUMS')
            for manifest_hash, manifest_size in rows:
                if manifest_hash != expected_hash or manifest_size != expected_size:
                    self.add('B_PROTECTED_MANIFEST_DRIFT',
                             f'protected {name}: SHA256SUMS ({manifest_hash[:12]}..., {manifest_size}) '
                             f'!= pin ({expected_hash[:12]}..., {expected_size})')
            path = disk_files.get(name)
            if path is None:
                self.add('B_PROTECTED_DISK_MISSING',
                         f'protected {name} is missing from the installed hsaco directory')
                continue
            try:
                actual_size = path.stat().st_size
                actual_hash = sha256_file(path)
            except OSError as exc:
                self.add('B_PROTECTED_DISK_READ', f'protected {name}: cannot hash {path}: {exc}')
                continue
            if actual_size != expected_size or actual_hash != expected_hash:
                self.add('B_PROTECTED_DISK_DRIFT',
                         f'protected {name}: disk ({actual_hash[:12]}..., {actual_size}) '
                         f'!= pin ({expected_hash[:12]}..., {expected_size})')
        self.stats['protected_pins'] = len(pins)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--bench', type=Path, default=DEFAULT_BENCH,
                        help=f'run_w36_global_bench.py path (default: {DEFAULT_BENCH})')
    parser.add_argument('--hsaco-dir', type=Path, default=DEFAULT_HSACO_DIR,
                        help=f'installed .hsaco directory (default: {DEFAULT_HSACO_DIR})')
    parser.add_argument('--manifest', type=Path, default=None,
                        help='SHA256SUMS path (default: <hsaco-dir>/SHA256SUMS)')
    parser.add_argument('--protected', type=Path, default=DEFAULT_PROTECTED,
                        help=f'PROTECTED_HSACOS.json path (default: {DEFAULT_PROTECTED})')
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest_path = args.manifest if args.manifest is not None else args.hsaco_dir / 'SHA256SUMS'
    linter = Linter()
    try:
        linter.check_bench(args.bench)
        manifest_rows, disk_files = linter.check_manifest(manifest_path, args.hsaco_dir)
        linter.check_protected(args.protected, manifest_rows, disk_files)
    except Exception as exc:  # fail closed: any unexpected error is a violation
        linter.add('INTERNAL', f'unexpected linter failure: {exc!r}')

    if linter.violations:
        for code, message in linter.violations:
            print(f'VIOLATION [{code}] {message}')
        print(f'VIOLATION: {len(linter.violations)} issue(s) found')
        return EXIT_VIOLATION

    print('CLEAN: '
          f'{linter.stats.get("arms_checked", 0)} bench arms clean of TRACE/MRI; '
          f'{linter.stats.get("manifest_rows", 0)} manifest rows / '
          f'{linter.stats.get("manifest_names", 0)} unique names in 3-column form and matching disk; '
          f'{linter.stats.get("protected_pins", 0)} protected W28-W33 .hsaco pins match SHA256SUMS and disk')
    return EXIT_CLEAN


if __name__ == '__main__':
    sys.exit(main())
