#!/usr/bin/env python3
"""Deterministic spec inventory. Sealing never changes the reviewed trust anchor."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import registry


def seal(specs_dir, lockfile):
    _, entries = registry.snapshot(specs_dir, sealing=True)
    payload = dict(schema_version=1, files=entries, file_count=len(entries))
    if lockfile.parent.absolute() != specs_dir.absolute() or lockfile.is_symlink() or lockfile.name != 'LOCKFILE.json':
        raise ValueError('only specs/LOCKFILE.json may be sealed')
    lockfile.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(f'Sealed {len(entries)} files. Review engine/registry.py LOCK_SHA256: {registry.sha256_file(lockfile)}')


def verify(specs_dir, lockfile):
    _, entries = registry.snapshot(specs_dir, lockfile=lockfile)
    print(f'PASS: verified {len(entries)} sealed files (inventory, bytes, raw and canonical SHA-256)')
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--specs-dir', type=Path, default=registry.default_specs_dir())
    parser.add_argument('--lockfile', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    try:
        return (verify if args.verify else seal)(args.specs_dir, args.lockfile or args.specs_dir/'LOCKFILE.json')
    except (registry.TamperedSpecError, ValueError, OSError) as exc:
        print(f'FAIL: {exc}')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
