#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Validate the pinned asset identity and construct the portable HY41 view."""
import argparse
import os
from pathlib import Path
import subprocess

def resolve(build, folder, create=False):
    subprocess.run(['sha256sum','-c','--quiet','runtime.sha256'], cwd=build, check=True)
    records = (build/'models.size').read_text().splitlines()
    if len(records) != 7:
        raise ValueError('incomplete pinned asset list')
    for record, parent in zip(records, ('','','engram','dfly2.1','dfly2.1','overlay','overlay')):
        size, source = record.split(maxsplit=1)
        source = Path(source)
        target = folder / parent / source.name
        if not source.is_file() or source.stat().st_size != int(size):
            raise ValueError(f'wrong size or missing file {source}')
        if create:
            target.parent.mkdir(exist_ok=True, parents=True)
            if not os.path.lexists(target):
                target.symlink_to(source)
        if not target.samefile(source):
            raise ValueError(f'asset differs from pin {target}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--create', action='store_true')
    args = parser.parse_args()
    resolve(Path(__file__).resolve().parent, args.folder, args.create)
