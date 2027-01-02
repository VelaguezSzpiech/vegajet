#!/usr/bin/env python3
"""Kernel census: run one real decode under rocprofv3 and keep the per-kernel trace.

Wraps scripts/mi50-flash-test.py (which carries the guard heartbeat check, thermal stops and
telemetry CSV) and swaps the container entrypoint for rocprofv3, landing the trace in
results/kernel-census-<stamp>/.

Usage: mi50-kernel-census.py <label> [harness args...]
Everything after the label is passed straight to mi50-flash-test.py.
"""
import os
import runpy
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path('$HOME/local-ai')
label = sys.argv[1] if len(sys.argv) > 1 else 'census'
extra = sys.argv[2:]
stamp = time.strftime('%Y%m%d-%H%M%S', time.gmtime())
outdir = ROOT / 'results' / f'kernel-census-{stamp}-{label}'
outdir.mkdir(parents=True, exist_ok=True)

# the harness hardcodes its own binary/image; this adapter only rewrites the docker invocation
original_popen = subprocess.Popen


def profile_popen(args, *pos, **kwargs):
    if isinstance(args, list) and args[:4] == ['sudo', '-n', 'docker', 'run']:
        args = args.copy()
        entry = args.index('--entrypoint')
        binary = args[entry + 1]
        image = args[entry + 2]
        app_args = args[entry + 3:]
        args = args[:entry] + [
            '-v', '/usr/lib/x86_64-linux-gnu/libdw-0.190.so:/lib/x86_64-linux-gnu/libdw.so.1:ro',
            '-v', f'{outdir}:/trace',
            '--shm-size=8g', '--ipc=host',
            '--entrypoint', '/usr/bin/rocprofv3', image,
            '--kernel-trace', '--stats', '--output-format', 'csv',
            '-d', '/trace', '-o', 'census',
            '--', binary,
        ] + app_args
        (outdir / 'command.txt').write_text(repr(args) + '\n')
        print('PROFILE_COMMAND written to', outdir / 'command.txt', flush=True)
    return original_popen(args, *pos, **kwargs)


subprocess.Popen = profile_popen

# stage the harness next to this adapter so runpy sees the live (patched) copy
staged = Path('/tmp') / 'mi50-flash-test-census.py'
staged.write_bytes((ROOT / 'scripts' / 'mi50-flash-test.py').read_bytes())
sys.argv = [str(staged)] + extra
runpy.run_path(str(staged), run_name='__main__')
