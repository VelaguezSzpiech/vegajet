#!/usr/bin/env python3
"""Disposable profiler adapter; preserves the existing harness safety/cleanup."""
import os
import runpy
import subprocess
import sys
from pathlib import Path

original_popen = subprocess.Popen
outdir = Path('$HOME/local-ai/results/audit-trace-20261108')
outdir.mkdir(exist_ok=True)

def profile_popen(args, *pos, **kwargs):
    if isinstance(args, list) and args[:4] == ['sudo', '-n', 'docker', 'run']:
        args = args.copy()
        entry = args.index('--entrypoint')
        binary = args[entry + 1]
        image = args[entry + 2]
        app_args = args[entry + 3:]
        args = args[:entry] + [
            '-v', '/usr/lib/x86_64-linux-gnu/libdw-0.190.so:/lib/x86_64-linux-gnu/libdw.so.1:ro',
            '-v', str(outdir) + ':/trace',
            '--entrypoint', '/usr/bin/rocprofv3', image,
            '--hip-runtime-trace', '--kernel-trace', '--memory-copy-trace',
            '--stats', '--output-format', 'csv', '-d', '/trace', '-o', 'audit',
            '--', binary,
        ] + app_args
        print('PROFILE_COMMAND', repr(args), flush=True)
    return original_popen(args, *pos, **kwargs)

subprocess.Popen = profile_popen
runpy.run_path('/tmp/mi50-flash-test.py', run_name='__main__')
