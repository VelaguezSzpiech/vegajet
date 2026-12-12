#!/usr/bin/env python3
"""Bounded coordinate sweep of explicitly marked gfx906 compile-time knobs."""

import argparse
import fcntl
import json
import math
import os
import re
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path

from vj_judge import (BUILD_ISA_FAIL, ENV_BLOCKER, GPU_OPERATORS, NO_SPEEDUP, PARITY_FAIL,
                      ROOT, Reject, clean_env, hsaco_inputs, hsaco_targets, include_closure, read_cache)
from vj_opt_store import atomic_text
from vj_pack_task import check_file, editable

NAME = re.compile(r'VJ_TUNE_[A-Z0-9_]+')


def rewrite_defines(source, values):
    original = {}
    for key, value in sorted(values.items()):
        if not NAME.fullmatch(key) or type(value) is not int or not 0 <= value <= 2**31 - 1:
            raise ValueError(f'invalid knob: {key}')
        prefix = rb'^[ \t]*#[ \t]*define[ \t]+' + key.encode() + rb'(?=[ \t(]|$)'
        pattern = re.compile(b'(' + prefix + rb'[ \t]+)(0|[1-9][0-9]*)([uU]?)(?=[ \t]*(?://[^\n]*)?$)', re.M)
        hits = list(pattern.finditer(source))
        if len(hits) != 1 or len(re.findall(prefix, source, re.M)) != 1:
            raise ValueError(f'expected one plain integer #define for {key}')
        match = hits[0]
        original[key] = int(match[2])
        left, right = match.span(2)
        source = source[:left] + str(value).encode() + source[right:]
    return source, original


def coordinate_sweep(initial, choices, measure):
    best = dict(sorted(initial.items()))
    baseline = measure(best)
    if baseline is None:
        raise ValueError('baseline operator did not pass')
    latency = baseline
    for key, options in sorted(choices.items()):
        anchor = best.copy()
        for value in sorted(set(options) - {anchor[key]}):
            point = dict(anchor, **{key: value})
            result = measure(point)
            if result is not None and result < latency:
                best, latency = point, result
    return best, baseline, latency


def bounded_run(cmd, root, deadline, *, capture=False):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError('autotune wall limit reached; no constants kept')
    with subprocess.Popen(cmd, cwd=root, text=True, start_new_session=True,
                          stdout=subprocess.PIPE if capture else None,
                          stderr=subprocess.STDOUT if capture else None) as proc:
        try:
            out, _ = proc.communicate(timeout=remaining)
            return proc.returncode, out
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            raise


def dependent_objects(root, build, source, op, deadline):
    cache = read_cache(build)
    if not (build / 'build.ninja').is_file() or Path(cache.get('CMAKE_HOME_DIRECTORY', '/')).resolve() != root:
        raise ValueError('use a warm, dedicated Ninja GPU build for this checkout')
    # The actual bench graph must consume an object depending on this knob;
    # otherwise both the positive and negative readings measure unchanged code.
    rc, graph = bounded_run(['ninja', '-C', str(build), '-t', 'graph', f'bench_op_{op}'], root, deadline, capture=True)
    if rc:
        raise ValueError('operator Ninja graph is unavailable')
    labels = set(re.findall(r'\[label="([^"\n]+\.hsaco)"', graph))
    affected, unmatched, seen = [], [], {}
    for obj, target in hsaco_targets(root, build, cache).items():
        deps = hsaco_inputs(root, build, target)
        direct = {(p.relative_to(root)).as_posix() for edge in deps
                  if (p := (build / edge.lstrip('|').strip()).resolve()).is_relative_to(root)}
        if source in include_closure(root, direct, seen):
            affected.append(obj)
            if not labels.intersection({target, str(obj)}):
                unmatched.append(obj.name)
    if not affected:
        raise ValueError('selected operator does not build a code object that uses this file')
    if unmatched:
        raise ValueError('selected operator does not gate all affected code objects: ' + ', '.join(unmatched))
    return affected


def parse_knob(raw):
    name, sep, values = raw.partition('=')
    if not sep or not NAME.fullmatch(name) or not re.fullmatch(r'\d+(,\d+)*', values):
        raise argparse.ArgumentTypeError('use --knob VJ_TUNE_NAME=16,32,64')
    numbers = tuple(sorted(set(map(int, values.split(',')))))
    if any(n > 2**31 - 1 for n in numbers):
        raise argparse.ArgumentTypeError('knob value exceeds signed 32-bit range')
    return name, numbers


def tune(args):
    deadline = time.monotonic() + args.max_seconds
    root = args.repo.resolve()
    source = editable(args.source)
    if not source.startswith('ops/kernels/') or Path(source).suffix not in {'.hip', '.hiph'}:
        raise ValueError('knobs must be in an editable HIP module under ops/kernels')
    path = check_file(root, source)
    build = (root / args.isa_build).resolve()
    choices = dict(args.knob)
    if len(choices) != len(args.knob) or sum(map(len, choices.values())) > 12:
        raise ValueError('specify unique knobs and at most 12 candidate coordinate values')
    if not 0 < args.max_seconds < 20:
        raise ValueError('wall limit must be positive and below 20 seconds')
    if bounded_run(['git', 'ls-files', '--error-unmatch', '--', source], root, deadline, capture=True)[0] or \
       bounded_run(['git', 'diff', '--quiet', 'HEAD', '--', source], root, deadline, capture=True)[0]:
        raise ValueError('the tracked knob module must start clean')
    # vj_loop keeps sweep artifacts outside the candidate worktree.
    run_dir = Path(getattr(args, 'runs_dir', None) or root / 'runs').resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / 'autotune.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        artifact = Path(tempfile.mkdtemp(prefix='autotune-', dir=run_dir))
        original = path.read_bytes()
        _, initial = rewrite_defines(original, dict.fromkeys(choices, 0))
        affected = dependent_objects(root, build, source, args.op, deadline)
        applied = original
        count = 0

        def apply(data):
            nonlocal applied
            if path.read_bytes() != applied:
                raise ValueError('knob source changed externally; refusing to overwrite it')
            if data != applied:
                mode = path.stat().st_mode & 0o777
                with atomic_text(path) as stream:
                    os.fchmod(stream.fileno(), mode)
                    stream.write(data.decode('utf-8'))
                applied = data
                # Also invalidate other production consumers, so a last trial
                # cannot remain live after source rollback or winner writeback.
                for obj in affected:
                    obj.unlink(missing_ok=True)

        def measure(point):
            nonlocal count
            remaining = deadline - time.monotonic()
            if remaining < 2:
                raise TimeoutError('autotune wall limit reached; no constants kept')
            apply(rewrite_defines(original, point)[0])
            count += 1
            name = f'autotune-{count}'
            cmd = [sys.executable, str(ROOT / 'tools/vj_judge.py'), '--repo', str(root), '--tier', '1',
                   '--op', args.op, *getattr(args, 'op_args', ()), '--isa-build', str(build),
                   '--wall-deadline', str(deadline),
                   '--task-id', name, '--state-dir', str(artifact / 'state'), '--kb-dir', str(artifact / 'kb')]
            with (artifact / (name + '.log')).open('w', encoding='utf-8') as log:
                status = subprocess.run(cmd, cwd=root, env=clean_env(), stdout=log, stderr=log).returncode
            if status in {BUILD_ISA_FAIL, PARITY_FAIL, NO_SPEEDUP}:
                return None
            if status:
                raise ValueError(f'operator judge exited {status}; see {artifact / (name + ".log")}')
            with closing(sqlite3.connect(artifact / 'state/vj_opt.db')) as db:
                row = db.execute("SELECT metric_ms FROM runs WHERE task_id=? AND status='PASS' AND parity_ok=1",
                                 (name,)).fetchone()
            metric = row[0] if row else None
            if not isinstance(metric, (int, float)) or not math.isfinite(metric) or metric <= 0:
                raise ValueError('operator judge returned no valid parity-checked metric')
            return metric

        winner = original
        try:
            best, baseline, latency = coordinate_sweep(initial, choices, measure)
            if latency >= baseline * .99:
                print(f'No >1% improvement: {artifact}')
                return NO_SPEEDUP
            # Re-measure to guard against accepting a single noisy observation.
            repeat = measure(best)
            trailing = measure(initial)
            if (repeat is None or trailing is None or max(latency, repeat) >= .99 * min(baseline, trailing)):
                print(f'Winning point did not repeat against both baselines: {artifact}')
                return NO_SPEEDUP
            if time.monotonic() >= deadline:
                raise TimeoutError('autotune wall limit reached; no constants kept')
            winner = rewrite_defines(original, best)[0]
        finally:
            apply(winner)
        print(json.dumps(dict(knobs=best, baseline_ms=[baseline, trailing], winner_ms=[latency, repeat], artifacts=str(artifact))))
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=ROOT)
    parser.add_argument('--source', required=True)
    parser.add_argument('--isa-build', type=Path, required=True)
    parser.add_argument('--op', required=True, choices=sorted(GPU_OPERATORS))
    parser.add_argument('--knob', action='append', type=parse_knob, required=True)
    parser.add_argument('--max-seconds', type=float, default=19.5)
    args = parser.parse_args()
    try:
        return tune(args)
    except (Reject, ValueError, OSError, sqlite3.Error, subprocess.SubprocessError, KeyboardInterrupt) as exc:
        print(f'autotune: {exc or "interrupted"}', file=sys.stderr)
        return ENV_BLOCKER


if __name__ == '__main__':
    sys.exit(main())
