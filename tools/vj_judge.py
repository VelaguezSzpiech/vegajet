#!/usr/bin/env python3
"""VegaJet's standalone optimization gate. See docs/kb/README.md."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sqlite3
import statistics
import subprocess
import sys
import tempfile
from decimal import Decimal
from pathlib import Path

from vj_opt_store import STATUSES, record

ROOT = Path(__file__).resolve().parents[1]
XFAIL = 'tools/vj_baseline_xfail.txt'
PASS, BUILD_ISA_FAIL, PARITY_FAIL, NO_SPEEDUP, ENV_BLOCKER = range(5)


class Reject(Exception):
    def __init__(self, status, reason):
        super().__init__(reason)
        self.status = status


def require(ok, reason, status=ENV_BLOCKER):
    if not ok:
        raise Reject(status, reason)


def run(command, cwd, *, env=None, capture=False, failure=BUILD_ISA_FAIL):
    proc = subprocess.run(command, cwd=cwd, env=env, text=True, capture_output=capture)
    if proc.returncode:
        if capture:
            print(proc.stdout + proc.stderr, file=sys.stderr, end='')
        raise Reject(failure, f'{Path(str(command[0])).name} exited {proc.returncode}')
    return proc.stdout or ''


def git(root, *args):
    return run(['git', *args], root, capture=True, failure=ENV_BLOCKER).rstrip('\n')


def clean_env():
    env = os.environ.copy()
    for key in ('VJ_ALLOW_GPU', 'VJ_ALLOW_SPILLS', 'VJ_TEST_GPU', 'VJ_XRAY_JSON',
                'VJ_VERIFY_SUBPROF', 'VJ_VM_SUBPROF', 'VJ_VM_OP_PROFILE', 'VJ_VM_PROFILE',
                'VJ_ATTACH_PROFILE', 'VJ_VM_SYNC', 'VJ_VM_TRACE', 'VJ_TOPK_DUMP',
                'VJ_SPEC_PROF', 'VJ_SPEC_TRACE', 'VEGAJET_OP_PROFILE', 'VEGAJET_LOGITS_DUMP',
                'VEGAJET_HSACO_DIR', 'VEGAJET_SWEEP_PP', 'VEGAJET_QUEUE_USERPTR'):
        env.pop(key, None)
    return env


def under(root, path):
    return (root / path).resolve()


def jobs_default():
    return len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1


def ctest_command(build, xfail, jobs):
    cmd = ['ctest', '--test-dir', str(build), '-j', str(jobs), '--no-tests=error', '--output-on-failure']
    names = [line for line in xfail.read_text(encoding='utf-8').splitlines()
             if line and not line.startswith('#')]
    # The file stores escaped literals, never regex programs. Anchor the union
    # so a similarly named new test remains in the suite.
    literal = r'(?:[a-zA-Z0-9_/:-]|\\[.\\+?^$*(){}\[\]|\-])+'
    if len(set(names)) != len(names) or any(not re.fullmatch(literal, name) for name in names):
        raise ValueError(f'{xfail.name}: expected unique regex-escaped test names')
    if names:
        cmd += ['--exclude-regex', '^(' + '|'.join(names) + ')$']
    return cmd


def read_cache(build):
    path = build / 'CMakeCache.txt'
    require(path.is_file() and (build / 'build.ninja').is_file(), f'no configured Ninja build at {build}')
    return {line.split(':', 1)[0]: line.split('=', 1)[1] for line in path.read_text().splitlines()
            if line and not line.startswith(('#', '//')) and ':' in line and '=' in line}


def configured(root, build, *, cpu, configure=False):
    if not (build / 'CMakeCache.txt').is_file() and configure:
        require(cpu or os.environ.get('VEGAJET_ROCM_PATH'),
                'set VEGAJET_ROCM_PATH to the qualified TheRock toolchain before configuring GPU builds')
        cmd = ['cmake', '-S', str(root), '-B', str(build), '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
               '-DVEGAJET_CPU_ONLY=' + ('ON' if cpu else 'OFF')]
        if not cpu:
            cmd += ['-DVEGAJET_ROCM_PATH=' + os.environ['VEGAJET_ROCM_PATH']]
        run(cmd, root, env=clean_env(), failure=ENV_BLOCKER)
    cache = read_cache(build)
    require(Path(cache.get('CMAKE_HOME_DIRECTORY', '')).resolve() == root,
            f'Ninja build {build} belongs to a different source checkout')
    require(cache.get('VEGAJET_CPU_ONLY') == ('ON' if cpu else 'OFF'),
            f'{build} has the wrong VEGAJET_CPU_ONLY setting')
    if not cpu:
        for key in ('VEGAJET_HIPCC', 'VEGAJET_LLVM_OBJDUMP', 'VEGAJET_OFFLOAD_BUNDLER'):
            require(Path(cache.get(key, '/')).is_file(), f'{build}: {key} is missing')
    return cache


def ninja(root, build, jobs, *targets):
    return run(['ninja', '-C', str(build), '-j', str(min(jobs, 8)), *targets], root, env=clean_env())


def changed_paths(root, parent):
    return set(filter(None, git(root, 'diff', '--name-only', '--no-renames', '-z', parent, '--').split('\0')))


def source_includes(root, source, cache):
    if source in cache:
        return cache[source]
    path = root / source
    paths = cache[source] = {source}
    if path.suffix not in {'.hip', '.hiph', '.hpp', '.h', '.inc', '.inl', '.cuh', '.cpp', '.cc'} or not path.is_file():
        return paths
    for name in re.findall(r'^\s*#\s*include\s*["<]([^">\n]+)[">]', path.read_text(errors='replace'), re.MULTILINE):
        for candidate in (path.parent / name, root / name):
            target = candidate.resolve()
            if target.is_relative_to(root) and target.is_file():
                paths.add(target.relative_to(root).as_posix())
                break
    return paths


def include_closure(root, inputs, cache):
    seen = set()
    pending = list(inputs)
    while pending:
        current = pending.pop()
        if current not in seen:
            seen.add(current)
            pending.extend(source_includes(root, current, cache) - seen)
    return seen


def affected_objects(ctx, build, cache):
    """Use CMake/Ninja's actual code-object inputs, not filenames or timestamps."""
    root = ctx.root
    hsaco = under(build, cache.get('VEGAJET_HSACO_DIR', 'hsaco'))
    targets = run(['ninja', '-C', str(build), '-t', 'targets', 'all'], root, capture=True)
    objects = {}
    for target, _, rule in (row.rpartition(': ') for row in targets.splitlines()):
        if target.endswith('.hsaco') and rule == 'CUSTOM_COMMAND':
            obj = under(build, target)
            if obj.parent == hsaco:
                objects.setdefault(obj, target)
    require(objects, 'no .hsaco targets in the configured Ninja graph')
    sources = ctx.changed
    kernel_sources = {p for p in sources if p.endswith(('.hip', '.hiph'))}
    build_changed = any(p == 'CMakeLists.txt' or p.startswith('cmake/') or p.endswith('/CMakeLists.txt')
                        for p in sources)
    if build_changed:
        return objects
    selected, covered = {}, set()
    candidates = {p for p in sources if p.startswith(('core/', 'ops/', 'ir/', 'models/', 'include/'))}
    includes = {}
    if candidates:
        for obj, target in objects.items():
            query = run(['ninja', '-C', str(build), '-t', 'query', target], root, capture=True)
            direct = set()
            for line in query.partition('  outputs:')[0].splitlines()[2:]:
                path = under(build, line.strip().lstrip('|').strip())
                if path.is_relative_to(root):
                    direct.add(path.relative_to(root).as_posix())
            matches = include_closure(root, direct, includes) & candidates
            if matches:
                selected[obj] = target
                covered.update(matches)
                if matches - direct:
                    # If a transitive include was not registered with Ninja,
                    # force just this object to be built from the changed input.
                    obj.unlink(missing_ok=True)
    kernel_sources.update(p for p in candidates if p.startswith('ops/kernels/') and
                          Path(p).suffix in {'.hpp', '.h', '.cuh', '.inc', '.inl'})
    require(not (kernel_sources - covered),
            'modified HIP input missing from the configured Ninja graph: ' + ', '.join(sorted(kernel_sources - covered)),
            BUILD_ISA_FAIL)
    if not selected:
        # Host-only and docs-only candidates still exercise both real gates on
        # one model-independent production object, not legacy waived kernels.
        selected = {obj: target for obj, target in objects.items() if obj.name == 'vj_kfd_base.hsaco'}
    require(selected, 'reference code object is missing from the Ninja graph')
    return selected


def tier_isa(ctx):
    root, args = ctx.root, ctx.args
    require((root / 'ops/kernels/hsaco_gates.txt').is_file(), 'missing HSACO gate manifest')
    build = under(root, args.isa_build)
    cache = configured(root, build, cpu=False, configure=args.configure)
    ninja(root, build, args.jobs, 'vegajet', 'vj_hsaco_gate', 'vj_isa_scan')
    objects = affected_objects(ctx, build, cache)
    ninja(root, build, args.jobs, *objects.values())
    reports = []
    for tool in ('vj_hsaco_gate', 'vj_isa_scan'):
        out = run([str(build / tool), *map(str, objects)], root, env=clean_env(), capture=True)
        print(out, end='')
        reports.append(out)
    meta = re.findall(r'\| (\d+) kernels, \d+ waived, max vgpr_count=(\d+), max sgpr_spills=(\d+), '
                      r'max code=(\d+) B, (\d+) B spill', reports[0])
    isa = re.findall(r'\bOK kernels=(\d+) instructions=(\d+) text=\d+ B lds_dword=(\d+)', reports[1])
    require(len(meta) == len(isa) == len(objects), 'incomplete HSACO gate output', BUILD_ISA_FAIL)
    ctx.fields['vgprs'] = max(int(row[1]) for row in meta)
    ctx.fields['text_bytes'] = max(int(row[3]) for row in meta)
    require(all(int(kernels) and int(sgpr) == int(private) == 0 and int(size) < 24576
                for kernels, _, sgpr, size, private in meta)
            and all(int(kernels) and int(insns) and int(lds) == 0 for kernels, insns, lds in isa),
            'strict ISA limits failed; inspect gate metrics above', BUILD_ISA_FAIL)
    # CMake's native gate enforces the manifest's stream/tiled VGPR ceilings and ratchets.
    objdump = os.environ.get('LLVM_OBJDUMP', 'llvm-objdump-18')
    with tempfile.TemporaryDirectory(prefix='vj-isa-') as tmp:
        listing = Path(tmp) / 'disassembly.txt'
        with listing.open('wb') as stream:
            proc = subprocess.run([objdump, '-d', '--mcpu=' + cache.get('VEGAJET_GFX_ARCH', 'gfx906'),
                                   *map(str, objects)], stdout=stream, cwd=root, env=clean_env())
        require(proc.returncode == 0 and listing.stat().st_size > 0, 'LLVM could not disassemble the code objects',
                BUILD_ISA_FAIL)
        run([str(build / 'vj_isa_scan'), '--text', str(listing)], root, env=clean_env())
    run(['bash', 'tools/privacy_audit.sh'], root)


def tier_op(ctx):
    args, root = ctx.args, ctx.root
    if not args.op:
        print('Tier 1: no operator selected (not measured)')
        return
    source = under(root, args.op)
    require(source.parent == root / 'tests' and source.is_file() and source.match('bench_op_*.cpp'),
            '--op must name an existing tests/bench_op_*.cpp source')
    build = under(root, args.isa_build if args.op_gpu else args.cpu_build)
    configured(root, build, cpu=not args.op_gpu, configure=args.configure)
    ninja(root, build, args.jobs, source.stem)
    cmd = [str(build / source.stem), *args.op_arg]
    if args.op_gpu:
        from vj_judge_rig import Health, queue_command
        health = Health()
        runs_dir = under(root, args.state_dir).parent / 'runs'
        cmd = queue_command(root, args.rig_timeout, ['env', 'VJ_ALLOW_GPU=1', *cmd])
        run(cmd, root, env=dict(clean_env(), RIG_N_CARDS=str(len(health.cards)), RIG_RESULTS=str(runs_dir)))
        health.check()
    else:
        run(cmd, root, env=clean_env())


def tier_smoke(ctx, include_model=True):
    args, root = ctx.args, ctx.root
    build = under(root, args.cpu_build)
    initial = not (build / 'CMakeCache.txt').is_file()
    configured(root, build, cpu=True, configure=args.configure)
    if args.configure or initial or any(Path(p).suffix in {'.c', '.cpp', '.cc', '.h', '.hpp', '.cmake'}
                                        or p.endswith('CMakeLists.txt') for p in ctx.changed):
        ninja(root, build, args.jobs)
    require((build / 'CTestTestfile.cmake').is_file(), f'no configured CTest suite at {build}')
    run(ctest_command(build, root / XFAIL, args.jobs), root, env=clean_env(), failure=PARITY_FAIL)
    for pattern in ('test_vj_judge.py', 'test_vj_xray.py', 'test_vj_opt_harness.py'):
        if (root / 'tests' / pattern).is_file():
            run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', pattern], root,
                env=clean_env(), failure=PARITY_FAIL)
    if include_model and args.model is not None:
        from vj_judge_rig import evaluate
        evaluate(ctx, timed=False)


SWEEP_ROW = re.compile(r'^\[vegajet\] sweep run (\d+): \d+ prompt \+ (\d+) generated, wall [\d.]+ ms '
                       r'\(prefill [\d.]+, decode ([\d.]+), [\d.]+ ms/token, [\d.]+ tok/s, '
                       r'spec=(\d+)/(\d+) mean_accept=[\d.]+\), tokens (==|!=) run 0$', re.MULTILINE)


def parse_sweep(stderr, repetitions):
    rows = SWEEP_ROW.findall(stderr)
    if len(rows) != repetitions + 1 or [int(row[0]) for row in rows] != list(range(repetitions + 1)):
        raise ValueError('incomplete production sweep output')
    counts = {int(row[1]) for row in rows}
    if len(counts) != 1 or 0 in counts or any(row[3:] != ('0', '0', '==') for row in rows):
        raise ValueError('sweep is non-greedy, emitted no tokens, or is not repeatable')
    count = counts.pop()
    values = [float(row[2]) / count for row in (rows[1:] if repetitions else rows)]
    if not all(math.isfinite(item) and item > 0.0 for item in values):
        raise ValueError('invalid per-token latency')
    return statistics.median(values), count


def compare_arms(base_before, candidate, base_after):
    return Decimal(str(candidate)) < Decimal('0.99') * min(Decimal(str(base_before)), Decimal(str(base_after)))


class Context:
    def __init__(self, args):
        self.args = args
        self.root = args.repo.resolve()
        self.fields = dict(parent_sha='', candidate_sha='', worker_id=args.worker_id,
                           model_id=args.model_id, task_id=args.task_id, tier=args.tier)
        self.changed = set()

    def prepare(self):
        self.fields['candidate_sha'] = git(self.root, 'rev-parse', '--verify', 'HEAD')
        self.fields['parent_sha'] = git(self.root, 'rev-parse', '--verify',
                                        '--end-of-options', self.args.parent_sha + '^{commit}')
        self.changed = changed_paths(self.root, self.fields['parent_sha'])


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tier', type=int, choices=range(4), required=True)
    ap.add_argument('--repo', type=Path, default=ROOT)
    ap.add_argument('--state-dir', type=Path, default=Path('state'))
    ap.add_argument('--kb-dir', type=Path, default=Path('docs/kb'))
    ap.add_argument('--parent-sha', default='HEAD')
    ap.add_argument('--worker-id', default='local')
    ap.add_argument('--model-id', default='')
    ap.add_argument('--task-id', default='manual')
    ap.add_argument('--jobs', type=int, default=jobs_default())
    ap.add_argument('--cpu-build', type=Path, default=Path('build-cpu'))
    ap.add_argument('--isa-build', type=Path, default=Path(os.environ.get('VJ_ISA_BUILD', 'build-gpu')))
    ap.add_argument('--configure', action='store_true', help='initialize a missing Ninja build')
    ap.add_argument('--promotion', action='store_true', help='require prerequisites for promotion of a changed candidate')
    ap.add_argument('--op', type=Path)
    ap.add_argument('--op-arg', action='append', default=[])
    ap.add_argument('--op-gpu', action='store_true')
    ap.add_argument('--baseline-build', type=Path, help='production build from a clean parent checkout')
    ap.add_argument('--baseline-repo', type=Path, help='parent checkout when initializing a baseline build')
    ap.add_argument('--model', type=Path)
    ap.add_argument('--prompt')
    ap.add_argument('--tp', type=int, default=1)
    ap.add_argument('--tokens', type=int, default=64)
    ap.add_argument('--rig-timeout', type=int, default=600)
    return ap


def main(argv=None):
    from vj_judge_rig import evaluate, worker_main
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) == 2 and argv[0] == '--_rig-window':
        return worker_main(Path(argv[1]))
    args = parser().parse_args(argv)
    ctx = Context(args)
    status, reason = PASS, ''
    try:
        require(args.jobs > 0, '--jobs must be positive')
        ctx.prepare()
        if args.promotion and ctx.changed and args.tier:
            require(args.tier != 1 or args.op is not None, 'Tier 1 cannot promote changes without an operator benchmark')
            native = any(Path(path).suffix in {'.cpp', '.cc', '.c', '.hpp', '.h', '.hip', '.hiph', '.cuh'}
                         for path in ctx.changed)
            if args.tier == 3 or native or args.op_gpu:
                tier_isa(ctx)
            else:
                run(['bash', 'tools/privacy_audit.sh'], ctx.root)
            if args.tier in (1, 3):
                tier_smoke(ctx, include_model=False)
        (tier_isa, tier_op, tier_smoke, evaluate)[args.tier](ctx)
    except Reject as exc:
        status, reason = exc.status, str(exc)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        status, reason = ENV_BLOCKER, str(exc)
    except KeyboardInterrupt:
        status, reason = ENV_BLOCKER, 'interrupted'
    try:
        run_id = record(under(ctx.root, args.state_dir), under(ctx.root, args.kb_dir),
                        ROOT / 'docs/kb/DEAD_ENDS_SEED.md', status=status, failure_reason=reason, **ctx.fields)
    except (OSError, sqlite3.Error) as exc:
        print(f'ENV_BLOCKER: ledger write/export failed: {exc}', file=sys.stderr)
        return ENV_BLOCKER
    print(f'{STATUSES[status]} tier={args.tier} run_id={run_id}' + (f': {reason}' if reason else ''),
          file=sys.stderr if status else sys.stdout)
    return status


if __name__ == '__main__':
    # Imported rig code and the direct CLI must share exception types.
    sys.modules.setdefault('vj_judge', sys.modules[__name__])
    sys.exit(main())
