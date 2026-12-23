#!/usr/bin/env python3
"""VegaJet's standalone optimization gate. See docs/kb/README.md."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import signal
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from contextvars import ContextVar
from decimal import Decimal
from pathlib import Path

from vj_judge_feedback import SCHEMA_VERSION, attach_operator_delta, differences, isa_evidence, read_json, write_json
from vj_judge_shapes import measured_filter, measured_shape, xray_shapes
from vj_opt_store import STATUSES, record, record_stages

ROOT = Path(__file__).resolve().parents[1]
XFAIL = 'tools/vj_baseline_xfail.txt'
GATE_MANIFEST = 'ops/kernels/hsaco_gates.txt'
PASS, BUILD_ISA_FAIL, PARITY_FAIL, NO_SPEEDUP, ENV_BLOCKER = range(5)
GPU_OPERATORS = frozenset({'gemv', 'router_topk', 'hc_epilogue', 'ar_bar0', 'moe_iq', 'latent_attn', 'vm_ops'})
DEADLINE: ContextVar[float | None] = ContextVar('judge_deadline', default=None)


class Reject(Exception):
    def __init__(self, status, reason):
        super().__init__(reason)
        self.status = status


def require(ok, reason, status=ENV_BLOCKER):
    if not ok:
        raise Reject(status, reason)


def wall_remaining():
    deadline = DEADLINE.get()
    if deadline is None:
        return None
    seconds = deadline - time.monotonic()
    require(seconds > 0, 'maximum wall time exceeded')
    return seconds


def lease_seconds(requested):
    remaining = wall_remaining()
    # gpuq fails fast when busy and owns lease cancellation. Leave time to
    # collect its result; never kill the queue process group from the caller.
    limit = requested if remaining is None else min(requested, math.floor(remaining - 1))
    require(limit > 0, 'insufficient wall time for a GPU lease')
    return limit


def run_process(command, *, input=None, capture_output=False, **kwargs):
    remaining = wall_remaining()
    if remaining is None:
        return subprocess.run(command, input=input, capture_output=capture_output, **kwargs)
    with subprocess.Popen(command, start_new_session=True, stdin=subprocess.PIPE if input is not None else None,
                          **({'stdout': subprocess.PIPE, 'stderr': subprocess.PIPE} if capture_output else {}),
                          **kwargs) as proc:
        try:
            out, err = proc.communicate(input, timeout=remaining)
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            raise
    return subprocess.CompletedProcess(command, proc.returncode, out, err)


def run(command, cwd, *, env=None, capture=False, failure=BUILD_ISA_FAIL):
    proc = run_process(command, cwd=cwd, env=env, text=True, capture_output=capture)
    if proc.returncode:
        if capture:
            print(proc.stdout + proc.stderr, file=sys.stderr, end='')
        raise Reject(failure, f'{Path(str(command[0])).name} exited {proc.returncode}')
    return proc.stdout or ''


def git(root, *args):
    return run(['git', *args], root, capture=True, failure=ENV_BLOCKER).rstrip('\n')


def default_isa_build():
    """Explicit VJ_ISA_BUILD, else the shared warm gate build under DEV_BULK, else ./build-gpu."""
    if os.environ.get('VJ_ISA_BUILD'):
        return Path(os.environ['VJ_ISA_BUILD'])
    bulk = os.environ.get('DEV_BULK')
    gate = Path(bulk) / 'vj-universal' / 'gpu-gate' if bulk else None
    return gate if gate is not None and (gate / 'CMakeCache.txt').is_file() else Path('build-gpu')


def rocm_path():
    """The qualified toolchain: VEGAJET_ROCM_PATH, else the one the default gate build was configured with."""
    if os.environ.get('VEGAJET_ROCM_PATH'):
        return os.environ['VEGAJET_ROCM_PATH']
    cache = default_isa_build() / 'CMakeCache.txt'
    if cache.is_file():
        for line in cache.read_text(errors='replace').splitlines():
            if line.startswith('VEGAJET_ROCM_PATH:'):
                return line.split('=', 1)[1] or None
    return None


def ccache_env(env):
    """Share one persistent compiler cache across disposable worktree builds (explicit settings win)."""
    if not shutil.which('ccache'):
        return env
    bulk = env.get('DEV_BULK')
    if bulk:
        env.setdefault('CCACHE_DIR', str(Path(bulk) / 'vj-universal' / 'ccache'))
        # Include the primary source volume even when this invocation is already in a bulk worktree.
        base = os.path.commonpath([str(ROOT.parent), os.path.abspath(bulk),
                                   os.path.abspath(env.get('DEV_ROOT') or ROOT.parent)])
        if base != os.sep:
            env.setdefault('CCACHE_BASEDIR', base)
    env.setdefault('CCACHE_MAXSIZE', '20G')
    env.setdefault('CCACHE_NOHASHDIR', '1')
    env.setdefault('CCACHE_COMPILERCHECK', 'content')
    return env


def clean_env():
    env = ccache_env(os.environ.copy())
    # Gate children (CTest Python cases, tool unittests) must not write __pycache__ into the candidate: the
    # post-review cleanliness check counts ignored files too.
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    rocm = rocm_path()
    if rocm:
        # Forward one toolchain to every CMake (re)configure, build and child judge.
        env['VEGAJET_ROCM_PATH'] = rocm
    for key in ('VJ_ALLOW_GPU', 'VJ_ALLOW_SPILLS', 'VJ_TEST_GPU', 'VJ_XRAY_JSON',
                'VJ_VERIFY_SUBPROF', 'VJ_VM_SUBPROF', 'VJ_VM_OP_PROFILE', 'VJ_VM_PROFILE',
                'VJ_ATTACH_PROFILE', 'VJ_VM_SYNC', 'VJ_VM_TRACE', 'VJ_TOPK_DUMP', 'VJ_PARITY_TRACE',
                'VJ_PARITY_INDEX', 'VJ_PLAN_AUDIT_JSON', 'VJ_SPEC_PROF', 'VJ_SPEC_TRACE', 'VEGAJET_OP_PROFILE', 'VEGAJET_LOGITS_DUMP',
                'VEGAJET_HSACO_DIR', 'VEGAJET_SWEEP_PP', 'VEGAJET_QUEUE_USERPTR'):
        env.pop(key, None)
    return env


def under(root, path):
    return (root / path).resolve()


def jobs_default():
    return len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1


def ctest_command(build, xfail, jobs, regex=None):
    cmd = ['ctest', '--test-dir', str(build), '-j', str(jobs), '--no-tests=error', '--output-on-failure']
    if regex:
        cmd += ['--tests-regex', regex]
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
    rocm = None if cpu else rocm_path()
    if not (build / 'CMakeCache.txt').is_file() and configure:
        # CMake would otherwise silently fall back to the system ROCm default.
        require(cpu or (rocm and (Path(rocm) / 'bin/hipcc').is_file()),
                'set VEGAJET_ROCM_PATH to the qualified TheRock toolchain before configuring GPU builds')
        cmd = ['cmake', '-S', str(root), '-B', str(build), '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
               '-DVEGAJET_CPU_ONLY=' + ('ON' if cpu else 'OFF')]
        if shutil.which('ccache'):
            cmd += ['-DCMAKE_C_COMPILER_LAUNCHER=ccache', '-DCMAKE_CXX_COMPILER_LAUNCHER=ccache']
        if not cpu:
            cmd += ['-DVEGAJET_ROCM_PATH=' + rocm]
        run(cmd, root, env=clean_env(), failure=ENV_BLOCKER)
    cache = read_cache(build)
    require(Path(cache.get('CMAKE_HOME_DIRECTORY', '')).resolve() == root,
            f'Ninja build {build} belongs to a different source checkout')
    require(cache.get('VEGAJET_CPU_ONLY') == ('ON' if cpu else 'OFF'),
            f'{build} has the wrong VEGAJET_CPU_ONLY setting')
    if not cpu:
        for key in ('VEGAJET_HIPCC', 'VEGAJET_LLVM_OBJDUMP', 'VEGAJET_OFFLOAD_BUNDLER'):
            require(Path(cache.get(key, '/')).is_file(), f'{build}: {key} is missing')
        require(not rocm or Path(cache.get('VEGAJET_ROCM_PATH', '/')).resolve() == Path(rocm).resolve(),
                f'{build} uses ROCm {cache.get("VEGAJET_ROCM_PATH")!r}, not VEGAJET_ROCM_PATH={rocm!r}')
    return cache


def ninja(root, build, jobs, *targets):
    return run(['ninja', '-C', str(build), '-j', str(min(jobs, 8)), *targets], root, env=clean_env())


def changed_paths(root, parent):
    tracked = git(root, 'diff', '--name-only', '--no-renames', '-z', parent, '--')
    untracked = git(root, 'ls-files', '--others', '--exclude-standard', '-z')
    return set(filter(None, (tracked + untracked).split('\0')))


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


def hsaco_targets(root, build, cache):
    hsaco = under(build, cache.get('VEGAJET_HSACO_DIR', 'hsaco'))
    targets = run(['ninja', '-C', str(build), '-t', 'targets', 'all'], root, capture=True)
    objects = {}
    for target, _, rule in (row.rpartition(': ') for row in targets.splitlines()):
        if target.endswith('.hsaco') and rule == 'CUSTOM_COMMAND':
            obj = under(build, target)
            if obj.parent == hsaco:
                objects.setdefault(obj, target)
    require(objects, 'no .hsaco targets in the configured Ninja graph')
    return objects


def hsaco_inputs(root, build, target):
    query = run(['ninja', '-C', str(build), '-t', 'query', target], root, capture=True)
    return tuple(line.strip() for line in query.partition('  outputs:')[0].splitlines()[2:])


def hsaco_recipes(root, build, cache, objects, object_inputs):
    """Compare the generated rule and every RHS dependency, not its consumers."""
    roots = {str(root): '$SOURCE', cache['CMAKE_HOME_DIRECTORY']: '$SOURCE',
             str(build): '$BUILD', cache.get('CMAKE_CACHEFILE_DIR', str(build)): '$BUILD'}
    rocm = cache.get('VEGAJET_ROCM_PATH')
    if rocm:
        # Compare actual toolchain locations (build_signature checks these),
        # not which spelling of an equivalent symlink CMake preserved.
        roots[rocm] = roots[str(Path(rocm).resolve())] = '$ROCM'
    pattern = re.compile('|'.join(re.escape(p) + r'''(?=[/\s"']|$)''' for p in sorted(roots, key=len, reverse=True)))

    def normalize(value):
        return pattern.sub(lambda match: roots[match[0]], value)
    compdb = json.loads(run(['ninja', '-C', str(build), '-t', 'compdb', 'CUSTOM_COMMAND'], root, capture=True))
    commands = {entry['output']: entry['command'] for entry in compdb}
    recipes = {}
    includes = {}
    for obj, target in objects.items():
        require(target in commands, f'missing recipe for {target}', BUILD_ISA_FAIL)
        inputs = object_inputs[obj]
        # A generated input can change without its filename changing. Existing
        # gate executables are validators, not compiler inputs; any other
        # generated dependency keeps this object in the strict scan.
        def source_or_gate(entry):
            if entry in {'vj_hsaco_gate', 'vj_isa_scan'}:
                return True
            if entry.startswith('|| '):
                # CMake adds these host-link/CUDA ordering edges via the gate
                # executables. Unknown order-only targets may generate a header.
                return entry[3:] in {'vj_hsaco_gate', 'vj_isa_scan', 'libvegajet_core.a',
                                    'libvj_planner.a', 'vj_offload_cuda'}
            p = Path(entry.removeprefix('| '))
            return (p.is_absolute() and p.resolve().is_relative_to(root)
                    and not p.resolve().is_relative_to(build) and p.is_file())

        if not all(map(source_or_gate, inputs)):
            continue
        direct = {p.relative_to(root).as_posix() for entry in inputs
                  if (p := under(build, entry.removeprefix('| '))).is_relative_to(root)
                  and not entry.startswith('|| ')}
        recipes[obj.name] = (normalize(commands[target]), tuple(map(normalize, inputs)),
                             frozenset(include_closure(root, direct, includes)))
    return recipes


def changes_build(sources):
    return any(p == 'CMakeLists.txt' or p.startswith('cmake/') or p.endswith('/CMakeLists.txt') for p in sources)


def affected_objects(ctx, build, cache, baseline=None):
    """Use CMake/Ninja's actual code-object inputs, not filenames or timestamps."""
    root = ctx.root
    objects = hsaco_targets(root, build, cache)
    sources = ctx.changed
    kernel_sources = {p for p in sources if p.endswith(('.hip', '.hiph'))}
    gate_inputs = {GATE_MANIFEST, 'core/hsaco_gate.cpp', 'core/hsaco_gate.hpp',
                   'core/hsaco_isa_scan.cpp', 'core/hsaco_isa_scan.hpp', 'tools/hsaco_gate_main.cpp',
                   'tools/vj_isa_scan_main.cpp'}
    if GATE_MANIFEST in sources and baseline is not None:
        # Compare what the compiler consumes, not a second manifest parser.
        table = Path('generated/hsaco_gates.inc')
        current_table, base_table = build / table, baseline[1] / table
        if current_table.is_file() and base_table.is_file() and current_table.read_bytes() == base_table.read_bytes():
            gate_inputs.remove(GATE_MANIFEST)
    inputs = {obj: hsaco_inputs(root, build, target) for obj, target in objects.items()} if sources else {}
    current = hsaco_recipes(root, build, cache, objects, inputs) if inputs else {}
    # Ninja does not invalidate downstream outputs for order-only dependencies.
    # Rebuild unknown rules on any change, including non-CMake generator inputs.
    selected = {obj: target for obj, target in objects.items() if inputs and obj.name not in current}
    for obj in selected:
        obj.unlink(missing_ok=True)
    if sources & gate_inputs or (changes_build(sources) and baseline is None):
        return objects
    covered = set()
    if changes_build(sources) and baseline is not None:
        base_root, base_build = baseline
        base_cache = read_cache(base_build)
        base_objects = hsaco_targets(base_root, base_build, base_cache)
        removed = {obj.name for obj in base_objects} - {obj.name for obj in objects}
        require(not removed, 'code objects removed from the Ninja graph: ' + ', '.join(sorted(removed)), BUILD_ISA_FAIL)
        base_inputs = {obj: hsaco_inputs(base_root, base_build, target) for obj, target in base_objects.items()}
        previous = hsaco_recipes(base_root, base_build, base_cache, base_objects, base_inputs)
        for obj, target in objects.items():
            old, new = previous.get(obj.name), current.get(obj.name)
            if new is not None and new != old:
                selected[obj] = target
            if new is not None and (old is None or old[2] != new[2]):
                obj.unlink(missing_ok=True)  # A transitive include may have disappeared from the checkout.
    candidates = (sources if baseline is not None else
                  {p for p in sources if p.startswith(('core/', 'ops/', 'ir/', 'models/', 'include/'))})
    includes = {}
    if candidates:
        for obj, target in objects.items():
            direct = set()
            for entry in inputs[obj]:
                path = under(build, entry.lstrip('|').strip())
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


def scan_isa(root, tools, objects):
    reports = []
    for tool in ('vj_hsaco_gate', 'vj_isa_scan'):
        proc = run_process([str(tools / tool), *map(str, objects)], cwd=root, env=clean_env(),
                           capture_output=True, text=True)
        print(proc.stdout, end='')
        print(proc.stderr, end='', file=sys.stderr)
        reports.append(proc)
    return isa_evidence(reports[0].stdout, reports[0].stderr, reports[1].stdout), all(
        proc.returncode == 0 for proc in reports)


def tier_isa(ctx):
    root, args = ctx.root, ctx.args
    evidence = ctx.feedback.setdefault('tier0', {})
    require((root / GATE_MANIFEST).is_file(), 'missing HSACO gate manifest')
    build = under(root, args.isa_build)
    cache = configured(root, build, cpu=False, configure=args.configure)
    # --fast builds only the gate tools and the affected code objects, not the whole production binary.
    ninja(root, build, args.jobs, *(() if args.fast else ('vegajet',)), 'vj_hsaco_gate', 'vj_isa_scan')
    baseline = None
    if args.baseline_build is not None:
        from vj_judge_rig import build_signature
        base_build = under(root, args.baseline_build)
        base_root = (under(root, args.baseline_repo) if args.baseline_repo else
                     Path(read_cache(base_build).get('CMAKE_HOME_DIRECTORY', '')).resolve())
        require(base_root != root and base_build != build and git(base_root, 'rev-parse', 'HEAD') == ctx.fields['parent_sha']
                and not git(base_root, 'status', '--porcelain', '--untracked-files=normal'),
                'ISA graph baseline must be a separate clean checkout at --parent-sha')
        configured(base_root, base_build, cpu=False, configure=args.configure)
        # Let Ninja regenerate an existing baseline graph after checkout changes.
        ninja(base_root, base_build, args.jobs, 'build.ninja')
        require(build_signature(read_cache(base_build)) == build_signature(cache),
                'ISA graph baseline and candidate build settings differ')
        baseline = (base_root, base_build)
    objects = affected_objects(ctx, build, cache, baseline)
    print(f'Tier 0: strict ISA on {len(objects)} code object(s)' + (' (parent build graph compared)' if baseline else ''))
    ninja(root, build, args.jobs, *objects.values())
    observed, ok = scan_isa(root, build, objects)
    evidence['candidate'] = observed
    if baseline:
        base_root, base_build = baseline
        names = {path.name for path in objects}
        base_objects = {path: target for path, target in hsaco_targets(base_root, base_build, read_cache(base_build)).items()
                        if path.name in names}
        if base_objects:
            try:
                ninja(base_root, base_build, args.jobs, *base_objects.values())
                previous, _ = scan_isa(base_root, build, base_objects)
                evidence['baseline'] = previous
                evidence['delta'] = {name: differences(previous[name], observed[name])
                                     for name in previous.keys() & observed.keys()}
            except (OSError, Reject) as exc:
                evidence['baseline_error'] = str(exc)
    require(len(observed) == len(objects) and all(row.get('kernels') and row.get('scanned_kernels')
                                                  for row in observed.values()),
            'incomplete HSACO gate output', BUILD_ISA_FAIL)
    ctx.fields['vgprs'] = max(row['vgprs'] for row in observed.values())
    ctx.fields['text_bytes'] = max(row['text_bytes'] for row in observed.values())
    require(ok and all(row['metadata_ok'] and row['isa_ok'] and row['sgpr_spills'] == row['private_spill_bytes'] == 0
                       and row['text_bytes'] < 24576 and row['instructions'] and row['lds_dword_loads'] == 0
                       for row in observed.values()),
            'strict ISA limits failed; inspect gate metrics above', BUILD_ISA_FAIL)
    # CMake's native gate enforces the manifest's stream/tiled VGPR ceilings and ratchets.
    objdump = os.environ.get('LLVM_OBJDUMP', 'llvm-objdump-18')
    with tempfile.TemporaryDirectory(prefix='vj-isa-') as tmp:
        listing = Path(tmp) / 'disassembly.txt'
        with listing.open('wb') as stream:
            proc = run_process([objdump, '-d', '--mcpu=' + cache.get('VEGAJET_GFX_ARCH', 'gfx906'),
                                   *map(str, objects)], stdout=stream, cwd=root, env=clean_env())
        require(proc.returncode == 0 and listing.stat().st_size > 0, 'LLVM could not disassemble the code objects',
                BUILD_ISA_FAIL)
        text_scan = run_process([str(build / 'vj_isa_scan'), '--text', str(listing)], cwd=root, env=clean_env(),
                                capture_output=True, text=True)
        print(text_scan.stdout, end='')
        print(text_scan.stderr, end='', file=sys.stderr)
        evidence['disassembly'] = dict(exit_code=text_scan.returncode,
                                       findings=[line.strip() for line in text_scan.stdout.splitlines()
                                                 if line.startswith('  ')])
        require(text_scan.returncode == 0, 'disassembly ISA scan rejected the code objects', BUILD_ISA_FAIL)
    run(['bash', 'tools/privacy_audit.sh'], root)


def parse_op_summary(output, op, *, evidence=None, arm='candidate'):
    lines = [line for line in output.splitlines() if line.lstrip().startswith('{')]
    require(len(lines) == 1, 'expected exactly one GPU operator JSON summary', PARITY_FAIL)
    try:
        summary = json.loads(lines[0])
        json.dumps(summary, allow_nan=False)
    except ValueError as exc:
        raise Reject(PARITY_FAIL, 'malformed GPU operator JSON summary') from exc
    require(isinstance(summary, dict) and summary.get('op') == op, 'operator summary name mismatch', PARITY_FAIL)
    if evidence is not None:
        evidence[arm] = summary
    shapes = summary.get('shapes')
    if not isinstance(shapes, list) or not shapes or not all(isinstance(s, dict) and s for s in shapes):
        raise Reject(PARITY_FAIL, 'operator summary has no shape evidence')
    for key in ('oracle_ok', 'determinism_ok', 'staleness_ok', 'sync_ok', 'physics_ok'):
        require(summary.get(key) is True, f'operator rejected: {key} is not true', PARITY_FAIL)

    def metrics(record):
        values = []
        for key, upper in (('median_us', math.inf), ('hbm_gbps', math.inf), ('eff_pct', 105)):
            value = record.get(key)
            if (not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 <= value <= upper
                    or value == math.inf or (key == 'median_us' and value <= 0)):
                raise Reject(PARITY_FAIL, f'invalid operator {key}')
            values.append(value)
        return values

    aggregate = metrics(summary)
    if op in GPU_OPERATORS:
        rows = sorted(map(metrics, shapes), key=lambda row: row[0])
        require(aggregate == rows[len(rows) // 2], 'operator summary must match the middle measured shape', PARITY_FAIL)
    for key, maximum in (('vgprs', 40 if op == 'gemv' else 64), ('text_bytes', 24575)):
        value = summary.get(key)
        require(type(value) is int and 0 < value <= maximum, f'invalid operator {key}', BUILD_ISA_FAIL)
    return summary


def gpu_operator(args):
    return args.op is not None and (args.op_gpu or str(args.op) in GPU_OPERATORS or
                                    args.op.stem.removeprefix('bench_op_') in GPU_OPERATORS)


def tier_op(ctx):
    args, root = ctx.args, ctx.root
    baseline = None
    if args.tier == 1 and args.baseline_build is not None and (args.from_xray is not None or gpu_operator(args)):
        baseline = operator_baseline(ctx)

    def measure(op, flags, requested=None):
        if baseline is None:
            return measure_operator(ctx, op, flags, requested)
        evidence = dict(flags=list(flags), requested_shape=requested)
        ctx.feedback.setdefault('tier1', []).append(evidence)
        measure_operator(ctx, op, flags, requested, baseline=baseline, evidence=evidence)
        try:
            return measure_operator(ctx, op, flags, requested, evidence=evidence)
        finally:
            if 'baseline' in evidence and 'candidate' in evidence:
                attach_operator_delta(evidence, evidence['baseline'])

    if args.from_xray is not None:
        coverage = ctx.xray_coverage if ctx.xray_coverage is not None else list(
            xray_shapes(under(root, args.from_xray), GPU_OPERATORS))
        for op, flag, shape in coverage:
            measure(Path(op), [flag], shape)
        return
    if not args.op:
        print('Tier 1: no operator selected (not measured)')
        return
    summary = measure(args.op, args.op_arg)
    if summary is not None:
        ctx.fields.update(metric_ms=summary['median_us'] / 1000, hbm_gbps=summary['hbm_gbps'],
                          vgprs=summary['vgprs'], text_bytes=summary['text_bytes'], parity_ok=1)


def operator_baseline(ctx):
    from vj_judge_rig import build_signature

    args, root = ctx.args, ctx.root
    baseline, candidate = under(root, args.baseline_build), under(root, args.isa_build)
    base_root = (under(root, args.baseline_repo) if args.baseline_repo else
                 Path(read_cache(baseline).get('CMAKE_HOME_DIRECTORY', '')).resolve())
    require(base_root != root and baseline != candidate and git(base_root, 'rev-parse', 'HEAD') == ctx.fields['parent_sha']
            and not git(base_root, 'status', '--porcelain', '--untracked-files=normal'),
            'operator baseline must be a separate clean checkout at --parent-sha')
    base_cache = configured(base_root, baseline, cpu=False, configure=args.configure)
    cache = configured(root, candidate, cpu=False, configure=args.configure)
    require(build_signature(base_cache) == build_signature(cache), 'operator baseline and candidate build settings differ')
    return base_root, baseline, base_cache


def measure_operator(ctx, op, flags, requested=None, *, baseline=None, evidence=None):
    args, root = ctx.args, ctx.root
    if baseline is not None:
        root = baseline[0]
    short_name = re.fullmatch(r'[a-z][a-z0-9_]*', str(op))
    source = under(root, Path('tests') / f'bench_op_{op}.cpp' if short_name else op)
    require(source.parent == root / 'tests' and source.is_file() and source.match('bench_op_*.cpp'),
            '--op must name an existing operator or tests/bench_op_*.cpp source')
    op_name = source.stem.removeprefix('bench_op_')
    gpu = args.op_gpu or op_name in GPU_OPERATORS
    if evidence is None:
        evidence = dict(requested_shape=requested, flags=list(flags))
        ctx.feedback.setdefault('tier1', []).append(evidence)
    evidence['op'] = op_name
    arm = 'baseline' if baseline else 'candidate'
    if baseline is None:
        build = under(root, args.isa_build if gpu else args.cpu_build)
        cache = configured(root, build, cpu=not gpu, configure=args.configure)
    else:
        _, build, cache = baseline
    ninja(root, build, args.jobs, source.stem)
    cmd = [str(build / source.stem), *flags]
    if gpu:
        from vj_judge_rig import Health, bind_journal, check_journal, queue_command, supervisor_identity, worker_deadline
        health = Health()
        runs_dir = under(ctx.root, args.state_dir).parent / 'runs'
        runs_dir.mkdir(parents=True, exist_ok=True)
        hsaco = under(build, cache.get('VEGAJET_HSACO_DIR', 'hsaco'))
        output = Path(tempfile.mkdtemp(prefix='op-', dir=runs_dir))
        evidence[arm + '_artifacts'] = str(output)
        config = output / 'operator.json'
        timeout = lease_seconds(args.rig_timeout)
        worker_deadline(timeout)
        since = bind_journal(health, {}, runs_dir)
        config.write_text(json.dumps(dict(cmd=[*cmd[:1], str(hsaco), *cmd[1:]], timeout=timeout, journal_since=since,
                                          supervisor=supervisor_identity(), lease_deadline=time.monotonic() + timeout)))
        print(f'Operator artifacts: {output}', flush=True)
        cmd = queue_command(root, timeout, [sys.executable, str(ROOT / 'tools/vj_judge.py'),
                                                    '--_op-window', str(config)])
        env = dict(clean_env(), RIG_N_CARDS=str(len(health.cards)), RIG_RESULTS=str(runs_dir))
        env.pop('VJ_GPU_DEVICES', None)
        proc = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True)
        print(proc.stdout, end='')
        print(proc.stderr, end='', file=sys.stderr)
        check_journal(since, output / 'final.kernel.log')
        health.check()
        require(proc.returncode == 0 or any(line.lstrip().startswith('{') for line in proc.stdout.splitlines()),
                f'GPU operator or rig queue exited {proc.returncode} without a summary')
        try:
            summary = parse_op_summary(proc.stdout, op_name, evidence=evidence, arm=arm)
            require((requested is None or measured_shape(summary['shapes'], requested)) and
                    all(measured_filter(summary['shapes'], flag, op_name) for flag in flags if flag.startswith('--shape=')),
                    f'{op_name} did not measure the requested shape', PARITY_FAIL)
        except Reject as exc:
            if baseline:
                raise Reject(ENV_BLOCKER, f'operator baseline rejected: {exc}') from exc
            if exc.status == PARITY_FAIL:
                ctx.fields['parity_ok'] = 0
            raise
        require(proc.returncode == 0, f'GPU operator or rig queue exited {proc.returncode}')
        if not baseline:
            ctx.fields['parity_ok'] = 1
        return summary
    else:
        run(cmd, root, env=clean_env())


def targeted_tests(root, build, regex):
    """Ninja targets of the CTest cases selected by regex (Tier 2a builds nothing else)."""
    listing = run(['ctest', '--test-dir', str(build), '-N', '--tests-regex', regex], root, capture=True,
                  failure=PARITY_FAIL)
    names = set(re.findall(r'^\s*Test\s+#\d+: (\S+)$', listing, re.MULTILINE))
    require(names, f'--test-regex {regex!r} selects no CTest case', PARITY_FAIL)
    targets = run(['ninja', '-C', str(build), '-t', 'targets', 'all'], root, capture=True)
    known = {row.split(':', 1)[0] for row in targets.splitlines()}
    return sorted(names & known)


def run_ctest(ctx, build, regex=None):
    args, root = ctx.args, ctx.root
    cmd = ctest_command(build, root / XFAIL, args.jobs, regex)
    env = clean_env()
    # Avoid spinning OpenMP teams competing with the other parallel CPU tests.
    env.setdefault('OMP_WAIT_POLICY', 'PASSIVE')
    # Exercise this build's CLI, not an unrelated installation or launcher on PATH.
    env.pop('VJ_TEST_SETUP_CLI', None)
    cli = build / 'vegajet'
    if cli.is_file() and os.access(cli, os.X_OK):
        env['VJ_TEST_SETUP_CLI'] = str(cli.resolve())
    proc = run_process(cmd, cwd=root, env=env, capture_output=True, text=True)
    print(proc.stdout, end='')
    print(proc.stderr, end='', file=sys.stderr)
    failed_tests, skipped_tests = [], []
    for name, outcome in re.findall(r'^\s*\d+\s+-\s+(.+?)\s+\(([^)]+)\)', proc.stdout, re.MULTILINE):
        (skipped_tests if outcome == 'Skipped' else failed_tests).append(name)
    result = dict(test_regex=regex, exit_code=proc.returncode,
                  failed_tests=failed_tests, skipped_tests=skipped_tests)
    counts = re.search(r'(\d+) tests failed out of (\d+)', proc.stdout)
    if counts:
        failed, total = map(int, counts.groups())
        result.update(passed_count=total - failed - len(skipped_tests), total_count=total)
    if proc.returncode:
        result['diagnostics_tail'] = (proc.stdout + proc.stderr)[-6000:]
        ctx.fields['parity_ok'] = 0
    ctx.feedback['tier2'] = result
    require(proc.returncode == 0, f'ctest exited {proc.returncode}', PARITY_FAIL)


def tier_smoke(ctx, include_model=True):
    args, root = ctx.args, ctx.root
    build = under(root, args.cpu_build)
    initial = not (build / 'CMakeCache.txt').is_file()
    configured(root, build, cpu=True, configure=args.configure)
    native = any(Path(p).suffix in {'.c', '.cpp', '.cc', '.h', '.hpp', '.cmake'} or p.endswith('CMakeLists.txt')
                 for p in ctx.changed)
    require((build / 'CTestTestfile.cmake').is_file(), f'no configured CTest suite at {build}')
    if args.test_regex:
        # Tier 2a: build and run only the selected cases (the tool unittests guard tools/, which workers cannot edit).
        targets = targeted_tests(root, build, args.test_regex)
        if targets and (args.configure or initial or native):
            ninja(root, build, args.jobs, *targets)
        run_ctest(ctx, build, args.test_regex)
        return
    if args.configure or initial or native:
        ninja(root, build, args.jobs)
    run_ctest(ctx, build)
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


def review(ctx):
    args = ctx.args
    require(args.review_task is not None and args.review_task.is_file(), 'review task card is missing')
    assert args.review_task is not None
    before = set(worktree_residue(ctx.root))
    candidate = git(ctx.root, 'rev-parse', 'HEAD')
    diff_result = run_process(['git', 'diff', '--binary', '--full-index', '--no-ext-diff', '--no-textconv', '--no-renames',
                               ctx.fields['parent_sha'], candidate, '--'], cwd=ctx.root, capture_output=True)
    require(diff_result.returncode == 0, 'could not generate candidate diff')
    diff = diff_result.stdout
    assert isinstance(diff, bytes)
    task_bytes = args.review_task.read_bytes()
    cache_dir = getattr(args, 'review_cache', None)
    evidence = getattr(ctx, 'feedback', {})
    cache_file = None
    receipt = None
    # This opt-in cache is for stable, trusted reviewer policies. Never attest a dirty tracked tree.
    if cache_dir and not any(row.startswith('??') for row in before) and not git(
            ctx.root, 'status', '--porcelain', '--untracked-files=no'):
        review_key = hashlib.sha256(json.dumps([
            SCHEMA_VERSION, ctx.fields['parent_sha'], args.review_cmd, args.task_id, args.worker_id,
            hashlib.sha256(task_bytes).hexdigest(), hashlib.sha256(diff).hexdigest(),
        ]).encode()).hexdigest()
        cache_file = under(ctx.root, cache_dir) / (review_key + '.json')
        receipt = dict(key=review_key, status='PASS')
        if read_json(cache_file) == receipt:
            require(git(ctx.root, 'rev-parse', 'HEAD') == candidate and set(worktree_residue(ctx.root)) <= before,
                    'candidate changed during review cache lookup', BUILD_ISA_FAIL)
            evidence['review'] = dict(cache='hit', status='PASS')
            print('Review: reused exact passing review')
            return
    with tempfile.TemporaryDirectory(prefix='vj-review-') as directory:
        directory = Path(directory)
        task = directory / 'TASK.md'
        task.write_bytes(task_bytes)
        patch = directory / 'candidate.diff'
        patch.write_bytes(diff)
        env = dict(clean_env(), VJ_TASK_FILE=str(task), VJ_DIFF_FILE=str(patch), VJ_TOOL_ROOT=str(ROOT),
                   VJ_TASK_ID=args.task_id, VJ_WORKER_ID=args.worker_id, PYTHONDONTWRITEBYTECODE='1')
        for key in ('GIT_DIR', 'GIT_COMMON_DIR', 'GIT_INDEX_FILE', 'GIT_WORK_TREE'):
            env.pop(key, None)
        proc = run_process(['/bin/sh', '-c', args.review_cmd], cwd=directory, env=env, input=diff)
    evidence['review'] = dict(cache='miss' if cache_file else 'disabled', exit_code=proc.returncode)
    require(proc.returncode == 0, f'reviewer rejected candidate (exit {proc.returncode})', BUILD_ISA_FAIL)
    # Only what appeared or changed during the review counts: earlier build or ledger residue is not the reviewer's.
    require(git(ctx.root, 'rev-parse', 'HEAD') == candidate and set(worktree_residue(ctx.root)) <= before,
            'reviewer changed or polluted candidate worktree', BUILD_ISA_FAIL)
    if cache_file and receipt:
        write_json(cache_file, receipt)
    evidence['review']['status'] = 'PASS'


def worktree_residue(root):
    """Changed, untracked or ignored paths, minus Python bytecode caches (harness imports, never review output)."""
    rows = git(root, 'status', '--porcelain', '--untracked-files=all', '--ignored=matching').splitlines()
    return [row for row in rows if '__pycache__/' not in row and not row.endswith('.pyc')]


class Context:
    def __init__(self, args):
        self.args = args
        self.root = args.repo.resolve()
        self.fields = dict(parent_sha='', candidate_sha='', worker_id=args.worker_id,
                           model_id=args.model_id, task_id=args.task_id, tier=args.tier)
        self.changed = set()
        self.stages = {}
        self.feedback = {}
        self.failed_stage = None
        self.xray_coverage: list | None = None

    def stage(self, name, fn, *args, **kwargs):
        """Run one gate stage and accumulate its wall seconds (recorded even when the stage rejects)."""
        t0 = time.monotonic()
        try:
            return fn(*args, **kwargs)
        except Exception:
            self.failed_stage = name
            raise
        finally:
            self.stages[name] = self.stages.get(name, 0.0) + time.monotonic() - t0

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
    ap.add_argument('--isa-build', type=Path, default=default_isa_build(),
                    help='GPU Ninja build (default: $VJ_ISA_BUILD, else $DEV_BULK/vj-universal/gpu-gate when configured)')
    ap.add_argument('--configure', action='store_true', help='initialize a missing Ninja build')
    ap.add_argument('--fast', action='store_true', help='Tier 0: build only gate tools and affected code objects')
    ap.add_argument('--test-regex', help='Tier 2a: build and run only the matching CTest cases')
    ap.add_argument('--promotion', action='store_true', help='require prerequisites for promotion of a changed candidate')
    ap.add_argument('--op', type=Path, help='GPU operator short name or legacy tests/bench_op_*.cpp path')
    ap.add_argument('--op-arg', action='append', default=[])
    ap.add_argument('--op-gpu', action='store_true')
    ap.add_argument('--from-xray', type=Path, help='Tier 1: run each supported exact shape in xray_shapes.json')
    ap.add_argument('--feedback', type=Path, help='judge feedback output (default: STATE_DIR/judge_feedback.json)')
    ap.add_argument('--baseline-build', type=Path, help='production build from a clean parent checkout')
    ap.add_argument('--baseline-repo', type=Path, help='parent checkout when initializing a baseline build')
    ap.add_argument('--model', type=Path)
    ap.add_argument('--prompt')
    ap.add_argument('--tp', type=int, default=1)
    ap.add_argument('--tokens', type=int, default=48)
    ap.add_argument('--warm-hsaco', action='store_true', help='Tier 3: resident weights, cold confirmation of wins')
    ap.add_argument('--certify-only', action='store_true', help='cold Tier 3 repeatability on identical clean revisions only')
    ap.add_argument('--rig-timeout', type=int, default=600)
    ap.add_argument('--review-cmd', help='trusted shell reviewer')
    ap.add_argument('--review-cache', type=Path, help='opt-in exact PASS cache directory for a stable trusted reviewer')
    ap.add_argument('--review-task', type=Path, help=argparse.SUPPRESS)
    ap.add_argument('--wall-deadline', type=float, help=argparse.SUPPRESS)
    return ap


def main(argv=None):
    from vj_judge_rig import evaluate, operator_worker, worker_main, guarded_window
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) == 2 and argv[0] == '--_rig-window':
        return guarded_window(worker_main, Path(argv[1]))
    if len(argv) == 2 and argv[0] == '--_op-window':
        return guarded_window(operator_worker, Path(argv[1]))
    args = parser().parse_args(argv)
    ctx = Context(args)
    status, reason = PASS, ''
    token = DEADLINE.set(args.wall_deadline)
    try:
        require(args.jobs > 0, '--jobs must be positive')
        require(args.wall_deadline is None or math.isfinite(args.wall_deadline), 'invalid wall deadline')
        ctx.prepare()
        from vj_judge_rig import check_certification
        check_certification(ctx)
        require(args.from_xray is None or (args.tier == 1 and args.op is None and not args.op_arg and not args.op_gpu),
                '--from-xray is a Tier 1 alternative to --op, --op-arg and --op-gpu')
        if args.from_xray is not None:
            ctx.xray_coverage = ctx.stage('shape_input_s', xray_shapes, under(ctx.root, args.from_xray), GPU_OPERATORS)
        stage = ctx.stage
        if args.promotion and (ctx.changed or args.tier == 3) and args.tier:
            require(args.tier != 1 or args.op is not None or args.from_xray is not None,
                    'Tier 1 cannot promote changes without an operator benchmark')
            native = any(Path(path).suffix in {'.cpp', '.cc', '.c', '.hpp', '.h', '.hip', '.hiph', '.cuh'}
                         for path in ctx.changed)
            if args.tier == 3 or native or gpu_operator(args) or args.from_xray is not None:
                stage('build_isa_s', tier_isa, ctx)
            else:
                stage('privacy_s', run, ['bash', 'tools/privacy_audit.sh'], ctx.root)
            if args.tier in (1, 3):
                stage('tests_s', tier_smoke, ctx, include_model=False)
        if args.tier == 3:
            stage('tier1_s', tier_op, ctx)
            if args.review_cmd:
                stage('review_s', review, ctx)
            stage('tier3_s', evaluate, ctx)
        else:
            stage(('build_isa_s', 'tier1_s', 'tests_s')[args.tier], (tier_isa, tier_op, tier_smoke)[args.tier], ctx)
            if args.review_cmd:
                stage('review_s', review, ctx)
        wall_remaining()
    except Reject as exc:
        status, reason = exc.status, str(exc)
    except subprocess.TimeoutExpired:
        status, reason = ENV_BLOCKER, 'maximum wall time exceeded'
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        status, reason = ENV_BLOCKER, str(exc)
    except KeyboardInterrupt:
        status, reason = ENV_BLOCKER, 'interrupted'
    finally:
        DEADLINE.reset(token)
    try:
        run_id = record(under(ctx.root, args.state_dir), under(ctx.root, args.kb_dir),
                        ROOT / 'docs/kb/DEAD_ENDS_SEED.md', status=status, failure_reason=reason, **ctx.fields)
    except (OSError, sqlite3.Error) as exc:
        print(f'ENV_BLOCKER: ledger write/export failed: {exc}', file=sys.stderr)
        return ENV_BLOCKER
    try:
        record_stages(under(ctx.root, args.state_dir), run_id, ctx.stages)
    except (OSError, sqlite3.Error) as exc:
        print(f'stage times not recorded: {exc}', file=sys.stderr)
    try:
        state = under(ctx.root, args.state_dir)
        evidence = dict(schema_version=SCHEMA_VERSION, run_id=run_id, status=STATUSES[status], reason=reason,
                        failed_stage=ctx.failed_stage, stages_s=ctx.stages, **ctx.fields, evidence=ctx.feedback)
        write_json(state / 'judge_feedback' / run_id / 'judge_feedback.json', evidence)
        feedback_path = under(ctx.root, args.feedback) if args.feedback else state / 'judge_feedback.json'
        write_json(feedback_path, evidence)
        print(f'Judge feedback: {feedback_path}')
    except (OSError, ValueError) as exc:
        print(f'ENV_BLOCKER: judge feedback write failed: {exc}', file=sys.stderr)
        return ENV_BLOCKER
    if ctx.stages:
        print('stage times: ' + ' '.join(f'{k}={v:.1f}' for k, v in ctx.stages.items()))
    print(f'{STATUSES[status]} tier={args.tier} run_id={run_id}' + (f': {reason}' if reason else ''),
          file=sys.stderr if status else sys.stdout)
    return status


if __name__ == '__main__':
    # Imported rig code and the direct CLI must share exception types.
    sys.modules.setdefault('vj_judge', sys.modules[__name__])
    sys.exit(main())
