#!/usr/bin/env python3
"""Single entry point of the optimization loop; keeps only judged diffs.

spec selection (vj_orchestrate, when --task is omitted) -> TASK.md (vj_pack_task + measured
wins from vj_opt_store) -> detached worktree + time-limited --worker-cmd -> optional Tier 1 knob
sweep (vj_autotune) -> fast gates (Tier 0 on kernel edits, Tier 1 op vs. the parent, Tier 2a
targeted CTest) -> for winners only: vj_judge full gates, --review-cmd, Tier 3 -> promote or archive.
"""

from __future__ import annotations

import argparse
import dataclasses
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path

from vj_autotune import parse_knob, tune
from vj_judge import (BUILD_ISA_FAIL, ENV_BLOCKER, GPU_OPERATORS, NO_SPEEDUP, PARITY_FAIL, PASS, Reject, clean_env,
                      configured, jobs_default, ninja, read_cache)
from vj_judge_feedback import SCHEMA_VERSION, attach_operator_delta, read_json, retry_card, write_json
from vj_judge_rig import build_signature, is_evdi_display
from vj_opt_store import STATUSES, cached_baseline, completed, plateau, record, record_attempt, store_baseline
from vj_orchestrate import read_xray, select_next
from vj_pack_task import ROOT, check_file, judge_command, load_task, task_markdown


class OutOfScope(Exception):
    pass


def git(root, *args):
    return subprocess.check_output(['git', '-c', 'core.hooksPath=/dev/null', *args], cwd=root,
                                   stderr=subprocess.PIPE, text=True).rstrip('\n')


def check_main(root, expected=None):
    if git(root, 'status', '--porcelain', '--untracked-files=all'):
        raise ValueError('controller worktree is dirty; refusing to run or promote')
    branch = git(root, 'symbolic-ref', 'HEAD')
    head = git(root, 'rev-parse', 'HEAD')
    if expected is not None and (branch, head) != expected:
        raise ValueError('controller branch or HEAD changed during the attempt; refusing to promote')
    return branch, head


def check_scope(root, parent, allowed, task_bytes, git_link):
    link = root / '.git'
    card = root / 'TASK.md'
    if link.is_symlink() or not link.is_file() or link.read_bytes() != git_link:
        raise OutOfScope('worker changed the worktree Git link')
    if card.is_symlink() or not card.is_file() or card.read_bytes() != task_bytes:
        raise OutOfScope('worker changed TASK.md')
    if git(root, 'rev-parse', 'HEAD') != parent:
        raise OutOfScope('worker changed the detached HEAD')
    try:
        git(root, 'symbolic-ref', '-q', 'HEAD')
    except subprocess.CalledProcessError as exc:
        if exc.returncode != 1:
            raise
    else:
        raise OutOfScope('worker attached the worktree to a branch')
    index = git(root, 'ls-files', '-v', '-z')
    if any(not entry.startswith('H ') for entry in index.split('\0') if entry):
        raise OutOfScope('worker changed index visibility flags or left unmerged entries')
    rows = git(root, '-c', 'core.fileMode=true', 'status', '--porcelain=v1', '-z', '--no-renames',
               '--untracked-files=all', '--ignored=matching').split('\0')
    changed = set()
    forbidden = set()
    for row in filter(None, rows):
        status, name = row[:2], row[3:]
        if status == '??' and name == 'TASK.md':
            continue
        if name not in allowed or status not in {' M', 'M ', 'MM'}:
            forbidden.add(name)
        else:
            try:
                check_file(root, name)
            except ValueError:
                forbidden.add(name)
            changed.add(name)
    if forbidden:
        raise OutOfScope('edits outside the task allowlist or non-regular edits: ' + ', '.join(sorted(forbidden)))
    # Mode changes are not file content edits. Compare both index and filesystem
    # to the approved base, since one can cancel out the other's diff.
    for revisions in [('--cached', parent), (parent,)]:
        output = git(root, '-c', 'core.fileMode=true', 'diff', '--raw', '--no-renames', '--no-abbrev', *revisions)
        if any(line[1:7] != line[8:14] for line in output.splitlines() if line.startswith(':')):
            raise OutOfScope('worker changed a tracked file mode')
    return sorted(changed)


def remaining(deadline):
    if deadline is None:
        return None
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError('maximum wall time exceeded')
    return seconds


def bounded(command, *, cwd, env, deadline):
    proc = subprocess.Popen(command, cwd=cwd, env=env, start_new_session=True)
    try:
        return proc.wait(timeout=remaining(deadline))
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError('maximum wall time exceeded') from exc
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


def run_worker(command, worktree, task, worker_id, deadline=None):
    env = dict(os.environ, VJ_TASK_FILE=str(worktree / 'TASK.md'), VJ_TASK_ID=task.id,
               VJ_WORKER_ID=worker_id, PYTHONDONTWRITEBYTECODE='1')
    # Do not let inherited Git environment redirect worker operations to the
    # controller's index or path. The POSIX shell command itself is caller-owned.
    for key in ('GIT_DIR', 'GIT_COMMON_DIR', 'GIT_INDEX_FILE', 'GIT_WORK_TREE'):
        env.pop(key, None)
    return bounded(['/bin/sh', '-c', command], cwd=worktree, env=env, deadline=deadline)


RUN_ID = re.compile(r'\btier=\d run_id=([0-9a-f]{32})\b')


def slot_build(worktree, kind):
    """Build tree of a loop slot. Every slot is <slot>/src (the git worktree) next to <slot>/build-<kind>, so every
    compiler command line sees the same ../src/... paths: with CCACHE_BASEDIR the shared ccache hits across the
    candidate, the baseline and every later run (a fresh slot measured 98.5% hits) and nothing lands in the worktree,
    which the cleanliness checks scan."""
    return worktree.parent / f'build-{kind}'


def slot_peer(worktree, name):
    return worktree.parent.with_name(name) / 'src'


def judge_env():
    env = clean_env()
    if os.environ.get('VJ_PARITY_TRACE') == '1':
        env['VJ_PARITY_TRACE'] = '1'  # Only the judge selects the mismatching step for a separate replay.
    return env


def fast_judge(args, task, root, state, worktree, builds, parent, *flags):
    """One fast-stage judge call, ledgered as TASK:fast so it cannot mask or reset the task's plateau."""
    feedback_path = builds / 'fast-judge-feedback.json'
    feedback_path.unlink(missing_ok=True)
    cmd = [sys.executable, str(ROOT / 'tools/vj_judge.py'), *flags, '--repo', str(worktree), '--parent-sha', parent,
           '--state-dir', str(state), '--kb-dir', str(root / 'docs/kb'), '--worker-id', args.worker_id,
           '--task-id', f'{task.id}:fast', '--configure', '--isa-build', str(slot_build(worktree, 'gpu')),
           '--cpu-build', str(slot_build(worktree, 'cpu')), '--feedback', str(feedback_path)]
    if args.deadline is not None:
        cmd += ['--wall-deadline', str(args.deadline)]
    proc = subprocess.run(cmd, cwd=worktree, env=judge_env(), capture_output=True, text=True)
    print(proc.stdout, end='')
    print(proc.stderr, end='', file=sys.stderr)
    match = RUN_ID.findall(proc.stdout + proc.stderr)
    feedback = read_json(feedback_path)
    args.last_fast_feedback = feedback if feedback and match and feedback.get('run_id') == match[-1] else None
    row = None
    if match:
        with closing(sqlite3.connect(state / 'vj_opt.db', timeout=30)) as db:
            row = db.execute('SELECT metric_ms, failure_reason FROM runs WHERE run_id=?', (match[-1],)).fetchone()
    metric = row[0] if row and isinstance(row[0], float) and math.isfinite(row[0]) and row[0] > 0 else None
    return proc.returncode, metric, (row[1] if row else '') or f'judge exited {proc.returncode}'


def toolchain_identity(build):
    """The build's toolchain by content, not by path: resolved build settings plus size and mtime of every compiler
    binary they name, so a reinstall or upgrade at the same path changes the identity."""
    try:
        signature = build_signature(read_cache(build))
    except (OSError, ValueError):
        return None
    tools = {}
    for key, value in sorted(signature.items()):
        path = Path(value) if isinstance(value, str) and value.startswith('/') else None
        if path and path.is_file():
            st = path.resolve().stat()
            tools[key] = [str(path.resolve()), st.st_size, st.st_mtime_ns]
    clang = Path(signature.get('VEGAJET_ROCM_PATH') or '/nonexistent') / 'llvm/bin/clang'
    if clang.is_file():
        st = clang.resolve().stat()
        tools['device_clang'] = [str(clang.resolve()), st.st_size, st.st_mtime_ns]
    return signature, tools


def rig_identity(sysfs=Path('/sys/class/drm'), profile=None):
    """What a cached GPU metric was measured on: the calibrated hw_profile.json (clocks, caps, bandwidth) and every
    card's live power cap and active memory clock. A power-cap or clock change therefore invalidates cached numbers.
    None (no caching) when there is no profile or no card."""
    profile = Path(profile or os.environ.get('VEGAJET_HW_PROFILE') or Path.home() / '.config/vegajet/hw_profile.json')
    try:
        ident: list = [hashlib.sha256(profile.read_bytes()).hexdigest()]
    except OSError:
        return None
    for dev in sorted(sysfs.glob('card[0-9]*/device')):
        if not re.fullmatch(r'card[0-9]+', dev.parent.name):
            continue  # DRM connector symlinks are not GPU ranks.
        caps = sorted(dev.glob('hwmon/hwmon*/power1_cap'))
        try:
            vendor = dev / 'vendor'
            if not vendor.exists() and is_evdi_display(dev):
                continue
            if vendor.is_file() and vendor.read_text().strip() != '0x1002':
                continue
            mclk = next((line.strip() for line in (dev / 'pp_dpm_mclk').read_text().splitlines()
                         if line.rstrip().endswith('*')), '')
            cap = caps[0].read_text().strip() if caps else ''
            if not (cap and mclk):
                return None
            ident.append([cap, mclk.strip()])
        except OSError:
            return None
    return ident if len(ident) > 1 else None


def baseline_key(task, build, rig=None):
    """Cache key of the parent's Tier 1 metric: operator flags, the toolchain identity and the rig identity (the
    commit is the other half). None (no caching) when either identity is unknown."""
    flags = gpu_op_flags(task)
    ident = toolchain_identity(build) if flags else None
    rig = rig if rig is not None else (rig_identity() if flags else None)
    if not ident or not rig:
        return None
    return 'tier1:' + hashlib.sha256(json.dumps([flags, ident, rig], sort_keys=True).encode()).hexdigest()[:24]


def gpu_op_flags(task):
    op = next((arg.split('=', 1)[1] for arg in task.judge_args if arg.startswith('--op=')), None)
    if op not in GPU_OPERATORS:
        return None
    return ['--tier', '1', *(arg for arg in task.judge_args if arg.startswith(('--op=', '--op-arg=', '--op-gpu')))]


def fast_gates(args, task, root, state, worktree, builds, parent, changes, base_ms):
    """Cheap gates first; returns a logged rejection status, or None when the candidate earns full gating."""
    stages = []
    if any(path.startswith('ops/kernels/') for path in changes):
        stages.append(('Tier 0', ['--tier', '0', '--fast', *getattr(args, 'fast_isa_baseline', [])]))
    op = gpu_op_flags(task)
    if op:
        stages.append(('Tier 1', op))
    if task.test_regex:
        stages.append(('Tier 2a', ['--tier', '2', '--test-regex', task.test_regex]))
    candidate_ms = None
    for name, flags in stages:
        rc, metric, reason = fast_judge(args, task, root, state, worktree, builds, parent, *flags)
        data = getattr(args, 'last_fast_feedback', None)
        if data and name == 'Tier 1':
            candidate = tier1_measurement(data)
            base = getattr(args, 'parent_op_summary', None)
            if candidate and base:
                attach_operator_delta(data['evidence']['tier1'][0], base)
        if data:
            args.fast_evidence[name] = data
        if rc != PASS:
            if not 1 <= rc <= ENV_BLOCKER:
                raise ValueError(f'judge returned unexpected code {rc}')
            return log_rejection(args, task, root, parent, state, rc, f'fast {name}: {reason}', data)
        if name == 'Tier 1':
            candidate_ms = metric
    if op and base_ms is not None and candidate_ms is not None and not candidate_ms < 0.99 * base_ms:
        return log_rejection(args, task, root, parent, state, NO_SPEEDUP,
                             f'fast Tier 1: {candidate_ms:.4f} ms vs parent {base_ms:.4f} ms is not >1.0% faster',
                             getattr(args, 'fast_evidence', {}).get('Tier 1'))
    if stages:
        print('fast gates passed' + (f' (Tier 1 {base_ms:.4f} -> {candidate_ms:.4f} ms)'
                                     if base_ms is not None and candidate_ms is not None else ''))
    return None


def tier1_measurement(data):
    if not data:
        return None
    entries = data.get('evidence', {}).get('tier1', [])
    return entries[0].get('candidate') if len(entries) == 1 else None


def retry_feedback_path(state, task_id):
    return state / 'retry_feedback' / hashlib.sha256(task_id.encode()).hexdigest() / 'judge_feedback.json'


def remember_rejection(args, task, parent, state, status, reason, run_id, data=None):
    previous = data or {}
    fast = getattr(args, 'fast_evidence', {})
    fast = {name: item['evidence'] for name, item in fast.items() if item is not data}
    write_json(retry_feedback_path(state, task.id), dict(
        previous, schema_version=SCHEMA_VERSION, run_id=run_id, task_id=task.id, parent_sha=parent,
        status=STATUSES[status], reason=reason, fast_gates=fast))


def log_rejection(args, task, root, parent, state, status, reason, data=None):
    model_id = next((arg.split('=', 1)[1] for arg in task.judge_args if arg.startswith('--model-id=')), '')
    run_id = record(state, root / 'docs/kb', ROOT / 'docs/kb/DEAD_ENDS_SEED.md', status=status,
                    parent_sha=parent, candidate_sha=data.get('candidate_sha', parent) if data else parent,
                    worker_id=args.worker_id, model_id=model_id,
                    task_id=task.id, tier=task.tier, failure_reason=reason)
    remember_rejection(args, task, parent, state, status, reason, run_id, data)
    print(f'{reason} (run_id={run_id})', file=sys.stderr)
    return status


def xray_brief_path(xray):
    """The Markdown brief behind --xray (a JSON report's sibling xray_brief.md), or None."""
    if xray is None:
        return None
    brief = xray if xray.suffix == '.md' else xray.with_name('xray_brief.md')
    return brief.resolve() if brief.is_file() else None


def autotune_target(args, task):
    """Validate the optional Tier 1 sweep: a GPU operator bench and one allowed HIP module."""
    if not args.autotune_knob:
        return None
    op = next((arg.split('=', 1)[1] for arg in task.judge_args if arg.startswith('--op=')), None)
    if op not in GPU_OPERATORS:
        raise ValueError('--autotune-knob requires a task judge.op naming a GPU operator: ' + ', '.join(sorted(GPU_OPERATORS)))
    modules = [p for p in task.allowed if p.startswith('ops/kernels/') and p.endswith(('.hip', '.hiph'))]
    source = args.autotune_source or (modules[0] if len(modules) == 1 else None)
    if source not in modules:
        raise ValueError('--autotune-source must name one allowed ops/kernels HIP module')
    return op, source


def autotune_step(args, task, root, parent, state, worktree, builds, target):
    """Warm the candidate's GPU build, then run the bounded knob sweep in the worktree."""
    op, source = target
    build = slot_build(worktree, 'gpu')
    try:
        configured(worktree, build, cpu=False, configure=True)
        ninja(worktree, build, jobs_default(), f'bench_op_{op}', 'vj_hsaco_gate', 'vj_isa_scan')
    except Reject as exc:
        return log_rejection(args, task, root, parent, state, exc.status, f'autotune warm-up: {exc}')
    left = remaining(args.deadline)
    sweep = argparse.Namespace(repo=worktree, source=source, isa_build=build, op=op, knob=args.autotune_knob,
                               max_seconds=19.5 if left is None else min(19.5, left - 1),
                               op_args=tuple(a for a in task.judge_args if a.startswith('--op-arg=')),
                               runs_dir=builds / 'autotune')
    try:
        rc = tune(sweep)
    except (Reject, ValueError, OSError, sqlite3.Error, subprocess.SubprocessError) as exc:
        return log_rejection(args, task, root, parent, state, ENV_BLOCKER, f'autotune: {exc}')
    print('autotune: kept winning knobs' if rc == PASS else 'autotune: no >1% win; knobs unchanged')
    return None


def attempt(args, task, root, state, builds, worktree):
    expected = check_main(root)
    parent = expected[1]
    args.attempt_parent = parent
    args.last_fast_feedback = None
    args.fast_evidence = {}
    args.fast_isa_baseline = []
    baseline = slot_peer(worktree, 'baseline')
    baseline_added = False
    git(root, 'worktree', 'add', '--detach', str(worktree), parent)
    try:
        for path in task.allowed:
            if not git(worktree, 'ls-files', '--error-unmatch', '--', path):
                raise ValueError(f'not a tracked editable file: {path}')
            check_file(worktree, path)
        git_link = (worktree / '.git').read_bytes()
        base_ms = False
        args.parent_op_summary = None
        gpu_build = slot_build(worktree, 'gpu')
        op = gpu_op_flags(task)
        if op and not (gpu_build / 'CMakeCache.txt').is_file():
            # A fresh slot needs its compiler identity before the first cache lookup.
            try:
                configured(worktree, gpu_build, cpu=False, configure=True)
            except Reject:
                pass  # The measured judge invocation below reports the actual blocker.
        key = baseline_key(task, gpu_build)
        if key and (parent, key) in args.parent_op_ms:
            base_ms, args.parent_op_summary = args.parent_op_ms[parent, key]
        if base_ms is False and key:
            base_ms = cached_baseline(state, parent, key)
            args.parent_op_summary = read_json(state / 'tier1_baselines' / parent / (key.removeprefix('tier1:') + '.json'))
            if base_ms is not None:
                print(f'parent Tier 1 baseline {base_ms:.4f} ms reused from state/vj_opt.db ({parent[:12]})')
                args.parent_op_ms[parent, key] = (base_ms, args.parent_op_summary)
            else:
                base_ms = False
        if base_ms is False:
            # Measure the parent once in the same build tree; the candidate must beat it by >1%.
            base_ms = None
            if op:
                t_base = time.monotonic()
                rc, base_ms, reason = fast_judge(args, task, root, state, worktree, builds, parent, *op)
                args.clock['baseline_s'] = time.monotonic() - t_base
                if rc != PASS:
                    if rc == ENV_BLOCKER:
                        return log_rejection(args, task, root, parent, state, rc, f'parent Tier 1: {reason}',
                                             args.last_fast_feedback)
                    base_ms = None
                    print(f'parent Tier 1 unmeasured ({reason}); escalation uses the fast gates only', file=sys.stderr)
                else:
                    args.parent_op_summary = tier1_measurement(args.last_fast_feedback)
                    if base_ms and key and key == baseline_key(task, gpu_build):
                        if args.parent_op_summary:
                            write_json(state / 'tier1_baselines' / parent / (key.removeprefix('tier1:') + '.json'),
                                       args.parent_op_summary)
                        store_baseline(state, parent, key, base_ms)
                        args.parent_op_ms[parent, key] = (base_ms, args.parent_op_summary)
        previous = read_json(retry_feedback_path(state, task.id))
        if not previous or previous.get('task_id') != task.id or previous.get('parent_sha') != parent:
            previous = None
        card = task_markdown(task, state, ROOT / 'docs/kb/DEAD_ENDS_SEED.md')
        task_bytes = retry_card(card, previous).encode()
        (worktree / 'TASK.md').write_bytes(task_bytes)
        leash = time.monotonic() + args.worker_timeout_sec
        t_worker = time.monotonic()
        try:
            worker_rc = run_worker(args.worker_cmd, worktree, task, args.worker_id,
                                   leash if args.deadline is None else min(leash, args.deadline))
        except TimeoutError:
            args.clock['worker_s'] = time.monotonic() - t_worker
            if args.deadline is not None and time.monotonic() >= args.deadline:
                raise
            check_main(root, expected)
            return log_rejection(args, task, root, parent, state, BUILD_ISA_FAIL,
                                 f'worker exceeded --worker-timeout-sec={args.worker_timeout_sec:g}')
        args.clock['worker_s'] = time.monotonic() - t_worker
        check_main(root, expected)
        try:
            changes = check_scope(worktree, parent, task.allowed, task_bytes, git_link)
        except OutOfScope as exc:
            log_rejection(args, task, root, parent, state, BUILD_ISA_FAIL, str(exc))
            raise
        if worker_rc:
            return log_rejection(args, task, root, parent, state, BUILD_ISA_FAIL, f'worker exited {worker_rc}')
        if args.autotune:
            blocked = autotune_step(args, task, root, parent, state, worktree, builds, args.autotune)
            if blocked is not None:
                return blocked
            changes = check_scope(worktree, parent, task.allowed, task_bytes, git_link)
        (worktree / 'TASK.md').unlink()  # the local card can contain private paths
        if not changes and args.no_promote:
            # Nothing to review or archive; a judged no-op would read as a passing candidate.
            return log_rejection(args, task, root, parent, state, NO_SPEEDUP, 'worker produced no changes')
        candidate = parent
        if changes:
            git(worktree, 'add', '--', *changes)
            staged = git(worktree, 'diff', '--cached', '--name-only', '-z', '--no-renames').split('\0')
            if set(filter(None, staged)) != set(changes):
                raise OutOfScope('staged changes do not match the reviewed candidate paths')
            git(worktree, '-c', 'commit.gpgSign=false', 'commit', '-qm', f'opt: {task.id}')
            candidate = git(worktree, 'rev-parse', 'HEAD')
            # Review, the full suite and the rig are spent only on candidates that pass the fast gates.
            t_fast = time.monotonic()
            if any(path.startswith('ops/kernels/') for path in changes):
                git(root, 'worktree', 'add', '--detach', str(baseline), parent)
                baseline_added = True
                args.fast_isa_baseline = ['--baseline-repo', str(baseline),
                                          '--baseline-build', str(slot_build(baseline, 'gpu'))]
            rejected = fast_gates(args, task, root, state, worktree, builds, parent, changes, base_ms)
            args.clock['fast_gates_s'] = time.monotonic() - t_fast
            if rejected is not None:
                return rejected
        cmd = judge_command(task)
        full_feedback = builds / 'full-judge-feedback.json'
        full_feedback.unlink(missing_ok=True)
        invocation = [sys.executable, str(ROOT / cmd[0]), *cmd[1:], '--repo', str(worktree),
                      '--parent-sha', parent, '--state-dir', str(state), '--kb-dir', str(root / 'docs/kb'),
                      '--worker-id', args.worker_id, '--configure', '--promotion', '--isa-build', str(slot_build(worktree, 'gpu')),
                      '--cpu-build', str(slot_build(worktree, 'cpu')), '--feedback', str(full_feedback)]
        if args.review_cmd:
            card = builds / 'review-task.md'
            card.write_bytes(task_bytes)
            invocation += ['--review-cmd', args.review_cmd, '--review-task', str(card)]
            if args.review_cache:
                invocation += ['--review-cache', str(state / 'review_cache')]
        has_model = any(flag.startswith('--model=') for flag in task.judge_args)
        has_baseline = any(flag.startswith('--baseline-build=') for flag in task.judge_args)
        prepare_base = (task.tier == 3 or (task.tier == 2 and has_model)) and not (has_baseline and args.max_iters == 1)
        if prepare_base:
            # After a keep, the next iteration compares against the new HEAD.
            if not baseline_added:
                git(root, 'worktree', 'add', '--detach', str(baseline), parent)
                baseline_added = True
            invocation += ['--baseline-repo', str(baseline), '--baseline-build', str(slot_build(baseline, 'gpu'))]
        if task.tier == 3 and getattr(args, 'warm_screen', False):
            invocation.append('--warm-hsaco')
        if args.deadline is not None:
            invocation += ['--wall-deadline', str(args.deadline)]
        # The judge owns build/review cancellation and lets gpuq close its lease.
        t_judge = time.monotonic()
        rc = subprocess.run(invocation, cwd=worktree, env=judge_env()).returncode
        args.clock['judge_s'] = time.monotonic() - t_judge
        if rc == PASS:
            check_main(root, expected)
            remaining(args.deadline)
            if git(worktree, 'rev-parse', 'HEAD') != candidate or git(worktree, 'status', '--porcelain', '--untracked-files=all', '--ignored=matching'):
                raise OutOfScope('candidate changed or became dirty after judging')
            if args.no_promote:
                runs = root / 'runs'
                runs.mkdir(exist_ok=True)
                if runs.is_symlink() or subprocess.run(['git', 'check-ignore', '-q', '--', 'runs/vj-artifact.diff'], cwd=root).returncode:
                    raise ValueError('runs/ must be a non-symlink ignored directory')
                diff = subprocess.check_output(['git', 'diff', '--binary', '--full-index', '--no-ext-diff', '--no-textconv', '--no-renames', parent, candidate, '--'], cwd=worktree)
                with tempfile.NamedTemporaryFile(prefix=f'{task.id}-', suffix='.diff', dir=runs, delete=False) as artifact:
                    artifact.write(diff)
                print(f'archived candidate diff: {artifact.name}')
            elif candidate != parent:
                if args.promotion_cmd:
                    t_promo = time.monotonic()
                    env = dict(clean_env(), VJ_CANDIDATE_GPU_BUILD=str(slot_build(worktree, 'gpu')),
                               VJ_BASE_GPU_BUILD=str(slot_build(baseline, 'gpu')), VJ_CANDIDATE_SHA=candidate,
                               VJ_TASK_ID=task.id, PYTHONDONTWRITEBYTECODE='1')
                    promo = subprocess.run(['/bin/sh', '-c', args.promotion_cmd], cwd=worktree, env=env).returncode
                    args.clock['promotion_s'] = time.monotonic() - t_promo
                    if promo:
                        return log_rejection(args, task, root, parent, state, PARITY_FAIL,
                                             f'promotion gate exited {promo}; candidate {candidate[:12]} not kept')
                git(root, 'merge', '--ff-only', '--no-edit', candidate)
                if git(root, 'rev-parse', 'HEAD') != candidate:
                    raise ValueError('fast-forward did not promote the judged candidate')
                print(f'kept {candidate}')
            else:
                print('pass: no changes to promote')
            retry_feedback_path(state, task.id).unlink(missing_ok=True)
        elif not 1 <= rc <= ENV_BLOCKER:
            raise ValueError(f'judge returned unexpected code {rc}')
        else:
            data = read_json(full_feedback)
            if data and data.get('task_id') == task.id and data.get('candidate_sha') == candidate:
                remember_rejection(args, task, parent, state, rc, data['reason'], data['run_id'], data)
        return rc
    finally:
        if baseline_added:
            git(root, 'worktree', 'remove', '--force', '--', str(baseline))
        git(root, 'worktree', 'remove', '--force', '--', str(worktree))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo', type=Path, default=ROOT)
    ap.add_argument('--task', '--spec', dest='task', type=Path,
                    help='JSON spec (default: next eligible docs/specs entry via vj_orchestrate)')
    ap.add_argument('--xray', type=Path, help='xray_brief.md or JSON used to rank specs when --task is omitted')
    ap.add_argument('--tier', type=int, choices=range(4), help='must match the spec (default: the spec tier)')
    ap.add_argument('--warm-screen', action='store_true',
        help='Tier 3: one model load with device-code hot swap; warm losses stand as screen verdicts, wins and '
             'parity failures are re-run cold (default: every Tier 3 window is cold)')
    ap.add_argument('--max-iters', type=int, required=True)
    ap.add_argument('--worker-cmd', required=True)
    ap.add_argument('--worker-id', default='local')
    ap.add_argument('--worker-timeout-sec', type=float, default=300,
                    help='per-attempt worker limit; a slower worker is rejected and the loop moves on')
    ap.add_argument('--review-cmd', help='trusted shell reviewer; diff on stdin and VJ_DIFF_FILE')
    ap.add_argument('--review-cache', action='store_true', help='reuse exact passing reviews for an unchanged reviewer policy')
    ap.add_argument('--max-wall-min', type=float, help='shared wall-clock budget in minutes')
    ap.add_argument('--no-promote', action='store_true', help='archive a passing diff instead of promoting')
    ap.add_argument('--build-root', type=Path, help='parent directory for disposable Ninja build trees')
    ap.add_argument('--autotune-knob', action='append', type=parse_knob, default=[], metavar='VJ_TUNE_NAME=A,B',
                    help='after the worker, sweep this compile-time knob with the Tier 1 operator gate')
    ap.add_argument('--autotune-source', help='allowed HIP module holding the knobs (default: the only one)')
    ap.add_argument('--promotion-cmd', help='trusted live gate run after a judged PASS and before the fast-forward '
                    '(env VJ_CANDIDATE_GPU_BUILD, VJ_BASE_GPU_BUILD, VJ_CANDIDATE_SHA); nonzero rejects as PARITY_FAIL')
    args = ap.parse_args()
    started = time.monotonic()
    state = None
    try:
        root = Path(git(args.repo, 'rev-parse', '--show-toplevel')).resolve()
        check_main(root)
        state = root / 'state'
        if args.task is None:
            report = read_xray(args.xray) if args.xray else None
            selected = select_next(root / 'docs/specs', root, report, completed(state), 2.0, state)
            if selected is None:
                raise ValueError('no eligible spec: all are attested complete, plateaued, or blocked by requires')
            args.task = Path(selected['spec'])
            print(f'selected spec {selected["task_id"]}' +
                  (f' ({selected["tag"]}, {selected["fraction"]:.0%} of wall)' if selected['fraction'] else ''))
        task = load_task(args.task, root)
        brief = xray_brief_path(args.xray)
        if brief is not None:  # the measured card the selection used, also shown to the worker and reviewer
            task = dataclasses.replace(task, xray_brief=brief)
        args.tier = task.tier if args.tier is None else args.tier
        args.autotune = autotune_target(args, task)
        if args.max_wall_min is not None and (not math.isfinite(args.max_wall_min) or args.max_wall_min <= 0):
            raise ValueError('--max-wall-min must be positive and finite')
        args.deadline = started + args.max_wall_min * 60 if args.max_wall_min is not None else None
        if task.archive_only and not args.no_promote:
            raise ValueError('archive-only task requires --no-promote')
        if args.no_promote and not args.review_cmd:
            raise ValueError('--no-promote requires --review-cmd')
        if args.review_cache and not args.review_cmd:
            raise ValueError('--review-cache requires --review-cmd')

        if task.tier != args.tier or args.max_iters < 1:
            raise ValueError('--tier must match the spec and --max-iters must be positive')
        if not math.isfinite(args.worker_timeout_sec) or args.worker_timeout_sec <= 0:
            raise ValueError('--worker-timeout-sec must be positive and finite')
        args.parent_op_ms = {}
        state.mkdir(exist_ok=True)
        bulk = os.environ.get('DEV_BULK')
        build_root = args.build_root or (Path(bulk) / 'vj-opt-builds' if bulk else Path(tempfile.gettempdir()))
        build_root = build_root.resolve()
        build_root.mkdir(parents=True, exist_ok=True)
        last = ENV_BLOCKER
        with (state / 'vj_loop.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # Stable slot paths (under the lock): <slots>/<slot>/src + <slots>/<slot>/build-*, identical compiler
            # command lines across slots and runs (see slot_build); the trees are wiped before and after every loop.
            worktrees, builds = build_root / 'vj-loop', build_root / 'vj-loop-work'
            for path in (worktrees, builds):
                shutil.rmtree(path, ignore_errors=True)
            git(root, 'worktree', 'prune')
            worktrees.mkdir()
            builds.mkdir()
            try:
                for _ in range(args.max_iters):
                    if plateau(state, task.id):
                        print('Plateau: five consecutive non-passing attempts; provide a new architectural spec.')
                        return NO_SPEEDUP
                    args.clock = {}
                    last = None
                    t_attempt = time.monotonic()
                    try:
                        last = attempt(args, task, root, state, builds, worktrees / 'candidate' / 'src')
                    finally:
                        args.clock['total_s'] = time.monotonic() - t_attempt
                        outcome = STATUSES[last] if isinstance(last, int) and 0 <= last < len(STATUSES) else 'ERROR'
                        print('attempt stages: ' + ' '.join(f'{k}={v:.1f}' for k, v in args.clock.items()))
                        record_attempt(state, task.id, args.worker_id, getattr(args, 'attempt_parent', ''),
                                       outcome, args.clock)
                    # An archived pass leaves the parent unchanged; retrying would redo the same work.
                    if last == ENV_BLOCKER or (last == PASS and args.no_promote):
                        return last
                if plateau(state, task.id):
                    print('Plateau: five consecutive non-passing attempts; provide a new architectural spec.')
                    return NO_SPEEDUP
            finally:
                shutil.rmtree(worktrees, ignore_errors=True)
                shutil.rmtree(builds, ignore_errors=True)
        return last
    except OutOfScope:
        return BUILD_ISA_FAIL
    except (OSError, ValueError, sqlite3.Error, subprocess.CalledProcessError, KeyboardInterrupt) as exc:
        detail = exc.stderr.strip() if isinstance(exc, subprocess.CalledProcessError) and exc.stderr else str(exc)
        print(f'ENV_BLOCKER: {detail or "interrupted"}', file=sys.stderr)
        return ENV_BLOCKER


if __name__ == '__main__':
    sys.exit(main())
