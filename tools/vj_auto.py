#!/usr/bin/env python3
"""Optimize a model with the factory, then cold-certify the resulting checkout.

VJ_WORKER and VJ_REVIEW must contain trusted shell commands. GPU work is delegated
only to X-Ray and the judge, which enforce the rig queue and health policy.
"""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROMPT = 'The history of computing begins with'


def eligible_shapes(report):
    rows = report.get('shapes') if isinstance(report, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError('X-Ray has no shape coverage')
    result = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('shape'), dict):
            raise ValueError('invalid X-Ray shape')
        for key in ('wasted_ms', 'wall_share', 'hbm_fraction'):
            value = row.get(key)
            if key == 'hbm_fraction' and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError('invalid X-Ray ' + key)
            if key != 'wasted_ms' and value > 1:
                raise ValueError('invalid X-Ray fraction')
        if row['wall_share'] < .01 or (row['hbm_fraction'] is not None and row['hbm_fraction'] >= .85):
            continue
        if not isinstance(row.get('spec'), str) or not row['spec'] or not row.get('op'):
            print('Unsupported/unmeasured X-Ray shape (not optimized): ' + json.dumps(row['shape'], sort_keys=True))
            continue
        result.append(row)
    return sorted(result, key=lambda x: -x['wasted_ms'])


def profile_tp():
    profile = Path(os.environ.get('VEGAJET_HW_PROFILE') or Path.home() / '.config/vegajet/hw_profile.json')
    try:
        data = json.loads(profile.read_text())
    except (OSError, ValueError):
        return 1
    cards = data.get('gpus') if isinstance(data, dict) else None
    return len(cards) if isinstance(cards, list) and cards else 1


def display(cmd):
    private = {'--review-cmd', '--worker-cmd', '--promotion-cmd'}
    return shlex.join(['<configured-command>' if i and cmd[i - 1] in private else arg
                       for i, arg in enumerate(cmd)])


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True, type=Path)
    p.add_argument('--out-dir', type=Path, help='fresh private run directory (default: unique runs/vj-auto-* directory)')
    p.add_argument('--worker-cmd', default=os.environ.get('VJ_WORKER'))
    p.add_argument('--review-cmd', default=os.environ.get('VJ_REVIEW'))
    p.add_argument('--promotion-cmd', default=os.environ.get('VJ_PROMOTION_CMD'))
    p.add_argument('--prompt', default=DEFAULT_PROMPT)
    p.add_argument('--tp', type=int, default=profile_tp())
    p.add_argument('--tokens', type=int, default=48)
    p.add_argument('--dry-run', action='store_true')
    return p


def commands(a, scan):
    tools = ROOT / 'tools'
    xray = [sys.executable, str(tools / 'vj_xray.py'), 'run', '--model', str(a.model), '--tp', str(a.tp),
            '--prompt', a.prompt, '--bin', str(a.bin), '--hsaco-dir', str(a.isa_build / 'hsaco'),
            '--gate-bin', str(a.isa_build / 'vj_hsaco_gate'), '--out-dir', str(scan),
            '-n', str(a.tokens), '--env', 'VJ_PLAN_AUDIT_JSON=' + str(scan / 'live_audit.json'),
            '--emit-specs', str(scan / 'specs')]
    if getattr(a, 'objdump', None):
        xray += ['--objdump-bin', a.objdump]
    return ([str(a.bin), 'plan', '--model', str(a.model), '--tp', str(a.tp), '--audit-json', str(a.out_dir / 'plan_audit.json')], xray)


def cold_command(a, parent, baseline_repo, baseline_build, no_win):
    cmd = [sys.executable, str(ROOT / 'tools/vj_judge.py'), '--tier', '3', '--repo', str(ROOT),
           '--parent-sha', parent, '--baseline-repo', str(baseline_repo), '--baseline-build', str(baseline_build),
           '--isa-build', str(a.isa_build), '--configure', '--model', str(a.model), '--prompt', a.prompt,
           '--tp', str(a.tp), '--tokens', str(a.tokens)]
    if no_win:
        cmd.append('--certify-only')
    return cmd


def loop_command(a, task, scan):
    cmd = [sys.executable, str(ROOT / 'tools/vj_loop.py'), '--repo', str(ROOT), '--task', str(task),
           '--xray', str(scan / 'xray.json'), '--max-iters', '1', '--worker-cmd', str(a.worker_cmd),
           '--review-cmd', str(a.review_cmd), '--warm-screen']
    if a.promotion_cmd:
        cmd += ['--promotion-cmd', a.promotion_cmd]
    return cmd


def invoke(cmd):
    print('+ ' + display(cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT, check=False).returncode


def git(*args):
    return subprocess.check_output(['git', '-c', 'core.hooksPath=/dev/null', *args], cwd=ROOT,
                                   stderr=subprocess.PIPE, text=True).strip()


def check_checkout(expected):
    if git('status', '--porcelain', '--untracked-files=all') or git('rev-parse', 'HEAD') != expected:
        raise ValueError('controller checkout changed during factory run')


def build_production(build):
    # Use the judge's toolchain validation, ccache environment, and complete HSACO graph.
    from vj_judge import Reject, configured, hsaco_targets, jobs_default, ninja
    try:
        cache = configured(ROOT, build, cpu=False, configure=True)
        targets = hsaco_targets(ROOT, build, cache)
        ninja(ROOT, build, jobs_default(), 'vegajet', 'vj_hsaco_gate', 'vj_isa_scan', *targets.values())
    except Reject as exc:
        raise ValueError('production build blocked: ' + str(exc)) from exc
    return cache.get('VEGAJET_LLVM_OBJDUMP')


def setup(a):
    if not a.worker_cmd or not a.review_cmd:
        raise ValueError('set VJ_WORKER and VJ_REVIEW to trusted commands')
    if not a.model.is_file():
        raise ValueError('model file is missing')
    if not a.prompt or not 1 <= a.tp <= 8 or not 2 <= a.tokens <= 48:
        raise ValueError('invalid prompt, TP or token count')
    if git('status', '--porcelain', '--untracked-files=all'):
        raise ValueError('controller checkout must be clean')
    git('symbolic-ref', 'HEAD')
    head = git('rev-parse', 'HEAD')
    # Keep generated cards and builds outside tracked content and out of shared builds.
    if a.out_dir.exists() or a.out_dir.is_symlink():
        raise ValueError('output directory already exists')
    if a.out_dir.is_relative_to(ROOT):
        if subprocess.run(['git', 'check-ignore', '-q', '--', str(a.out_dir)], cwd=ROOT).returncode:
            raise ValueError('output directory inside checkout must be gitignored')
    a.out_dir.mkdir(parents=True, exist_ok=False)
    return head


def main(argv=None):
    a = parser().parse_args(argv)
    a.model = a.model.absolute()
    bulk = Path(os.environ['DEV_BULK']) / 'builds' if os.environ.get('DEV_BULK') else ROOT / 'runs'
    a.out_dir = (a.out_dir or bulk / ('vj-auto-' + uuid.uuid4().hex)).resolve()
    a.isa_build = a.out_dir / 'build-gpu'
    a.bin = a.isa_build / 'vegajet'
    scan = a.out_dir / 'scan-0000'
    plan, xray = commands(a, scan)
    if a.dry_run:
        for label, cmd in [('plan audit', plan), ('X-Ray', xray),
                           ('warm screen', loop_command(a, scan / 'specs/<selected-spec>', scan)),
                           ('cold winner', cold_command(a, '<original-HEAD>', a.out_dir / 'baseline-src', a.out_dir / 'baseline-build', False)),
                           ('cold no-win', cold_command(a, '<current-HEAD>', a.out_dir / 'baseline-src', a.out_dir / 'baseline-build', True))]:
            print(label + ': ' + display(cmd))
        print('Build private production artifacts before scanning and after each promotion; refresh X-Ray after each keep.')
        return 0
    baseline = a.out_dir / 'baseline-src'
    baseline_added = False
    try:
        original = setup(a)
        a.objdump = build_production(a.isa_build)
        if invoke(plan):
            raise ValueError('plan audit failed')
        data = json.loads((a.out_dir / 'plan_audit.json').read_text())
        if not isinstance(data, dict) or not isinstance(data.get('findings'), list):
            raise ValueError('invalid plan audit')
        failures = {}
        expected = original
        index = 0
        while True:
            check_checkout(expected)
            scan = a.out_dir / ('scan-%04d' % index)
            if scan.exists():
                raise ValueError('scan directory already exists')
            _, xray = commands(a, scan)
            if invoke(xray):
                raise ValueError('X-Ray failed')
            shapes = eligible_shapes(json.loads((scan / 'xray_shapes.json').read_text()))
            while shapes:
                row = shapes.pop(0)
                name = row['spec']
                spec_dir = scan / 'specs'
                task = (spec_dir / name).resolve()
                if task.parent != spec_dir.resolve() or not task.is_file():
                    raise ValueError('invalid or missing emitted spec: ' + name)
                if failures.get(name, 0) >= 5:
                    continue
                spec_data = json.loads(task.read_text())
                if not isinstance(spec_data, dict) or spec_data.get('archive_only'):
                    raise ValueError('invalid or archive-only emitted spec')
                spec_data['tier'] = 3
                judge = spec_data.setdefault('judge', {})
                if not isinstance(judge, dict):
                    raise ValueError('invalid spec judge settings')
                judge.pop('model_env', None)
                judge.pop('baseline_build', None)
                judge.update(model=str(a.model), prompt=a.prompt, tp=a.tp, tokens=a.tokens)
                selected = scan / 'selected_spec.json'
                selected.write_text(json.dumps(spec_data))
                before = git('rev-parse', 'HEAD')
                if before != expected:
                    raise ValueError('HEAD changed before optimization attempt')
                rc = invoke(loop_command(a, selected, scan))
                if rc == 4 or rc not in (0, 1, 2, 3):
                    raise ValueError('optimization loop blocked (exit %s)' % rc)
                after = git('rev-parse', 'HEAD')
                if rc == 0:
                    if before == after:
                        raise ValueError('loop passed without a promotion')
                    expected = after
                    a.objdump = build_production(a.isa_build)
                    index += 1
                    break
                if before != after:
                    raise ValueError('HEAD changed on rejected attempt')
                failures[name] = failures.get(name, 0) + 1
                if failures[name] == 5:
                    print('Moving on after five rejections: ' + name)
                shapes.insert(0, row)
            else:
                check_checkout(expected)
                current = git('rev-parse', 'HEAD')
                if current != expected:
                    raise ValueError('HEAD changed before certification')
                no_win = current == original
                parent = current if no_win else original
                if invoke(['git', '-c', 'core.hooksPath=/dev/null', 'worktree', 'add', '--detach', str(baseline), parent]):
                    raise ValueError('could not create clean baseline checkout')
                baseline_added = True
                rc = invoke(cold_command(a, parent, baseline, a.out_dir / 'baseline-build', no_win))
                if rc:
                    raise ValueError('cold certification failed (exit %s)' % rc)
                print('Cold certification passed; unsupported shapes, if any, were not optimized.')
                return 0
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print('vj_auto: ' + str(exc), file=sys.stderr)
        return 4
    finally:
        if baseline_added:
            if invoke(['git', '-c', 'core.hooksPath=/dev/null', 'worktree', 'remove', '--force', '--', str(baseline)]):
                print('vj_auto: baseline checkout cleanup failed: ' + str(baseline), file=sys.stderr)


if __name__ == '__main__':
    sys.exit(main())
