#!/usr/bin/env python3
"""Pack a JSON optimization spec into a deterministic, worker-neutral TASK.md."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from vj_opt_store import TAGS, history, retrieve

ROOT = Path(__file__).resolve().parents[1]
PROTECTED = frozenset({
    'AGENTS.md', 'CLAUDE.md', 'GEMINI.md', 'LICENSE', 'DCO.md', 'CONTRIBUTING.md', 'README.md',
    'THIRD_PARTY_NOTICES.md', 'CMakeLists.txt', 'ops/privacy_baseline.txt', 'ops/kernels/hsaco_gates.txt',
    'docs/CONTRACTS.md', 'docs/PERMANENT_DIRECTIVE.md', 'ops/kernels/vj_qwen4exp.hip', 'ops/qwen4exp_launch.hpp',
    'core/hsaco_gate.cpp', 'core/hsaco_gate.hpp', 'core/hsaco_isa_scan.cpp', 'core/hsaco_isa_scan.hpp',
})
PROTECTED_DIRS = ('tools/', 'tests/', 'cmake/', 'docs/kb/', 'release/', 'state/', 'runs/', 'models/qwen4exp/')
JUDGE_KEYS = {'op': str, 'op_arg': list, 'op_gpu': bool, 'model': str, 'model_id': str,
              'prompt': str, 'tp': int, 'tokens': int, 'jobs': int, 'rig_timeout': int,
              'baseline_build': str, 'model_env': str, 'test_regex': str}


def editable(name):
    if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_./+-]*', name):
        raise ValueError(f'invalid editable path: {name!r}')
    path = PurePosixPath(name)
    if (path.as_posix() != name or '..' in path.parts or any(part.startswith('.') for part in path.parts)
            or name in PROTECTED or name.startswith(PROTECTED_DIRS) or path.name == 'CMakeLists.txt'
            or path.suffix == '.cmake' or name == 'TASK.md'):
        raise ValueError(f'protected or non-canonical editable path: {name}')
    return name


def allowed_paths(names):
    # Three paths admit a shared helper plus its two call sites; anything wider is a new architectural spec.
    if not isinstance(names, list) or not 1 <= len(names) <= 3:
        raise ValueError('allowed_files must contain one to three paths')
    paths = [editable(name) for name in names]
    if len(set(paths)) != len(paths):
        raise ValueError('duplicate editable path')
    return tuple(paths)


def check_file(root, name):
    path = root / name
    if path.resolve() != path or not path.is_file():
        raise ValueError(f'expected a regular non-symlink file: {name}')
    return path


def one_line(text, limit):
    return ' '.join(text.split()).encode('utf-8')[:limit].decode('utf-8', errors='ignore')


@dataclass(frozen=True)
class Task:
    id: str
    objective: str
    metric: str
    ceiling: int | float
    allowed: tuple[str, ...]
    tier: int
    xray_brief: Path | None
    judge_args: tuple[str, ...]
    layout: tuple[str, ...] = ()
    stop: tuple[str, ...] = ()
    stall_tags: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()
    model_env: str | None = None
    archive_only: bool = False
    test_regex: str | None = None  # Tier 2a CTest selection for the loop's fast stage
    parked: str | None = None      # why selection skips this spec (an explicit --task still runs it)


def load_task(spec, root):
    data = json.loads(spec.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('task spec must be a JSON object')
    if set(data) - {'id', 'objective', 'metric', 'ceiling', 'allowed_files', 'tier', 'xray_brief', 'judge',
                    'layout', 'stop', 'stall_tags', 'requires', 'archive_only', 'parked'}:
        raise ValueError('unknown task spec field')
    task_id, objective, metric, ceiling, tier = (data.get(key) for key in ('id', 'objective', 'metric', 'ceiling', 'tier'))
    if not isinstance(task_id, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}', task_id):
        raise ValueError('task id must be a short stable identifier')
    if (not isinstance(objective, str) or not objective.strip() or len(objective.encode()) > 360
            or not isinstance(metric, str) or not metric.strip() or len(metric.encode()) > 72):
        raise ValueError('provide a short objective and named metric (with units)')
    if type(ceiling) not in (int, float) or not math.isfinite(ceiling) or ceiling <= 0:
        raise ValueError('metric ceiling must be positive and finite')
    if type(tier) is not int or tier not in range(4):
        raise ValueError('tier must be an integer in 0..3')
    parked = data.get('parked')
    if parked is not None and (not isinstance(parked, str) or not parked.strip() or len(parked) > 200):
        raise ValueError('parked must be a short reason string')
    archive_only = data.get('archive_only', False)
    if type(archive_only) is not bool:
        raise ValueError('archive_only must be a boolean')
    allowed = allowed_paths(data.get('allowed_files'))
    for name in allowed:
        check_file(root, name)
    brief = data.get('xray_brief')
    if brief is not None and not isinstance(brief, str):
        raise ValueError('xray_brief must be a path')
    judge = data.get('judge', {})
    if not isinstance(judge, dict) or set(judge) - set(JUDGE_KEYS):
        raise ValueError('invalid judge settings; only benchmark inputs can be specified in a task')
    model_env = judge.get('model_env')
    if model_env is not None and (not isinstance(model_env, str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', model_env) or 'model' in judge):
        raise ValueError('model_env must be an environment variable name and cannot accompany model')
    def lines(key, maximum):
        value = data.get(key, [])
        if not isinstance(value, list) or len(value) > maximum or any(not isinstance(x, str) or not x.strip() or '\n' in x or '\r' in x or len(x.encode()) > 120 for x in value):
            raise ValueError(f'invalid {key}')
        return tuple(value)
    layout, stop = lines('layout', 20), lines('stop', 20)
    tags, requires = lines('stall_tags', 6), lines('requires', 20)
    if set(tags) - TAGS or any(not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}', x) for x in requires):
        raise ValueError('invalid stall tag or prerequisite id')
    test_regex = judge.get('test_regex')
    if test_regex is not None:
        try:
            re.compile(test_regex)
        except (TypeError, re.error) as exc:
            raise ValueError(f'invalid judge.test_regex: {exc}') from exc
    flags = []
    for key, value in sorted(judge.items()):
        if key == 'test_regex':
            continue  # used only by the loop's fast Tier 2a stage, never by the final gate
        if key == 'model_env':
            if os.environ.get(value):
                flags.append('--model=' + os.environ[value])
            continue
        kind = JUDGE_KEYS[key]
        if type(value) is not kind or (kind is list and not all(type(v) is str for v in value)):
            raise ValueError(f'invalid judge setting: {key}')
        flag = '--' + key.replace('_', '-')
        if kind is bool:
            if value:
                flags.append(flag)
        elif kind is list:
            flags.extend(flag + '=' + arg for arg in value)
        elif key in ('model', 'baseline_build'):
            flags.append(flag + '=' + str((root / value).resolve()))
        else:
            flags.append(flag + '=' + str(value))
    return Task(task_id, one_line(objective, 360), one_line(metric, 72), ceiling, allowed,
                tier, (root / brief).resolve() if brief else None, tuple(flags), layout, stop, tags, requires,
                model_env, archive_only, test_regex, parked)


def judge_command(task):
    if task.model_env and not any(arg.startswith('--model=') for arg in task.judge_args):
        raise ValueError(f'required model environment variable {task.model_env} is not set')
    return ['tools/vj_judge.py', '--tier', str(task.tier), '--task-id', task.id, *task.judge_args]


def task_markdown(task, state_dir, seed):
    past = history(state_dir, task.id, failures_only=True)
    failed = '\n'.join(f'- `{row["candidate_sha"][:12]}` {row["status"]}: '
                       f'{one_line(row["failure_reason"], 105)}' for row in past)
    if not failed:
        failed = '- No failed attempts for this target in the local ledger.'
        if seed.is_file():
            end = next((line for line in seed.read_text().splitlines() if line.startswith('- ')), '')
            if end:
                failed += '\n- Historical control: ' + one_line(re.sub(r'\[([^]]+)\]\([^)]*\)', r'\1', end[2:]), 155)
    if task.xray_brief:
        with task.xray_brief.open('rb') as stream:
            card = stream.read(1800).decode('utf-8', errors='ignore').strip()
    else:
        card = 'No trace supplied. Treat the objective as a hypothesis, not a measured bottleneck. Use the grader for evidence.'
    allowed = '\n'.join(f'- `{path}`' for path in task.allowed)
    command_args = ['tools/vj_judge.py', '--tier', str(task.tier), '--task-id', task.id, *task.judge_args]
    if task.model_env:
        command_args = [arg for arg in command_args if not arg.startswith('--model=')]
    command = shlex.join(command_args)
    if task.model_env:
        command += ' --model "$' + task.model_env + '"'
    if '\n' in command or '\r' in command or '```' in command:
        raise ValueError('judge command is not representable as one shell line')
    head = f'''# {task.id}

## Quantitative objective

{task.objective}

- Metric: {task.metric}
- Ceiling: {task.ceiling:g} (lower is better).
- Keep the workload, input, and measurement boundary constant when comparing candidates. The stated ceiling is the target, not a baseline result. Do not trade token parity or ISA compliance for a lower number.
- The chosen tier determines what evidence is available. If it has no performance metric, report that limitation instead of claiming the ceiling was reached. Use the same dimensions, descriptor contract, and quantization fidelity for all comparisons.

## Allowed files

{allowed}

Edit ONLY the listed regular files, then exit immediately. Do NOT run full `ctest`, full builds, or `tools/vj_judge.py`: the controller builds and gates once, under a short worker time limit. Leave tests, build rules, guardrails, metadata and this card unchanged; add no generated files; do not commit. Out-of-list changes discard the worktree.

## Bottleneck card

'''
    extras = ''
    for title, items in (('Layout', task.layout), ('Stop criteria', task.stop)):
        if items:
            extras += '\n## ' + title + '\n\n' + '\n'.join('- ' + x for x in items) + '\n'
    brief_tags = set(re.findall(r'\b(?:' + '|'.join(sorted(TAGS)) + r')\b', card))
    wins = retrieve(state_dir, set(task.stall_tags) | brief_tags)
    if wins:
        extras += '\n## Proven gfx906 patterns (verify applicability)\n\n' + '\n'.join(
            f'- {one_line(w["pattern"], 180)} ({w["tag"]}, {w["baseline_ms"]:g} → {w["metric_ms"]:g} ms; run {w["run_id"]})' for w in wins) + '\n'
    tail = f'''
{extras}

## Last five failed attempts for this target

{failed}

Evidence is newest first. A failed gate does not imply the bottleneck hypothesis was wrong; distinguish incorrect results and rejected performance measurements from build or environment problems. Do not repeat a failed idea without identifying what changed.

## Verification

```sh
{command}
```

The controller runs this after you exit (fast gates first, review and full gates only for winners); do not run it yourself. The grader, not your exit status or estimate, decides whether the candidate advances. Never change the workload or suppress a failed check.
'''
    budget = 4096 - len((head + tail).encode())
    if budget < 64:
        raise ValueError('task fields and judge settings exceed the task-card budget')
    if len(card.encode()) > budget:
        card = card.encode()[:budget - 25].decode('utf-8', errors='ignore').rstrip() + '\n[card excerpt truncated]'
    text = head + card + tail
    notes = ['For a comparable result, keep rank count, prompt, emitted-token accounting, and input format the same.',
             'An unavailable measurement is not a pass on the quantitative objective.',
             'Prefer the smallest edit that addresses the stated bottleneck; unrelated cleanups dilute the evidence.',
             'Derive every size, split and launch decision from tensor metadata and descriptors, not from model names.',
             'If the objective cannot be met within the allowed files, make no edit and explain why in one line.',
             'Keep numerical results bit-identical unless the objective explicitly allows a measured tolerance.']
    if len(text.encode()) < 2048:
        text += '\n'
        for note in notes:
            if len(text.encode()) >= 2048:
                break
            text += note + '\n'
    if not 2048 <= len(text.encode()) <= 4096:
        raise ValueError('task card falls outside 2–4 KiB')
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--task', type=Path, required=True)
    ap.add_argument('--repo', type=Path, default=ROOT)
    ap.add_argument('--state-dir', type=Path, default=Path('state'))
    ap.add_argument('--output', type=Path, default=Path('TASK.md'))
    args = ap.parse_args()
    root = args.repo.resolve()
    try:
        task = load_task(args.task, root)
        text = task_markdown(task, (root / args.state_dir).resolve(), root / 'docs/kb/DEAD_ENDS_SEED.md')
        args.output.write_text(text, encoding='utf-8')
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f'vj_pack_task: {exc}', file=sys.stderr)
        return 4
    return 0


if __name__ == '__main__':
    sys.exit(main())
