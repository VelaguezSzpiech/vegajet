#!/usr/bin/env python3
"""Select an eligible JSON spec using measured X-Ray fractions.

--completed is an explicit operator assertion, not inferred from PASS rows.
Fractions use the largest single matching finding, never sums of overlapping ranks.
The speedup is a hypothetical Amdahl bound, not a measured improvement.
"""
import argparse
import json
import math
import re
import sqlite3
from pathlib import Path
from vj_opt_store import plateau
from vj_pack_task import ROOT, load_task

CHECKS = {
    'HBM_BOUND': 'Verify calibrated bandwidth, modeled bytes and coalescing.',
    'VGPR_CAPPED': 'Check VGPR count, occupancy and spills before changing tiling.',
    'L1I_BOXED': 'Check kernel text size and instruction-cache headroom.',
    'LOW_WG_STALL': 'Compare workgroup imbalance and barrier-wait samples.',
    'BAR0_WAIT': 'Measure peer wait, topology and collective latency.',
    'AQL_GAP': 'Inspect queue gaps and dispatch batching without changing semantics.',
}


def read_xray(path):
    text = path.read_text(encoding='utf-8')
    if path.suffix == '.json':
        return json.loads(text)
    wall = re.search(r'^Wall (\S+) ms;', text, re.M)
    if not text.startswith('# VegaJet X-Ray v4') or wall is None:
        raise ValueError('expected an X-Ray v4 brief or JSON report')
    _, _, ranked = text.partition('\n## Ranked evidence\n')
    findings = []
    for line in ranked.splitlines():
        if line.startswith('## '):
            break
        match = re.match(r'^- ([A-Z_]+) .+?: (\S+) ms;', line)
        if match and match[1] in CHECKS and match[2] != 'N/A':
            findings.append({'tag': match[1], 'evidence_ms': float(match[2])})
    return {'summary': {'wall_step_ms': None if wall[1] == 'N/A' else float(wall[1])},
            'findings': findings}


def select_next(spec_dir, root, report, completed, speedup, state_dir=None):
    if not math.isfinite(speedup) or speedup <= 1:
        raise ValueError('local speedup must be finite and greater than 1')
    wall = report.get('summary', {}).get('wall_step_ms')
    if type(wall) not in (int, float) or not math.isfinite(wall) or wall <= 0:
        raise ValueError('X-Ray report requires measured wall_step_ms')
    findings = report.get('findings', [])
    candidates = []
    ids = set()
    for path in sorted(Path(spec_dir).glob('*.json')):
        candidate = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(candidate, dict) or 'id' not in candidate:
            continue  # Non-task catalogs may live beside task specs.
        task = load_task(path, root)
        if task.id in ids:
            raise ValueError('duplicate task id')
        ids.add(task.id)
        if task.id in completed or not set(task.requires) <= set(completed):
            continue
        if state_dir is not None and plateau(state_dir, task.id):
            continue
        matches = [f for f in findings if f.get('tag') in task.stall_tags and
                   type(f.get('evidence_ms')) in (int, float) and math.isfinite(f['evidence_ms']) and
                   0 <= f['evidence_ms'] <= wall]
        if not matches:
            candidates.append({'task_id': task.id, 'spec': str(path), 'tag': None,
                               'evidence_ms': None, 'wall_ms': wall, 'fraction': None,
                               'assumed_local_speedup': speedup, 'speedup': None,
                               'check': 'No matching measured X-Ray finding; verify before claiming a bottleneck.'})
            continue
        best = sorted(matches, key=lambda x: (-x['evidence_ms'], x['tag']))[0]
        fraction = best['evidence_ms'] / wall
        candidates.append({'task_id': task.id, 'spec': str(path), 'tag': best['tag'],
                           'evidence_ms': best['evidence_ms'], 'wall_ms': wall, 'fraction': fraction,
                           'assumed_local_speedup': speedup, 'speedup': 1 / ((1-fraction) + fraction/speedup),
                           'check': CHECKS[best['tag']]})
    return sorted(candidates, key=lambda x: (x['fraction'] is None, -(x['fraction'] or 0), x['task_id']))[0] if candidates else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['next'], nargs='?', default='next')
    p.add_argument('--spec-dir', type=Path, default=ROOT / 'docs/specs')
    p.add_argument('--repo', type=Path, default=ROOT)
    p.add_argument('--xray', type=Path, required=True, help='xray_brief.md or X-Ray JSON report')
    p.add_argument('--state-dir', type=Path, help='SQLite directory (default: REPO/state)')
    p.add_argument('--completed', action='append', default=[], metavar='TASK_ID',
                   help='manually attest completion after independent validation; never inferred from PASS')
    p.add_argument('--speedup', type=float, default=2.0, help='hypothetical local speedup')
    args = p.parse_args()
    try:
        root = args.repo.resolve()
        result = select_next(args.spec_dir, root, read_xray(args.xray), set(args.completed), args.speedup,
                             args.state_dir or root / 'state')
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
        p.exit(4, f'vj_orchestrate: {exc}\n')


if __name__ == '__main__':
    main()
