#!/usr/bin/env python3
"""Select the next eligible JSON spec (vj_loop calls this when --task is omitted).

Ranking uses measured X-Ray fractions when --xray is given, otherwise spec order.
--completed TASK_ID records an explicit operator attestation in state/vj_opt.db;
completion is never inferred from PASS rows.
Fractions use the largest single matching finding, never sums of overlapping ranks.
The speedup is a hypothetical Amdahl bound, not a measured improvement.
"""
import argparse
import json
import math
import re
import sqlite3
import subprocess
from pathlib import Path
from vj_opt_store import attest, completed as attested, plateau
from vj_pack_task import ROOT, load_task

CHECKS = {
    'HBM_BOUND': 'Verify calibrated bandwidth, modeled bytes and coalescing.',
    'VGPR_CAPPED': 'Check VGPR count, occupancy and spills before changing tiling.',
    'L1I_BOXED': 'Check kernel text size and instruction-cache headroom.',
    'LOW_WG_STALL': 'Compare workgroup imbalance and barrier-wait samples.',
    'BAR0_WAIT': 'Measure peer wait, topology and collective latency.',
    'AQL_GAP': 'Inspect queue gaps and dispatch batching without changing semantics.',
    'HOST_BOUND': 'Measure host work before submit and after the wait on the critical path.',
    'LAUNCH_BOUND': 'Count standalone launches outside the VM program; fuse or batch them without changing math.',
    'GEMV_STREAM': 'Compare GEMV bytes per token with calibrated bandwidth before changing tiling.',
    'HC_EPILOGUE': 'Profile norm, hyper-connection and quant epilogues; fuse only order-preserving steps.',
    'ALLREDUCE': 'Separate AllReduce reduce work from peer wait before changing the collective.',
    'ROUTER': 'Check router GEMV and exact top-k cost; keep tie order.',
    'ATTN_MIXER': 'Profile attention mixer ops (rope, KV store, flash decode, latent attention).',
    'GDN_MIXER': 'Profile gated delta net ops (conv, delta rule, gated norm).',
    'MOE_FFN': 'Profile MoE activation and combine ops around the expert GEMVs.',
    'ENGRAM': 'Profile Engram / PLE row gather and gate ops.',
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
    report = report or {'summary': {}, 'findings': []}
    wall = report.get('summary', {}).get('wall_step_ms')
    if report['findings'] and (type(wall) not in (int, float) or not math.isfinite(wall) or wall <= 0):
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
        if task.id in completed or task.parked or not set(task.requires) <= set(completed):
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


def spec_ids(spec_dir):
    ids = set()
    for path in Path(spec_dir).glob('*.json'):
        data = json.loads(path.read_text(encoding='utf-8'))
        if isinstance(data, dict) and 'id' in data:
            ids.add(data['id'])
    return ids


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, default=ROOT)
    p.add_argument('--spec-dir', type=Path, help='task specs (default: REPO/docs/specs)')
    p.add_argument('--xray', type=Path, help='xray_brief.md or X-Ray JSON report used for ranking')
    p.add_argument('--state-dir', type=Path, help='SQLite directory (default: REPO/state)')
    p.add_argument('--completed', action='append', default=[], metavar='TASK_ID',
                   help='record a human attestation after independent validation; never inferred from PASS')
    p.add_argument('--speedup', type=float, default=2.0, help='hypothetical local speedup')
    args = p.parse_args()
    try:
        root = args.repo.resolve()
        spec_dir = args.spec_dir or root / 'docs/specs'
        state = args.state_dir or root / 'state'
        unknown = set(args.completed) - spec_ids(spec_dir)
        if unknown:
            raise ValueError('unknown task id: ' + ', '.join(sorted(unknown)))
        if args.completed:
            head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
            for task_id in args.completed:
                attest(state, task_id, head)
                print(f'attested {task_id} at {head}')
        report = read_xray(args.xray) if args.xray else None
        result = select_next(spec_dir, root, report, attested(state), args.speedup, state)
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, KeyError, sqlite3.Error, subprocess.CalledProcessError) as exc:
        p.exit(4, f'vj_orchestrate: {exc}\n')


if __name__ == '__main__':
    main()
