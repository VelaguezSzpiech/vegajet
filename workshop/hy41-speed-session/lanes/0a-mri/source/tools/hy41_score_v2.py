# SPDX-License-Identifier: AGPL-3.0-only
"""Hy41 timing calibration: one instruction replay, several memory models.

Import after adding IronGate's simulator directory to sys.path. Pass the same
arguments as card.launch. HY41_V2_LOG appends counterfactual times in JSONL;
only temporary traces are written next to it. Do not mix simulator versions.
"""
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import tempfile

import card
from hy41_work_score import aggregate, compare, publication

_launch = card.launch
_signature = inspect.signature(_launch)
SCENARIOS = {
    'flat_dram': {'chan': 1},
    'flat_l2': {'l2chan': 1},
    'flat': {'chan': 1, 'l2chan': 1},
    'fast_memory': {'dram': 52000., 'l2': 120000.},
    'scalar_hit': {'lat_sm_miss': card.DEFAULT['lat_sm']},
    'uniform_latency': {'lat_sm_miss': 45., 'lat_dram': 145., 'lat_l2': 145.},
    'flat_uniform': {'chan': 1, 'l2chan': 1, 'lat_sm_miss': 45., 'lat_dram': 145., 'lat_l2': 145.},
}


def first_publish(code, name):
    pc = code.start[name]
    stop = min((addr for addr in code.start.values() if addr > pc), default=math.inf)
    return publication((i.base, i.text) for i in code.ins[code.at[pc]:] if i.pc < stop)


def launch(*args, reference=None, **kwargs):
    """Return stock timing for a base; pass reference=base_result for a scored candidate.

    For a transfer between launches use compare on both lists of ['v2'] records.
    Equality, bounds and the offline gates remain the caller's responsibility.
    """
    bound = _signature.bind(*args, **kwargs)
    bound.apply_defaults()
    params = bound.arguments
    log = os.environ.get('HY41_V2_LOG')
    if not params['timed']:
        return _launch(*args, **kwargs)
    par = {'dram': 520., **(params['par'] or {})}
    params['par'] = par
    if par != {'dram': 520.}:
        raise ValueError('score v2 requires the stock simulator at dram=520')
    if log:
        with tempfile.TemporaryDirectory(dir=Path(log).parent) as tmp:
            if not params['save']:
                params['save'] = str(Path(tmp) / 'launch.bin')
            result = _launch(*bound.args, **bound.kwargs)
            replay = card.Stored(params['save'])
            runs = replay.play([{**par, **s} for s in SCENARIOS.values()], threads=2)
            times = dict(stock=result['us'], **{k: r['us'] for k, r in zip(SCENARIOS, runs)})
    else:
        result = _launch(*bound.args, **bound.kwargs)
        times = dict(stock=result['us'])
    if not all(math.isfinite(x) and x > 0 for x in times.values()):
        raise ValueError(f'invalid timing: {times}')
    code, name = params['code'], params['name']
    record = dict(version=card.version(), name=name, grid=list(params['grid']),
                  block=list(params['block']), times=times, counters=result,
                  object=hashlib.sha256(code.raw).hexdigest(), publication=first_publish(code, name))
    if log:
        with open(log, 'a') as f:
            f.write(json.dumps(record, allow_nan=False, default=int) + '\n')
    us = times['stock'] if reference is None else compare([reference['v2']], [record])[1]
    return {**result, 'us': us, 'v2': record}
