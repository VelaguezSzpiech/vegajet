# SPDX-License-Identifier: AGPL-3.0-only
"""Order-neutral, paired MI50 screening score. Times are not hardware measurements.

Use launch records from hy41_score_v2. Dimensions are the published gfx906
simulator defaults except dram=520. No parameter depends on kernel names.
"""
import math
import re

CLOCK = 1725.
DRAM = 520.
TRIP_US = 545. / CLOCK
LAUNCH_US = 1.27


def publication(ins):
    """Evidence for pipelining a shared table with independent vector reads.

    This is a conservative static indicator, not a proof of overlap. Count at
    most one trip, irrespective of how many requests are in flight. Inspect
    the first workgroup barrier only, not barrier count or release order.
    """
    pending = 0
    published = False
    for op, text in ins:
        # An ABI rejection path may end before the normal path starts.
        if op == 's_endpgm':
            pending, published = 0, False
        elif op == 's_waitcnt':
            wait = re.search(r'vmcnt\((\d+)\)', text)
            if wait:
                pending = int(wait[1])
        elif op.startswith('ds_write') and pending:
            published = True
        elif op == 's_barrier':
            return bool(pending and published)
    return False


def service(record):
    """Busiest resource's service demand, in us, excluding issue order."""
    f = record['counters']
    # alu counts wave instructions in units of four vector cycles; lds and
    # ta count cycles across CUs. l2_b includes both hits and misses.
    costs = (f['dram_b'] / DRAM, f['l2_b'] / 1200., f['l1_b'] / (60 * 64.),
             f['alu'] * 4 * 1.06 / (60 * 4), f['lds'] / 60., f['ta'] / 60.)
    if not all(math.isfinite(x) and x >= 0 for x in costs):
        raise ValueError('invalid resource counters')
    return max(costs) / CLOCK


def raw(record):
    value = record['times']['stock']
    if not math.isfinite(value) or value <= 0:
        raise ValueError('invalid launch timing')
    return value


def compare(before, after, *, transfer=False):
    """Return (base_us, scored_us) for ONE rank and one actual chain.

    Score every changed neighbour together. For a transfer between unchanged
    kernels, require the same objects and changed grids in both directions.
    Otherwise clamp the simulated delta to a matching physical change; small
    differences in service (under simulator resolution) are not evidence.
    """
    if not before or not after or len({r['version'] for r in (*before, *after)}) != 1:
        raise ValueError('need two nonempty chains from one simulator')
    a, b = (sum(map(raw, seq)) for seq in (before, after))
    if transfer:
        if len(before) != len(after) or not all(
                x.get('object') and x['object'] == y.get('object') and x['name'] == y['name']
                and x['block'] == y['block'] for x, y in zip(before, after)):
            raise ValueError('transfer requires the same kernels')
        shifts = [math.prod(y['grid']) - math.prod(x['grid']) for x, y in zip(before, after)]
        if not min(shifts) < 0 < max(shifts):
            raise ValueError('transfer requires both donor and receiver')
        return a, b
    old, new = (sum(map(service, seq)) for seq in (before, after))
    change = new - old
    if abs(change) < .03 * max(old, new):
        change = 0.
    change += (len(after) - len(before)) * LAUNCH_US
    change -= (sum(r['publication'] for r in after) - sum(r['publication'] for r in before)) * TRIP_US
    # If the simulator disagrees with the direction of the physical change,
    # do not book an improvement. Never let a reorder generate credit.
    if change == 0:
        return a, a
    if b >= a:
        return a, b
    return a, max(b, a + min(0., change))


def aggregate(pairs):
    """Weight paired chains first, then take the worst fixed card per arm."""
    ranks = {}
    for rank, weight, before, after in pairs:
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError('invalid weight')
        a, b = compare(before, after)
        t = ranks.setdefault(rank, [0., 0.])
        t[0] += weight * a
        t[1] += weight * b
    return tuple(max(x[i] for x in ranks.values()) for i in (0, 1))
