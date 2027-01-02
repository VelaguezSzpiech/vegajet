"""What a change can save, for any model on these cards. Knows no model: only the work of a kernel (launches, bytes, weights, format, rows),
its measured time and the kind of change. Constants: catalogs/KERNEL_FIT.json; kinds: catalogs/OUTCOMES.json.

work = {"launches": 1, "bytes": 8650752, "weights": 12582912, "format": "Q5_K", "rows": 1}   per launch and card
"""
from engine import kernel_model, outcomes

PLAIN = ('Q8_0', 'F32', 'F16', 'BF16', 'F8_E4M3', 'I8')
PHYSICAL = ('fuse_independent', 'fewer_launches', 'less_work')


def law(work, fit=None):
    """(us, True when the format itself was timed). Other block formats (MXFP4, Q3_K, own types) are taken like Q5_K."""
    fit = fit or kernel_model.load()
    if not isinstance(work, dict) or not set(work) <= {'launches', 'bytes', 'weights', 'format', 'rows', 'arith'} or work.get('arith', 'fp32') not in ('fp32', 'int8'):
        raise ValueError('work: launches, bytes, weights, format, rows, arith (fp32 or int8)')
    if any(isinstance(work.get(k, 0), bool) or not isinstance(work.get(k, 0), (int, float)) or work.get(k, 0) < 0 for k in ('launches', 'bytes', 'weights', 'rows')) or not work.get('bytes'):
        raise ValueError('work: numbers >= 0, and bytes > 0')
    f, launches, rows = work.get('format', 'Q8_0'), work.get('launches', 1), work.get('rows', 1)
    if f in fit['speed'] or f in ('TYPE41', 'Q1_0', 'IQ1_M', 'IQ2_XS'):
        f = 'TYPE41' if f == 'Q1_0' else f
        work = dict(work, format=f)
        # never faster than the memory
        return max(kernel_model.expert_us(dict(work, weights=work.get('weights', 0)), fit), launches*fit['dense'][0]+work['bytes']*fit['dense'][1]), True
    return kernel_model.dense_us(dict(work, format='Q8_0' if f in PLAIN else 'Q5_K'), fit['dense']), f in PLAIN+kernel_model.PACKED


def reachable(now_us, after, fit=None):
    """Most that a kernel doing this work can still give: its time now minus what the best kernels of all our engines need."""
    return max(0.0, now_us-law(after, fit)[0])


def judge(kind, now_us, after, before=None, data=None, fit=None):
    """(us saved per launch to book without an own measurement, reason)."""
    if kind == 'second_queue':
        kind = 'overlap'
    if kind not in outcomes.KINDS and kind != 'fewer_launches':
        raise ValueError(f'kind: {", ".join(outcomes.KINDS)}')
    gap = reachable(now_us, after, fit)
    if kind in PHYSICAL:
        if before is None:
            raise ValueError(f'{kind} needs the work before and after')
        us = min(gap, max(0.0, law(before, fit)[0]-law(after, fit)[0]))
        return us, f'calculated from the work that is gone; reachable at most {gap:.1f}'
    data = data or outcomes.load()
    s = outcomes.stats(kind, data)
    share, why = outcomes.weight(kind, data)
    usual = max(0.0, s['median'])*now_us if s else 0.0
    return min(gap, usual)*share, f'{kind} {why}; usual gain {usual:.1f}, reachable at most {gap:.1f}'
