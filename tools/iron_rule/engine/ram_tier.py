"""Step time of a model whose experts are split between card memory and host RAM.

Differences to offload_model.pcie_stream, which must not be used for such a model:
* every layer waits for its slowest link, so time is E[max over cards], never average bytes / one bandwidth;
* the number of missing experts per layer is a distribution, computed exactly, not a fraction;
* a fetched expert is still read from card memory by the kernels;
* a layer with a miss pays a fixed start cost, measured;
* bytes come from the real tensor sizes per layer, the memory plan from the real load.
The overhead per layer comes from measured whole tokens; what is listed as not_modelled makes the result an upper BOUND of tok/s. All inputs come from the sealed ram spec.
"""
from collections import OrderedDict
import math

LABELS = ('MEASURED', 'DERIVED', 'ESTIMATE')
# Everything a proposal may change, with its unit. Nothing else can move the forecast.
KNOBS = {
    'cards_experts_per_layer': 'experts of 384 resident on the cards, every layer',
    'miss_rate': 'share of expert lookups that need a RAM copy; null = uniform use of all experts',
    'rows': 'tokens evaluated together in one step',
    'overlap': 'resident work of a layer runs while its missing experts are copied',
    'layer_overhead_us': 'time per layer that is neither card memory reads nor RAM copies',
    'dense_bytes': 'non-expert bytes read per step, per card [3]',
    'extra_bytes': 'further card memory in use, per card [3] (draft head, longer cache)',
    'fetch_fixed_us': 'fixed cost of a layer with at least one miss',
}


def validate(spec):
    """Structure and physics of a sealed ram spec. Raises ValueError."""
    def pos(x, n):
        if type(x) not in (int, float) or not math.isfinite(x) or x <= 0:
            raise ValueError(f'ram spec: {n} must be positive')
    if spec['world'] != 3 or spec['blocks'] != 9:
        raise ValueError('ram spec: only three cards with nine blocks per expert are modelled')
    for cut in (*spec['cold_cuts'], spec['resident_cut']):
        if len(cut) != 3 or sum(cut) != 9 or min(cut) < 0:
            raise ValueError('ram spec: a cut must give nine blocks to three cards')
    if len(spec['expert_bytes_by_layer']) != spec['layers']:
        raise ValueError('ram spec: one expert size per layer required')
    for b in spec['expert_bytes_by_layer']:
        pos(b, 'expert size')
        if b % 9:
            raise ValueError('ram spec: expert size not divisible into nine blocks')
    for key in ('h2d_gbs', 'hbm_alone_gbs', 'hbm_during_copies_gbs'):
        if len(spec[key]) != 3:
            raise ValueError(f'ram spec: {key} needs three cards')
        for x in spec[key]:
            pos(x, key)
    for key in ('fixed_us', 'per_expert_us', 'max_error'):
        pos(spec['fetch'][key], key)
    if not 0 < spec['used_per_token'] <= spec['experts'] or spec['fetch']['max_error'] > .05:
        raise ValueError('ram spec: expert use or fetch error out of range')
    c = spec['cache']
    if len(c['slot_bytes']) != 3 or type(c['ordinary_slots']) is not int or c['ordinary_slots'] < 1 or not c['planes']:
        raise ValueError('ram spec: cache needs fixed slots, slot sizes and context planes')
    for x in (*c['slot_bytes'], *(v for plane in c['planes'] for v in plane)):
        if type(x) is not int or x <= 0:
            raise ValueError('ram spec: cache sizes must be positive whole numbers')
    for r in range(3):
        if c['slot_bytes'][r]*c['ordinary_slots'] != spec['memory']['slot_bytes'][r]:
            raise ValueError('ram spec: slot memory does not match its slots')
        if abs(sum(a*b for a, b, _ in c['planes']) - spec['memory']['context_bytes'][r]) > 1 << 16:
            raise ValueError('ram spec: context planes do not match the context memory')
    d = spec['defaults']
    if set(d) != set(KNOBS):
        raise ValueError('ram spec: defaults must name every knob')
    config(spec, {})


def config(spec, changes):
    if not isinstance(changes, dict) or set(changes) - set(KNOBS):
        raise ValueError(f'unknown knob: {sorted(set(changes) - set(KNOBS))}')
    c = {**{k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in spec['defaults'].items()}, **changes}
    def num(x, lo, hi, n):
        if type(x) not in (int, float) or not math.isfinite(x) or not lo <= x <= hi:
            raise ValueError(f'{n} must be between {lo} and {hi}')
    n = c['cards_experts_per_layer']
    if type(n) is not int or not 0 <= n <= spec['experts']:
        raise ValueError('cards_experts_per_layer must be a whole number of experts')
    if type(c['rows']) is not int or not 1 <= c['rows'] <= 1024:
        raise ValueError('rows must be 1..1024')
    if type(c['overlap']) is not bool:
        raise ValueError('overlap must be true or false')
    if c['miss_rate'] is not None:
        num(c['miss_rate'], 0, 1, 'miss_rate')
        if n == spec['experts'] and c['miss_rate']:
            raise ValueError('no misses are possible with every expert on the cards')
    num(c['layer_overhead_us'], 0, 1e5, 'layer_overhead_us')
    num(c['fetch_fixed_us'], 0, 1e4, 'fetch_fixed_us')
    for k in ('dense_bytes', 'extra_bytes'):
        if not isinstance(c[k], (list, tuple)) or len(c[k]) != 3:
            raise ValueError(f'{k} needs three cards')
        for x in c[k]:
            num(x, 0, 4e10, k)
    return c


def _binom(n, p):
    if p <= 0:
        return [1.0] + [0.0] * n
    if p >= 1:
        return [0.0] * n + [1.0]
    lg = math.lgamma
    return [math.exp(lg(n+1)-lg(k+1)-lg(n-k+1)+k*math.log(p)+(n-k)*math.log1p(-p)) for k in range(n+1)]


def misses(spec, c):
    """{(even, odd): probability} of missing experts in one layer, and the expected distinct experts."""
    E, u, M = spec['experts'], spec['used_per_token'], c['rows']
    distinct = E * (1 - (1 - u/E)**M)
    if c['miss_rate'] is None and M == 1:
        cold = E - c['cards_experts_per_layer']
        odd = cold // 2; even = cold - odd; hot = E - cold; total = math.comb(E, u)
        return {(a, b): math.comb(even, a)*math.comb(odd, b)*math.comb(hot, u-a-b)/total
                for a in range(min(u, even)+1) for b in range(min(u-a, odd)+1) if u-a-b <= hot}, float(u)
    miss = c['miss_rate'] if c['miss_rate'] is not None else 1 - c['cards_experts_per_layer']/E
    if M == 1:
        count = _binom(u, miss)
    else:  # independent rows: an upper bound of the distinct experts for one text
        count = _binom(E, min(1.0, distinct*miss/E))
    out = {}
    for k, p in enumerate(count):
        if p > 1e-12:
            for a, q in enumerate(_binom(k, .5)):
                if p*q > 1e-13:
                    out[a, k-a] = p*q
    s = math.fsum(out.values())
    return {k: v/s for k, v in out.items()}, distinct


def fetch_us(spec, expert_bytes, even, odd, fixed=None):
    """Time until every card has its part of all missing experts of one layer."""
    if not even + odd:
        return 0.0
    f = spec['fetch']
    A, B = spec['cold_cuts']
    slowest = max((even*A[r] + odd*B[r]) * expert_bytes/9 / (spec['h2d_gbs'][r]*1e3) for r in range(3))
    return (f['fixed_us'] if fixed is None else fixed) + f['per_expert_us']*(even+odd) + slowest


def simulate(spec, changes=None):
    c = config(spec, changes or {})
    dist, distinct = misses(spec, c)
    A, B = spec['cold_cuts']; H = spec['resident_cut']
    step = floor = copies = wait = 0.0
    link = [0.0]*3
    for eb in spec['expert_bytes_by_layer']:
        dense = max(c['dense_bytes'][r]/spec['layers']/(spec['hbm_alone_gbs'][r]*1e3) for r in range(3))
        for (a, b), p in dist.items():
            cold = a + b
            hot = max(0.0, distinct - cold)
            speed = spec['hbm_during_copies_gbs'] if cold else spec['hbm_alone_gbs']
            t_hot = max(hot*H[r]*eb/9/(speed[r]*1e3) for r in range(3))
            t_cold = max((a*A[r]+b*B[r])*eb/9/(spec['hbm_alone_gbs'][r]*1e3) for r in range(3))
            t_copy = fetch_us(spec, eb, a, b, c['fetch_fixed_us'])
            mid = max(t_hot, t_copy) if c['overlap'] else t_hot + t_copy
            step += p*(dense + mid + t_cold + c['layer_overhead_us'])
            floor += p*(dense + t_hot + t_cold)
            wait += p*(mid - t_hot)
            copies += p*cold*eb
            for r in range(3):
                link[r] += p*(a*A[r]+b*B[r])*eb/9
    resident = c['cards_experts_per_layer']
    m = spec['memory']
    hot_bytes = sum(spec['expert_bytes_by_layer'])*resident
    cold_bytes = sum(spec['expert_bytes_by_layer'])*(spec['experts']-resident)
    cards = [round(m['dense_bytes'][r] + m['context_bytes'][r] + m['slot_bytes'][r] + m['work_bytes'][r]
                   + hot_bytes*H[r]/9 + c['extra_bytes'][r]) for r in range(3)]
    reasons = [f'card {r}: {cards[r]} B exceeds {m["card_limit_bytes"]} B' for r in range(3) if cards[r] > m['card_limit_bytes']]
    if cold_bytes > m['ram_limit_bytes']:
        reasons.append(f'RAM store: {cold_bytes} B exceeds {m["ram_limit_bytes"]} B that can be kept immovable')
    missing = []
    if c['layer_overhead_us'] == 0:
        missing.append('launch, host and exchange time per layer is set to zero')
    missing += spec['not_modelled']
    return dict(ok=not reasons, status='REJECTED' if reasons else 'BOUND', reject_reasons=reasons, config=c,
                step_us=step, tok_s_upper_bound=c['rows']*1e6/step if not reasons else None,
                parts_us=dict(card_memory_reads=floor, waiting_for_ram=wait, overhead=c['layer_overhead_us']*spec['layers']),
                expected_misses_per_step=math.fsum((a+b)*p for (a, b), p in dist.items())*spec['layers'],
                copied_bytes_per_step=copies, copied_bytes_per_card=link,
                memory=dict(cards_bytes=cards, card_limit_bytes=m['card_limit_bytes'], ram_bytes=cold_bytes,
                            ram_limit_bytes=m['ram_limit_bytes']),
                assumes=dict(use='uniform over all experts' if c['miss_rate'] is None else 'given miss rate, independent lookups'),
                not_included=missing, promotion_authorized=False)


def lent_slots(spec):
    """Per card: up to which token count each lent slot of the context area stays free, as KvTail cuts it."""
    c = spec['cache']
    out = []
    for size in c['slot_bytes']:
        safe = []
        for rows, stride, ratio in c['planes']:
            tail = rows*stride
            while tail >= size:
                tail = (tail-size) & ~255
                safe.append(tail//stride*ratio)
        out.append(sorted(safe, reverse=True))
    return out


def replay(spec, trace, context_tokens=None, changes=None):
    """RAM waits for recorded routes with the engine's own reuse: each card keeps the experts copied last
    (oldest out first) in its fixed slots plus the context space not yet written.
    trace: {"placement": [[expert ids on cards] x layers], "routes": [[[ids] x layers] x tokens]}.
    context_tokens: length before the first token; the default is the full context, where nothing is lent.
    The cache starts empty."""
    c = config(spec, changes or {})
    place, routes = trace['placement'], trace['routes']
    L, E, full = spec['layers'], spec['experts'], spec['context_tokens']
    start = full if context_tokens is None else context_tokens
    if type(start) is not int or not 0 <= start <= full:
        raise ValueError(f'context_tokens must be 0..{full}')
    if set(trace) - {'placement', 'routes', 'source'} or len(place) != L or not routes:
        raise ValueError('trace needs placement for every layer and at least one token')
    hot = []
    for ids in place:
        s = set(ids)
        if len(s) != len(ids) or not all(type(i) is int and 0 <= i < E for i in s):
            raise ValueError('placement with double or unknown experts')
        hot.append(s)
    lent, always = lent_slots(spec), spec['cache']['ordinary_slots']
    held = [OrderedDict() for _ in range(3)]
    A, B = spec['cold_cuts']
    f = spec['fetch']
    lookups = needed = copied = 0
    waits, volume = [], []
    for n, tok in enumerate(routes):
        if len(tok) != L:
            raise ValueError('a token needs routes for every layer')
        end = min(full, start+n+1)
        room = [always + sum(x >= end for x in lent[r]) for r in range(3)]
        for r in range(3):
            while len(held[r]) > room[r]:
                held[r].popitem(last=False)
        t, moved = 0.0, 0
        for l, ids in enumerate(tok):
            if len(set(ids)) != spec['used_per_token'] or not all(type(i) is int and 0 <= i < E for i in ids):
                raise ValueError('a route needs the right number of different experts')
            load, count = [0]*3, 0
            for i in ids:
                lookups += 1
                if i in hot[l]:
                    continue
                needed += 1
                miss = False
                for r in range(3):
                    if (l, i) in held[r]:
                        held[r].move_to_end((l, i))
                        continue
                    if len(held[r]) >= room[r]:
                        held[r].popitem(last=False)
                    held[r][l, i] = True
                    load[r] += (A if i % 2 == 0 else B)[r]*spec['expert_bytes_by_layer'][l]//9
                    miss = True
                count += miss
            if count:
                t += c['fetch_fixed_us'] + f['per_expert_us']*count + max(load[r]/(spec['h2d_gbs'][r]*1e3) for r in range(3))
                moved += sum(load)
                copied += count
        waits.append(t); volume.append(moved)
    order = sorted(waits)
    used = sum(spec['expert_bytes_by_layer'][l]*len(hot[l]) for l in range(L))
    m = spec['memory']
    cards = [round(m['dense_bytes'][r]+m['context_bytes'][r]+m['slot_bytes'][r]+m['work_bytes'][r]+used/3+c['extra_bytes'][r]) for r in range(3)]
    cold = sum(spec['expert_bytes_by_layer'])*E - used
    fits = max(cards) <= m['card_limit_bytes'] and cold <= m['ram_limit_bytes']
    return dict(ok=fits, status='OK' if fits else 'REJECTED', tokens=len(routes), context_tokens=start,
                outside_cards_rate=needed/lookups, miss_rate=copied/lookups,
                copy_us_mean=math.fsum(waits)/len(waits), copy_us_median=order[len(order)//2], copy_us_worst=order[-1],
                copy_us_by_token=waits, copied_bytes_by_token=volume, cards_bytes=cards, ram_bytes=cold,
                promotion_authorized=False)


def prove(spec, p):
    """PROVED only if the gain is larger than the model error and rests on measured or derived values."""
    if not isinstance(p, dict) or set(p) != {'id', 'before', 'after', 'evidence', 'refuted_if'}:
        raise ValueError('proposal needs exactly: id, before, after, evidence, refuted_if')
    if not isinstance(p['id'], str) or not p['id'] or not isinstance(p['refuted_if'], str) or not any(ch.isdigit() for ch in p['refuted_if']):
        raise ValueError('id and a refuted_if with a number are required')
    a, b = simulate(spec, p['before']), simulate(spec, p['after'])
    reasons = [*(f'before: {x}' for x in a['reject_reasons']), *(f'after: {x}' for x in b['reject_reasons'])]
    if not isinstance(p['evidence'], dict):
        raise ValueError('evidence must be an object')
    weak = []
    for side in ('before', 'after'):
        for k, v in p[side].items():
            if v == spec['defaults'][k]:
                continue
            ev = p['evidence'].get(k)
            if not isinstance(ev, dict) or ev.get('label') not in LABELS or not ev.get('source'):
                reasons.append(f'{k}: changed without label and source')
            elif ev['label'] == 'ESTIMATE':
                weak.append(k)
    per = lambda r: r['step_us']/r['config']['rows']
    x, y = per(a), per(b)
    # Only the RAM part has a measured error; it applies to both sides.
    error = spec['fetch']['max_error']*max(a['parts_us']['waiting_for_ram']/a['config']['rows'],
                                           b['parts_us']['waiting_for_ram']/b['config']['rows'])
    if x - y <= error:
        reasons.append(f'gain {x-y:.1f} us per token is not above the model error {error:.1f} us')
    if a['config']['rows'] != b['config']['rows']:
        reasons.append('rows differ: accepted tokens must be measured, a bound per evaluated row proves nothing')
    verdict = 'DISPROVED' if reasons else 'HYPOTHESIS' if weak else 'PROVED'
    return dict(ok=verdict == 'PROVED', status=verdict, verdict=verdict, reasons=reasons, estimates=sorted(set(weak)),
                baseline_us=x, forecast_us=y, gain_us=x-y, model_error_us=error, before=a, after=b,
                scope='modelled parts of a step only, see not_included',
                promotion_authorized=False)
