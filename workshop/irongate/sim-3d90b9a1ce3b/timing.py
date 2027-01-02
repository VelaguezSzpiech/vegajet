"""Time of one launch on a gfx906 card from the instruction lists of isa.py. One compute unit is played through: four SIMDs, one local
memory unit, one address unit, first-level cache, its share of second-level cache and of card memory. Units: clock cycles at 1725 MHz."""
import heapq
from collections import OrderedDict

import numpy as np

CLOCK = 1725.                  # cycles per microsecond
# MEASURED = from ops1.log / launch bench; FITTED = adjusted on kernels, see calibrate.py
P = dict(launch=1.27,          # us, MEASURED empty launch
         group=2.3e-3,         # us per work group, MEASURED
         group_wave=2e-4,      # us per further wave of a group, MEASURED
         dram=8.7,             # bytes per cycle and compute unit (897 GB/s), FITTED on 79 kernels
         l2=16.,               # bytes per cycle and compute unit from the second-level cache
         l1=64.,               # bytes per cycle, first-level cache
         lat_l1=120, lat_l2=230, lat_dram=560, lat_lds=64, lat_sm=60, lat_smmiss=250,
         branch=16, fetch=90, valu_gap=5)
LDS = {('read', 4): 2.1, ('read', 8): 4.1, ('read', 16): 8.1, ('read', 1): 2.1, ('read', 2): 2.1, ('write', 4): 4.2, ('write', 8): 6.2, ('write', 16): 10.2, ('write', 1): 4.2, ('write', 2): 4.2}
SLOW = {'v_mul_lo_u32': 8, 'v_mul_hi_u32': 8, 'v_mad_u64_u32': 8, 'v_rcp_f32': 16, 'v_rcp_iflag_f32': 16, 'v_sqrt_f32': 16, 'v_rsq_f32': 16, 'v_exp_f32': 16, 'v_log_f32': 16, 'v_sin_f32': 16, 'v_cos_f32': 16,
        'v_lshlrev_b64': 8, 'v_lshrrev_b64': 8, 'v_div_fmas_f32': 4}


def lds_cycles(kind, n, banks):
    """32 banks, 128 bytes per cycle; more lanes on one bank take more cycles. Equal addresses are served together."""
    if kind == 'perm':
        return 6.1
    base = LDS.get((kind, n), n/2+.1)
    if banks is None or not len(banks):
        return base
    if kind == 'read':
        banks = np.unique(banks)
    worst = np.bincount(banks & 31, minlength=32).max()
    return max(base, float(worst)+.1)


class Cache:
    def __init__(self, lines):
        self.n, self.d = lines, OrderedDict()

    def hit(self, line):
        d = self.d
        if line in d:
            d.move_to_end(line)
            return True
        d[line] = 1
        if len(d) > self.n:
            d.popitem(last=False)
        return False


def cu_time(groups, waves_per_simd, groups_at_once, shared, p=P, detail=None):
    """groups: instruction lists of the groups one compute unit runs, in order. shared: lines other compute units read as well."""
    l1 = Cache(256)
    icache = set()
    valu, salu, vm_issue, brn = [0.]*4, [0.]*4, 0., [0.]*4
    lds = ta = bus = dram = l2 = smem = 0.
    kc = set()
    seen = set()
    busy = dict(alu=0., lds=0., dram=0., l2=0., l1=0., address=0.)
    heap, todo, live, end = [], list(range(len(groups))), {}, 0.
    simd_load = [0]*4
    order = 0

    def start(g, t):
        nonlocal order
        live[g] = dict(left=len(groups[g]), wait=[], t=0.)
        for w, tr in enumerate(groups[g]):
            s = min(range(4), key=lambda k: simd_load[k])
            simd_load[s] += 1
            heapq.heappush(heap, (t, order, g, w, 0, s, [], [], t))
            order += 1
    for _ in range(min(groups_at_once, len(todo))):
        start(todo.pop(0), 0.)
    while heap:
        t, o, g, w, i, s, vm, lg, _ = heapq.heappop(heap)
        tr = groups[g][w]
        if i >= len(tr):
            L = live[g]
            simd_load[s] -= 1
            L['left'] -= 1
            t = max([t]+vm)
            L['t'] = max(L['t'], t)
            end = max(end, t)
            if not L['left']:
                del live[g]
                if todo:
                    start(todo.pop(0), L['t']+20)
            elif L['wait'] and len(L['wait']) == L['left']:
                for q in L['wait']:
                    heapq.heappush(heap, (max(t, L['t']),)+q)
                L['wait'] = []
            continue
        k = tr[i]
        c = k[0]
        nxt = t+4
        if c == 'v':
            cost = SLOW.get(k[1], 4)
            at = valu[s]
            if at > t:
                heapq.heappush(heap, (at, o, g, w, i, s, vm, lg, 0))
                continue
            valu[s] = t+cost*1.06
            busy['alu'] += cost/4
            nxt = t+max(cost, p['valu_gap'])
        elif c == 'l':
            at = lds
            if at > t+48:              # a short queue in front of the unit
                heapq.heappush(heap, (at-48, o, g, w, i, s, vm, lg, 0))
                continue
            cost = lds_cycles(k[1], k[2], k[3])
            lds = max(t, lds)+cost
            busy['lds'] += cost
            lg = lg+[lds+p['lat_lds']]
        elif c in ('ld', 'st', 'at'):
            if ta > t+64:
                heapq.heappush(heap, (ta-64, o, g, w, i, s, vm, lg, 0))
                continue
            lines, n = k[1], k[2]
            ta = max(t, ta)+max(4, n/p['l1'])
            busy['address'] += 4
            done = ta+p['lat_l1']
            for ln in lines.tolist():
                bus = max(bus, ta-8)+64/p['l1']
                busy['l1'] += 64/p['l1']
                if c == 'ld' and l1.hit(ln):
                    done = max(done, bus+p['lat_l1'])
                    continue
                if ln in shared and c == 'ld' or ln in seen:
                    l2 = max(l2, ta)+64/p['l2']
                    busy['l2'] += 64/p['l2']
                    done = max(done, l2+p['lat_l2'])
                    if ln not in seen:            # its first reader pays; the others share
                        seen.add(ln)
                        dram = max(dram, ta)+64/p['dram']*shared.get(ln, 1.)
                        busy['dram'] += 64/p['dram']*shared.get(ln, 1.)
                else:
                    seen.add(ln)
                    dram = max(dram, ta)+64/p['dram']
                    busy['dram'] += 64/p['dram']
                    done = max(done, dram+p['lat_dram'])
            vm = vm+[max(done, vm[-1] if vm else 0)]
        elif c == 'sm':
            smem = max(t, smem)+4
            hit = k[1] in kc
            kc.add(k[1])
            lg = lg+[smem+(p['lat_sm'] if hit else p['lat_smmiss'])]
        elif c == 'w':
            vm = [x for x in vm if x > t]
            lg = [x for x in lg if x > t]
            to = t
            if len(vm) > k[1]:
                to = max(to, vm[len(vm)-k[1]-1])
            if len(lg) > k[2]:
                to = max(to, sorted(lg)[len(lg)-k[2]-1])
            nxt = max(t+4, to+4)
        elif c == 'b':
            L = live[g]
            L['wait'].append((o, g, w, i+1, s, vm, lg, 0))
            L['t'] = max(L['t'], t)
            if len(L['wait']) == L['left']:
                for q in L['wait']:
                    heapq.heappush(heap, (L['t']+8,)+q)
                L['wait'], L['t'] = [], 0.
            continue
        elif c == 'j':
            nxt = t+(p['branch'] if k[1] else 8)
        else:
            at = salu[s]
            if at > t:
                heapq.heappush(heap, (at, o, g, w, i, s, vm, lg, 0))
                continue
            salu[s] = t+4
        heapq.heappush(heap, (nxt, o, g, w, i+1, s, vm, lg, 0))
    if detail is not None:
        detail.update(busy)
    return end


def launch_us(run, n_groups, waves, vgpr, lds_bytes, items, p=P, cus=60, detail=None, sample=None):
    """run(k) gives the instruction lists of group k. Group k starts on compute unit k mod 60."""
    waves_simd = min(10, 256//max(vgpr, 1))
    at_once = min(waves_simd*4//waves, 65536//lds_bytes if lds_bytes else 40)
    per_cu = max(1, -(-n_groups//cus))
    mine = [min(k*cus+7 % min(cus, n_groups), n_groups-1) for k in range(per_cu)]
    if sample and len(mine) > sample:
        mine = mine[:sample]
    other = sorted({min(n_groups-1, m+d) for m in mine[:1] for d in (1, 2, n_groups//3, n_groups//2)}-set(mine))
    tr = {k: run(k) for k in mine+other}
    lines = {k: set().union(*(set(x[1].tolist()) for w in t for x in w if x[0] == 'ld')) for k, t in tr.items()}
    count = {}
    for k in lines:
        for ln in lines[k]:
            count[ln] = count.get(ln, 0)+1
    # share of the first reading that this compute unit pays: 1 / number of compute units that read the line
    shared = {ln: 1/max(2., n/len(lines)*min(cus, n_groups)) for ln, n in count.items() if n > 1}
    c = cu_time([tr[k] for k in mine], waves_simd, max(1, at_once), shared, p, detail)
    c *= per_cu/len(mine)
    if detail is not None:
        detail.update(at_once=at_once, waves_simd=waves_simd, per_cu=per_cu, cycles=c)
    start = n_groups*(p['group']+p['group_wave']*(waves-1))
    return p['launch']+max(c/CLOCK+min(start, start*min(60*at_once, n_groups)/n_groups), start)
