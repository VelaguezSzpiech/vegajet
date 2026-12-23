#!/usr/bin/env python3
"""Trace-conditioned DS4.1 timing in ms. Inputs are sealed; no external logs or pack."""
import argparse
from dataclasses import dataclass
import json
from math import ceil, isclose, isfinite
from pathlib import Path
from statistics import median
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import equations as eq, registry

HW, PACK, BASE = registry.load_bundle('3x_mi50_gfx906', 'ds41_giga_fitq_tp3')
CAL = BASE['calibration']
TP = HW['topology']['tp']
MiB = 1 << 20
# Frozen exposure factors, not hardware. --calibration reconstructs the estimates
# from TAG, W33 clean decode and prompt endpoints without using holdout rates.
HOST_MS = .24
RAW_WAVES, GROUP_WAVES = 4, 12
RAW_UTIL, GROUP_UTIL = .83, .667
DRAFT_EXPOSURE = .4165
SEED_ROW_MS, INDEX_ROW_MS = .777, 1.1774
REPLAY_EXTRA_MS = 3.
GRID_EXPOSURE = BASE['workloads']['legacy_indexed_token']['kernels']['vj_ds41_idx_score_mx4']['plan']['empty_wg_exposure']
RATIOS = (2, 2, 2, 1, 1, 1, 1, 1)


def require(condition, why):
    if not condition:
        raise ValueError(why)


def launch_ms(dispatches):
    return eq.launch_us(HW, dispatches)/1000


def aql_fits(dispatches, barriers=1):
    return min(dispatches, barriers) >= 0 and dispatches+barriers < eq.AQL_PACKETS


def bar0_ms(payload_bytes, exchanges):
    return eq.bar0_us(HW, payload_bytes, exchanges)/1000


def empty_wg_ms(count):
    return eq.empty_wg_us(HW, count)/1000


def l2_hit(working_set, reusable, capacity=HW['isa_constants']['l2_bytes_per_gpu']):
    require(working_set > 0 and 0 <= reusable <= 1 and capacity >= 0, 'bad working set')
    return reusable * min(1., capacity/working_set)


def amdahl(parts, speedups=None, extra_ms=0.):
    speedups = {} if speedups is None else speedups
    require(not (speedups.keys()-parts.keys()), 'unknown Amdahl bucket')
    require(all(isfinite(t) and t >= 0 for t in (*parts.values(), extra_ms)) and
            all(isfinite(s) and s > 0 for s in speedups.values()), 'invalid Amdahl cost or speedup')
    return extra_ms + sum(t/speedups.get(name, 1) for name, t in parts.items())


@dataclass(frozen=True)
class GPU:
    bdf: str
    cu: int
    ghz: float
    stream_gbs: float

    def hbm_gbs(self, waves_per_cu):
        return self.stream_gbs*eq.hbm_efficiency(HW, waves_per_cu)

    def valu_tops(self, ops_per_lane=2):
        peak = {2: 'fp32_tflops', 4: 'fp16_tflops', 8: 'dp4a_int8_tops'}[ops_per_lane]
        return HW['compute_peaks_per_gpu'][peak]

    def roof_ms(self, traffic, operations, waves, working_set=None, reusable=0,
                valu_eff=1., ops_per_lane=2, l2_to_stream=2., stream_util=1.):
        # L2 service ratio is a scenario assumption; routed weights use zero reuse.
        require(traffic >= 0 and operations >= 0 and waves > 0 and 0 < stream_util <= 1 and
                0 < valu_eff <= 1 and l2_to_stream > 0, 'invalid kernel demand')
        hit = l2_hit(max(1, traffic) if working_set is None else working_set, reusable)
        return max(traffic*(1-hit)/(self.hbm_gbs(waves)*stream_util*1e6),
                   traffic/(l2_to_stream*self.stream_gbs*1e6),
                   operations/(self.valu_tops(ops_per_lane)*valu_eff*1e9))


def empty_wgs(first, last, capacity, ratios=RATIOS):
    require(first >= 1 and 0 <= last <= capacity and all(r > 0 for r in ratios), 'bad score range')
    if last < first:
        return 0

    def prefix(n, r):
        q, rem = divmod(n, r)
        return r*q*(q-1)//2 + q*(rem+1)

    return sum((last-first+1)*((capacity+r-1)//r) - prefix(last, r) + prefix(first-1, r)
               for r in ratios)


@dataclass(frozen=True)
class Arena:
    rank: int

    def budget(self, m, stride=PACK['resident_ledger']['row_bytes'], *, outside=0):
        ledger = PACK['resident_ledger']
        return eq.rank_budget(HW, ledger, ledger['ranks'][self.rank], m, stride, outside=outside)


@dataclass(frozen=True)
class Cascade:
    steps: int
    accepted: int
    suffix: int
    suffix_k: int
    hist: dict
    draft_ms: float
    restore_ms: float | None


class Model:
    def __init__(self):
        self.gpus = tuple(GPU(g['bdf'], g['n_cu'], g['sclk_ghz'], g['bw_hbm_gbs']) for g in HW['gpus'])
        p = PACK['architecture']
        self.layers, self.width, self.top = p['n_layer'], p['d_model'], p['n_expert_used']
        self.cap, self.threshold = PACK['serving_config']['ctx'], p['index_topk']
        self.experts = PACK['prune_summary']['kept_experts_per_layer']
        n = sum(self.experts)
        tensors = [t for t in PACK['patterns'] if not t['drafter'] and t['format'] == 'VJ_FMT_FITQ_T3']
        require(len(self.experts) == self.layers and sum(t['count'] for t in tensors) == 3*n,
                'FITQ bank inventory mismatch')
        self.expert_bytes, remainder = divmod(sum(t['bytes_total'] for t in tensors), n)
        require(not remainder and self.expert_bytes == 13290496, 'unexpected FITQ layout')
        self.expert_ops = 2*sum(t['count']*t['rows']*t['cols'] for t in tensors)//n
        self.arenas = tuple(Arena(i) for i in range(TP))
        self.chunk = CAL['chunk']
        self.traces = {}
        for name, row in CAL['traces'].items():
            trace = Cascade(*row[:4], {int(k): v for k, v in row[4].items()}, *row[5:])
            require(sum(trace.hist.values()) == trace.steps-trace.suffix, 'depth histogram')
            self.traces[name] = trace
        self.seed_packets, self.suffix_packets = CAL['seed_packets'], CAL['suffix_packets']
        tag = BASE['tag_mri_raw_m1_h128_w38']['median_sample']
        self.tag_ms, self.tag_calls = tag['total_ms'], tag['total_calls']
        self.tag_route_ms = CAL['tag_route_ms']
        self.ep3 = {1: CAL['ep3_m1_ms'], 12: CAL['ep3_m12_ms']}

    def unique(self, m):
        require(type(m) is int and 1 <= m <= self.cap, 'invalid routed width')
        return sum(e*(1-(1-self.top/e)**m) for e in self.experts)

    def routed_ms(self, m, waves, base_rows=0):
        require(0 <= base_rows <= m, 'bad base width')
        experts = self.unique(m) - (self.unique(base_rows) if base_rows else 0)
        traffic = experts*self.expert_bytes/TP
        ops = (m-base_rows)*self.top*self.layers*self.expert_ops/TP
        util = GROUP_UTIL if base_rows else RAW_UTIL
        return max(g.roof_ms(traffic, ops, waves, stream_util=util, ops_per_lane=8) for g in self.gpus)

    def raw_parts(self, waves=RAW_WAVES):
        other = self.tag_ms-self.tag_route_ms-launch_ms(self.tag_calls-2*self.layers)
        return dict(other_gpu=other, routed=self.routed_ms(1, waves),
                    routed_launch=launch_ms(2*self.layers), host=HOST_MS)

    def verify_delta(self, m, waves=GROUP_WAVES):
        require(1 <= m <= self.chunk, 'width outside the grouped plan')
        # Root already pays startup. Incremental wire bytes only.
        payload = 2*self.layers*self.width*2*(TP-1)
        return self.routed_ms(m, waves, 1) + bar0_ms((m-1)*payload, 0)

    def verify_ms(self, m):
        return self.ep3[1]+self.verify_delta(m)

    def cascade_parts(self, trace):
        return dict(roots=(trace.steps-trace.suffix)*amdahl(self.raw_parts()),
                    verify_extra=sum(n*self.verify_delta(k+1) for k, n in trace.hist.items()),
                    draft=DRAFT_EXPOSURE*trace.draft_ms*sum(k*n for k, n in trace.hist.items()),
                    suffix=trace.suffix*self.verify_ms(trace.suffix_k+1))

    def warm_ms(self, trace):
        require(trace.restore_ms is not None, 'not a cache hit')
        return trace.restore_ms+self.verify_ms(1)+REPLAY_EXTRA_MS

    def indexed_rows(self, n):
        return 0 if n-1 <= self.threshold else n-1-self.threshold//self.chunk*self.chunk

    def prefill_parts(self, n, legacy=False):
        require(type(n) is int and 1 <= n <= self.cap, 'prompt outside context')
        full, tail = divmod(n-1, self.chunk)
        batches = full*self.verify_ms(self.chunk) + (self.verify_ms(tail) if tail else 0.)
        indexed = self.indexed_rows(n)
        empty = empty_wgs(n-indexed, n-1, self.cap) if legacy else 0
        return dict(batches=batches, replay=self.verify_ms(1),
                    aql=(n-1)/self.chunk*launch_ms(self.seed_packets-self.suffix_packets),
                    seed=(n-1)*SEED_ROW_MS, index=indexed*INDEX_ROW_MS,
                    empty=empty_wg_ms(empty)*GRID_EXPOSURE)

    def prefill_ms(self, n, legacy=False):
        return amdahl(self.prefill_parts(n, legacy))


def calibration_report(model):
    clean = CAL['clean_decode_ms']
    def utilization(experts, ms, waves):
        return experts*model.expert_bytes/(TP*ms*1e6*min(g.hbm_gbs(waves) for g in model.gpus))
    raw = utilization(model.unique(1), model.tag_route_ms-2*launch_ms(2*model.layers), RAW_WAVES)
    repeat = model.traces['Repeat128_clean']
    wire = bar0_ms(2*model.layers*model.width*2*(TP-1)*repeat.suffix_k, 0)
    group = utilization(model.unique(repeat.suffix_k+1)-model.unique(1),
                        clean['Repeat128']/repeat.steps-model.ep3[1]-wire, GROUP_WAVES)
    x, y = [], []
    for name in ('Prose64', 'Code64'):
        parts = model.cascade_parts(model.traces[name+'_clean'])
        x.append(parts.pop('draft')/DRAFT_EXPOSURE)
        y.append(clean[name]-amdahl(parts))
    alpha = sum(a*b for a, b in zip(x,y))/sum(a*a for a in x)
    wl = BASE['workloads']
    replay = median(wl[k.lower()]['warm_ttft_ms']-model.traces[k+'_warm'].restore_ms-model.ep3[1]
                    for k in ('Prose64', 'Repeat128'))
    def residual(name):
        row = wl[name]
        n = row['prompt_tokens']
        parts = model.prefill_parts(n)
        return n, row['total_ms']-sum(parts[k] for k in ('batches', 'replay', 'aql'))
    short, short_ms = residual('prefill256')
    long, long_ms = residual('prefill3200')
    seed = short_ms/(short-1)
    idx = (long_ms-seed*(long-1))/model.indexed_rows(long)
    print('parameter            estimate    frozen')
    for name, est, frozen in [('raw utilization', raw, RAW_UTIL), ('group utilization', group, GROUP_UTIL),
                              ('draft exposure', alpha, DRAFT_EXPOSURE), ('replay extra ms', replay, REPLAY_EXTRA_MS),
                              ('seed ms/row', seed, SEED_ROW_MS), ('index ms/row', idx, INDEX_ROW_MS)]:
        print(f'{name:20} {est:8.5f}  {frozen:8.5f}')


def self_test(model):
    g = model.gpus[0]
    require(isclose(g.hbm_gbs(12), .78*g.stream_gbs) and l2_hit(8*MiB, .5) == .25, 'HBM/L2')
    require(isclose(g.roof_ms(0, 13.4e9, 8), 1.) and bar0_ms(24000000, 1) == 1.012, 'roof/BAR0')
    require(aql_fits(2046) and not aql_fits(2047) and launch_ms(10) == .045, 'AQL bound')
    require(amdahl({'a': 4, 'b': 6}, {'a': 2}) == 8, 'Amdahl')
    require(isclose(model.unique(1), 240) and sum(model.experts) == 6248, 'FITQ census')
    require(empty_wgs(1295, 1295, model.cap) == 6815744-8416, 'grid geometry')
    require(empty_wgs(2, 9, 17) == sum(ceil(17/r)-t//r for r in RATIOS for t in range(2, 10)), 'grid')
    require([model.indexed_rows(n) for n in (513, 514, 517)] == [0, 9, 12], 'threshold')
    require(all(a.budget(128)['fits'] and not a.budget(128, 6652928)['fits'] for a in model.arenas), 'stride')
    a = model.arenas[1]
    stride = a.budget(256)['max_stride']
    require(a.budget(256, stride)['fits'] and not a.budget(256, stride+1)['fits'], 'stride boundary')
    require(not a.budget(257)['fits'] and not a.budget(256, outside=3 << 30)['fits'], 'RX/VRAM')
    print('M256 margins (B):', *(a.budget(256)['margin'] for a in model.arenas))
    wl = BASE['workloads']
    holdout = []
    for label, n in [('Prose64', 64), ('Code64', 64), ('Repeat128', 128)]:
        trace = model.traces[label+'_warm']
        require(trace.steps+trace.accepted in (n-1, n), 'token accounting')
        holdout.append((label, wl[label.lower()]['tok_s'], 1000*n/amdahl(model.cascade_parts(trace))))
    holdout.append(('Raw M=1', wl['raw_m1']['tok_s'], 64000/(63*amdahl(model.raw_parts()))))
    holdout.append(('Code TTFT ms', wl['code64']['warm_ttft_ms'], model.warm_ms(model.traces['Code64_warm'])))
    for label in ('prefill256', 'prefill1200', 'prefill3200'):
        n = wl[label]['prompt_tokens']
        pred = 1000*n/model.prefill_ms(n)
        if label == 'prefill1200':
            holdout.append((label, wl[label]['tok_s'], pred))
        else:
            print('training endpoint', label, pred, 'vs', wl[label]['tok_s'])
    print('legacy scenario (not holdout):', 1000*n/model.prefill_ms(n, True))
    errors = []
    for name, actual, pred in holdout:
        err = 100*(pred/actual-1)
        print(f'holdout {name:16} {actual:12.6f} {pred:12.6f} {err:+9.4f}%')
        errors.append(abs(err))
    passed = all(e <= 3 for e in errors)
    print(f"{'PASS' if passed else 'FAIL'}: max holdout |error| = {max(errors):.4f}% (limit 3%)")
    return 0 if passed else 1


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--self-test', action='store_true')
    mode.add_argument('--calibration', action='store_true')
    mode.add_argument('--prefill', type=int, metavar='TOKENS')
    cli.add_argument('--legacy', action='store_true')
    args = cli.parse_args()
    if args.legacy and args.prefill is None:
        cli.error('--legacy requires --prefill')
    model = Model()
    if args.self_test:
        return self_test(model)
    if args.calibration:
        return calibration_report(model)
    parts = model.prefill_parts(args.prefill, args.legacy)
    ms = amdahl(parts)
    print(json.dumps(dict(parts_ms=parts, total_ms=ms, tok_s=1000*args.prefill/ms), indent=2))


if __name__ == '__main__':
    raise SystemExit(main())
