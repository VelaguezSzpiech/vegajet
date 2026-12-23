#!/usr/bin/env python3
"""Offline JSON CLI: 0 success, 1 usage, 2 not proved, 3 integrity failure."""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import compose, equations, learning, offload_model, prover, ram_tier, registry
from engine.schema import (MEASURED_BASELINE_NOTES, MEASURED_BASELINE_TEMPLATE, PROPOSAL_SCHEMA,
                           normalize_proposal, strict_loads)


def _read(path):
    return strict_loads(sys.stdin.read() if path == '-' else Path(path).read_bytes())


def _flags(p):
    return [f['name'] for f in p.get('flags', []) if isinstance(f, dict) and 'name' in f]


def cmd_learn(args):
    path = args.ledger or learning.LEDGER
    if args.action == 'record':
        if not args.file:
            raise ValueError('learn record needs --file')
        data = _read(args.file)
        n = learning.record(data if isinstance(data, list) else [data], path)
        return 0, dict(ok=True, status='RECORDED', added=n)
    rows = learning.load(path)
    if args.action == 'sync-faults':
        n = learning.record(learning.guard_trips(args.guard_dir, rows), path)
        return 0, dict(ok=True, status='RECORDED', added=n)
    if args.action == 'pending':
        todo = learning.pending(rows=rows)
        return (2 if todo else 0), dict(ok=not todo, status='PENDING' if todo else 'OK', receipts_without_lesson=todo)
    return 0, dict(ok=True, status='OK', **learning.report(rows))


def cmd_prove(args, bundle):
    proposal = None
    try:
        proposal = _read(args.proposal)
        proof = prover.prove_proposal(*bundle, proposal)
    except (ValueError, RecursionError, OverflowError) as exc:
        proof = prover.disproof(str(exc))
    verdict = proof['verdict']
    ok = verdict == 'PROVED'
    digest = registry.metadata(b'', proposal)['sha256_canonical'] if isinstance(proposal, dict) else None
    extra = {}
    if ok:
        p = normalize_proposal(proposal, bundle.baseline['workloads'])
        m = proof['metrics']
        extra['silicon_forecast'] = learning.forecast(
            [(learning.mechanisms(p), p['expected_step_ms_delta'], _flags(p))],
            m.get('baseline_step_ms'), p['expected_accepted'], workload=p['workload'])
    return (0 if ok else 2), dict(ok=ok, status=verdict, verdict=verdict, **extra,
        hw_id=args.hw, model_id=args.model, lock_verified=True, spec_hashes=bundle.verified_hashes,
        proposal_id=proposal.get('id') if isinstance(proposal, dict) else None,
        proposal_sha256=digest, proof=proof)


def no_baseline(hw_id, model_id, error):
    """The spec is intact; only the measurement is missing. Nothing can be proved or compared without it."""
    bundle = registry.load_host_bundle(model_id, hw_id)
    ledger = bundle.model['resident_ledger']
    return 2, dict(ok=False, status='NO_MEASURED_BASELINE', error=str(error), hw_id=hw_id, model_id=model_id,
                   lock_verified=True, spec_intact=True, promotion_authorized=False,
                   resident_bytes_per_gpu=[r['used'] for r in ledger['ranks']],
                   works_without_baseline=['sim', 'offload', 'list'],
                   needed=dict(file='specs/baselines/<spec_id>.json', format=MEASURED_BASELINE_TEMPLATE,
                               notes=MEASURED_BASELINE_NOTES))


def _workload(bundle, name):
    if name not in bundle.baseline['workloads']:
        raise ValueError(f"unknown workload {name!r}; this baseline has: {', '.join(bundle.baseline['workloads'])}")
    return bundle.baseline['workloads'][name]


def cmd_inspect(args, bundle):
    workloads = bundle.baseline['workloads']
    if args.workload != 'all':
        _workload(bundle, args.workload)
    rows = {}
    for name in workloads if args.workload == 'all' else [args.workload]:
        wl = workloads[name]
        perf = equations.calc_step_and_tok_s(*bundle, name)
        rows[name] = dict(baseline_step_ms=perf['baseline_step_ms'],
                          baseline_accepted=perf['accepted_tokens'], baseline_tok_s=perf['baseline_tok_s'],
                          measured_tok_s=wl.get('tok_s'), arm=wl.get('arm', bundle.baseline['spec_id'] if 'format' in bundle.baseline else 'W33'),
                          coverage='no kernel timings' if not wl['kernels'] else 'partial',
                          top_bottlenecks=equations.rank_bottlenecks(bundle.baseline, name, 15))
    return 0, dict(ok=True, status='OK', hw_id=args.hw, model_id=args.model, lock_verified=True,
                   hardware=bundle.hw, model=bundle.model, workload=args.workload, workloads=rows)


def cmd_what_if(args, bundle):
    wl = _workload(bundle, args.workload)
    perf = equations.calc_step_and_tok_s(*bundle, args.workload)
    step, accepted, rate = perf['baseline_step_ms'], perf['accepted_tokens'], perf['baseline_tok_s']
    tokens = accepted if args.accepted is None else args.accepted
    dt, target = args.delta_ms, args.target_tok_s
    if (not all(math.isfinite(x) for x in (dt, tokens, target if target is not None else 1))
            or tokens < 1 or (target is not None and target <= 0)):
        raise ValueError('finite delta, acceptance >= 1 and positive target required')
    new = step+dt
    after = tokens*1000/new if new > 0 else None
    ok = after is not None and math.isfinite(after)
    out = dict(ok=ok, status='OK' if ok else 'DISPROVED', promotion_authorized=False,
               hw_id=args.hw, model_id=args.model,
               workload=args.workload, scope=wl.get('scope', 'token' if 'prompt_tokens' in wl else 'step'),
               baseline=dict(step_ms=step, accepted=accepted, tok_s=rate, measured_tok_s=wl.get('tok_s')),
               scenario=dict(delta_ms=dt, new_step_ms=new, accepted=tokens, tok_s=after if ok else None,
                             speedup=after/rate if ok else None))
    if target is not None:
        required = tokens*1000/target
        # No missing bucket is free. This is optimistic elimination of all clean
        # known rows, not a promotion proof. Rank-0 VERIFY_MRI stamp rows overlap
        # and include stamp perturbation, so they are measured service evidence
        # rather than a clean step-budget floor.
        clean_rows = [k for k in wl['kernels'].values() if not k.get('mri_stamped')]
        floor = step - math.fsum(k['total_ms'] for k in clean_rows)
        if floor <= 0:
            raise ValueError('invalid Amdahl floor')
        out['target'] = dict(target_tok_s=target, hit_by_scenario=ok and after >= target,
                             required_step_ms_at_accepted=required, required_delta_ms_at_accepted=required-step,
                             required_accepted_at_new_step=target*new/1000 if ok else None,
                             required_delta_ms_at_baseline_accepted=accepted*1000/target-step,
                             required_accepted_at_baseline_step=target*step/1000,
                             known_bucket_floor_ms=floor, amdahl_possible_at_accepted=required >= floor)
    return (0 if ok else 2), out


def cmd_ram(args):
    spec, digest = registry.load_ram(args.model)
    if args.command == 'ram':
        changes = {} if args.config is None else _read(args.config)
        out = ram_tier.simulate(spec, changes)
        base = dict(changes, layer_overhead_us=0)
        out['limit_without_overhead'] = {k: ram_tier.simulate(spec, base)[k] for k in ('step_us', 'tok_s_upper_bound')}
        out['fetch_accuracy'] = spec['fetch']
    elif args.command == 'ram-replay':
        out = ram_tier.replay(spec, _read(args.trace), args.context_tokens, {} if args.config is None else _read(args.config))
    else:
        out = ram_tier.prove(spec, _read(args.proposal))
    return (0 if out['ok'] else 2), dict(out, model_id=args.model, lock_verified=True, ram_spec_sha256=digest)


def cmd_offload(args, bundle):
    if args.model in registry.list_specs()['ram']:
        raise ValueError(f'{args.model} has its own RAM spec: use ram, ram-prove or ram-replay; '
                         'the average bandwidth model of this command is wrong for it')
    result = offload_model.simulate_offload(
        bundle.hw, bundle.host, bundle.model, mode=args.mode,
        offload_frac=args.offload_frac, batch=args.batch, overlap=args.overlap)
    mem, tms = result['memory'], result['times_ms']
    tok_s = 'null' if result['tok_s'] is None else f"{result['tok_s']:.3f}"
    summary = [
        f"mode={result['mode']} offload_frac={result['offload_frac']:.3f} batch={result['batch']} "
        f"overlap={result['overlap']} status={result['status']}",
        f"weights(hbm2={mem['tier_weights_placement_bytes']['hbm2_bytes']} B, "
        f"ddr4={mem['tier_weights_placement_bytes']['ddr4_ram_bytes']} B, "
        f"nvme={mem['tier_weights_placement_bytes']['nvme_bytes']} B)",
        f"vram_per_gpu_gib={mem['vram_used_gib_per_gpu']} ceiling_gib="
        f"{round(mem['vram_ceiling_bytes_per_gpu'] / 1024**3, 3)} "
        f"ram_used_gib={mem['ram_used_gib']} ram_usable_gib="
        f"{round(mem['ram_usable_bytes'] / 1024**3, 3)} nvme_used_gib={mem['nvme_used_gib']}",
        f"gpu_ms={tms['gpu_work_ms']:.3f} cpu_ms={tms['cpu_offload_ms']:.3f} "
        f"pcie_stream_ms={tms['pcie_stream_ms']:.3f} nvme_ms={tms['nvme_ms']:.3f} "
        f"fill_ms={tms['pipeline_fill_ms']:.3f} sync_ms={tms['sync_ms']:.3f}",
        f"overlap_adjusted_total_ms={tms['overlap_adjusted_total_ms']:.3f} "
        f"pure_gpu_ms={result['pure_gpu_ms']:.3f} tok_s={tok_s} bottleneck={result['bottleneck']}",
    ]
    return (0 if result['ok'] else 2), dict(
        result, hw_id=args.hw, host_id=registry.HOST_SPEC_ID, model_id=args.model,
        lock_verified=True, summary_lines=summary)


def cmd_verify_code(args):
    """Legacy scalar diagnostics have no binary identity and can never issue PROVED."""
    try:
        workloads = None
        if args.model:
            workloads = registry.load_bundle(args.hw or '3x_mi50_gfx906', args.model).baseline['workloads']
        p = normalize_proposal(_read(args.proposal), workloads)
        if len(p['kernels']) != 1:
            raise ValueError('scalar diagnostics require one kernel')
        row = p['kernels'][0]
        expected = dict(vgpr=row['vgpr'], spills=0, dispatches=row['dispatches'],
                        grid=row['grid'], text_bytes=row['text_bytes'])
        violations = [name for name, value in expected.items()
                      if getattr(args, 'actual_' + name) != value]
        if args.actual_text_bytes > 16384:
            violations.append('L1I')
    except (ValueError, RecursionError, OverflowError) as exc:
        violations = [str(exc)]
    verdict = 'DISPROVED' if violations else 'DIAGNOSTIC_ONLY'
    return (2 if violations else 0), dict(ok=not violations, status=verdict, verdict=verdict,
                                        violations=violations, promotion_authorized=False)


def build_parser():
    parser = argparse.ArgumentParser(prog='vj-math', description=__doc__)
    parser.add_argument('--pretty', action='store_true')
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('schema', 'list', 'prove', 'inspect', 'what-if', 'verify-code', 'offload'):
        cmd = sub.add_parser(name)
        cmd.add_argument('--pretty', action='store_true', default=argparse.SUPPRESS)
        if name in ('prove', 'inspect', 'what-if'):
            cmd.add_argument('--hw', required=True)
            cmd.add_argument('--model', required=True)
        if name == 'offload':
            cmd.add_argument('--hw', default='3x_mi50_gfx906')
            cmd.add_argument('--model', required=True)
            cmd.add_argument('--mode', default='cpu_moe', choices=offload_model.MODES)
            cmd.add_argument('--offload-frac', type=float, default=0.0)
            cmd.add_argument('--batch', type=int, default=1)
            cmd.add_argument('--overlap', action='store_true')
        if name in ('prove', 'verify-code'):
            cmd.add_argument('--proposal', required=True)
        if name == 'inspect':
            cmd.add_argument('--workload', default='all', help="'all' or a workload of the model's baseline")
        if name == 'what-if':
            cmd.add_argument('--workload', required=True, help="a workload of the model's baseline")
            cmd.add_argument('--delta-ms', type=float, default=0.)
            cmd.add_argument('--accepted', type=float)
            cmd.add_argument('--target-tok-s', type=float)
        if name == 'verify-code':
            cmd.add_argument('--hw')
            cmd.add_argument('--model', help="take the workload names from this model's baseline")
            for field in ('vgpr', 'spills', 'dispatches', 'grid', 'text-bytes'):
                cmd.add_argument('--actual-' + field, type=int, required=True)
    for name, text in (('ram', 'step bound of a model with experts in host RAM'),
                       ('ram-prove', 'compare two configurations of a RAM model'),
                       ('ram-replay', 'RAM waits of recorded routes')):
        cmd = sub.add_parser(name, help=text)
        cmd.add_argument('--pretty', action='store_true', default=argparse.SUPPRESS)
        cmd.add_argument('--model', required=True)
        if name == 'ram-prove':
            cmd.add_argument('--proposal', required=True)
        else:
            cmd.add_argument('--config', help='JSON file with changed knobs, - for stdin')
        if name == 'ram-replay':
            cmd.add_argument('--trace', required=True)
            cmd.add_argument('--context-tokens', type=int, help='length before the first token; default: full context, the slowest case')
    learn = sub.add_parser('learn', help='feed live results and failures back into forecasts')
    learn.add_argument('--pretty', action='store_true', default=argparse.SUPPRESS)
    learn.add_argument('action', choices=('record', 'report', 'pending', 'sync-faults'))
    learn.add_argument('--file', help='observation JSON (object or list), - for stdin')
    learn.add_argument('--ledger')
    learn.add_argument('--guard-dir', default=__import__('os').environ.get('VJ_GUARD_DIR', ''))
    sim = sub.add_parser('sim', help='replay sealed samples of the real weights through the kernel arithmetic')
    sim.add_argument('--pretty', action='store_true', default=argparse.SUPPRESS)
    sim.add_argument('--model', required=True)
    sim.add_argument('--check', default='all', choices=('all', 'codec', 'gemv', 'union', 'formats'))
    sim.add_argument('--rows', type=int, help='activation rows for gemv and one extra M for union (1..64)')
    comp = sub.add_parser('compose')
    comp.add_argument('--pretty', action='store_true', default=argparse.SUPPRESS)
    comp.add_argument('--hw', default=None)
    comp.add_argument('--model', default=None)
    comp.add_argument('proposals', nargs='+')
    return parser


def _run(args):
    if args.command == 'schema':
        return 0, PROPOSAL_SCHEMA
    if args.command == 'list':
        ids = registry.list_specs()
        return 0, dict(ok=True, status='OK', lock_verified=True, hardware=ids['hw'],
                       host=ids['host'], models=ids['models'], baselines=ids['baselines'], ram=ids['ram'])
    if args.command == 'verify-code':
        try:
            return cmd_verify_code(args)
        except registry.MissingBaselineError as exc:
            return no_baseline(args.hw or '3x_mi50_gfx906', args.model, exc)
    if args.command == 'learn':
        return cmd_learn(args)
    if args.command == 'sim':
        from engine import weight_sim  # numpy only here: the other commands stay standard library
        out = weight_sim.simulate(args.model, args.check, args.rows)
        return (0 if out['ok'] else 2), out
    if args.command in ('ram', 'ram-prove', 'ram-replay'):
        return cmd_ram(args)
    if args.command == 'offload':
        return cmd_offload(args, registry.load_host_bundle(args.model, args.hw))
    if args.command == 'compose':
        hw = args.hw or '3x_mi50_gfx906'
        model_id = args.model or 'ds41_giga_fitq_tp3'
        try:
            bundle = registry.load_bundle(hw, model_id)
        except registry.MissingBaselineError as exc:
            return no_baseline(hw, model_id, exc)
        raws = [_read(path) for path in args.proposals]
        result = compose.compose_proposals(*bundle, raws)
        verdict = result['verdict']
        payload = dict(result)
        payload.pop('verdict', None)
        if verdict == 'PROVED':
            props = [normalize_proposal(x, bundle.baseline['workloads']) for x in raws]
            payload['silicon_forecast'] = {}
            for name, c in result['composed'].items():
                mine = [p for p in props if p['workload'] == name]
                payload['silicon_forecast'][name] = learning.forecast(
                    [(learning.mechanisms(p), p['expected_step_ms_delta'], _flags(p)) for p in mine],
                    c['baseline_step_ms'], c['proposed_accepted'], workload=name)
        return (0 if verdict == 'PROVED' else 2), dict(
            ok=verdict == 'PROVED', status=verdict, verdict=verdict,
            hw_id=hw, model_id=model_id, lock_verified=True,
            spec_hashes=bundle.verified_hashes, **payload)
    try:
        bundle = registry.load_bundle(args.hw, args.model)
    except registry.MissingBaselineError as exc:
        return no_baseline(args.hw, args.model, exc)
    return {'inspect': cmd_inspect, 'prove': cmd_prove, 'what-if': cmd_what_if}[args.command](args, bundle)


def main(argv=None):
    try:
        args = build_parser().parse_args(argv)
        rc, data = _run(args)
        print(json.dumps(data, sort_keys=True, indent=2 if args.pretty else None,
                         separators=(',', ':'), default=dict, allow_nan=False))
        return rc
    except SystemExit as exc:
        return 1 if exc.code else 0
    except (registry.TamperedSpecError, learning.LedgerError) as exc:
        print(json.dumps(dict(ok=False, status='TAMPERED_SPEC', error=str(exc))))
        return 3
    except (OSError, ValueError, KeyError, OverflowError, RecursionError) as exc:
        print(json.dumps(dict(ok=False, status='INPUT_ERROR', error=str(exc))))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
