# SPDX-License-Identifier: AGPL-3.0-only
"""Controlled task dispatch and evidence for the existing supervised local service."""
from contextlib import contextmanager
import math
from pathlib import Path
import re
import sys
from types import SimpleNamespace
from common import HY, ROOT, canonical, launch_sources, live, require, reviewed, sha, strict_json
from pack_identity import ADAPTER, Q08_NUM
import admissions
from http_probe import attached
from transcript import snapshot, weight_kind
from workload import PROFILES
from measurements import origin

ROUTER = ('router-plan.json','router-final.json','router.log','router-exit.json')


@contextmanager
def dispatch(c, profiles):
    """Health stays on the server port. Model requests use only the selected listener."""
    if c.a.route == 'direct':
        yield c.port
        return
    require(c.a.route == 'router', 'unknown task route')
    with attached(c, profiles, strict_json, exact_default=True) as port:
        require(port != c.port, 'router cannot be the leased backend')
        yield port


def check_route(folder, route, ctx, backend, hashes):
    files = {path.name for path in folder.glob('router*')}
    require(files == (set(ROUTER) if route == 'router' else set()), 'unexpected router files')
    if not files:
        return
    for name in ROUTER:
        require(hashes[name] == sha(folder/name) and not (folder/name).is_symlink(), 'router receipt drift')
    plan, final, stopped = [strict_json((folder/n).read_bytes()) for n in (ROUTER[0], ROUTER[1], ROUTER[3])]
    cmd = plan['argv']
    profile = PROFILES[ctx]
    dry=plan['result']
    require(set(dry['routes'].values())=={'hy41'} and dry['hy41_long_profiles'][profile]==ctx,
            'router dry run did not exclusively select this HY41 context')
    require(type(stopped['code']) is int and stopped['code'] == 0
            and stopped['backend'] == backend and stopped['context'] == ctx
            and stopped['port'] != backend and cmd[3] == 'router',
            'unverified router shutdown')
    ready = strict_json((folder/'ready.json').read_bytes())
    profiles = (ROOT if ready.get('scope')=='OFFLINE FIXTURE' else live.PACK) / 'engines/vegajet_profiles.json'
    require(cmd == [sys.executable,'-IB',str(ROOT/'vegajet-run'),'router','--host','127.0.0.1',
                    '--port',str(stopped['port']),'--backend-port',str(backend),
                    '--profiles',str(profiles),'--attach-hy41-context',str(ctx),
                    '--attach-hy41-weights',ready['health']['weights'],
                    '--attach-hy41-ready',str(folder/'ready.json'),'--profile',profile], 'unexpected router command')
    for result in (plan['result'], final):
        require(result['profile'] == profile and result['attached_hy41_context'] == ctx and
                result['backend_port'] == backend and result['switch_count'] == 0, 'incorrect router attachment')
    require(final['active_model'] == 'hy41' and final['waiting_requests'] == 0 and
            final['active_slots'] == 1 and final['active_context'] == ctx, 'incomplete router delivery')


def match_files(folder, hashes, names):
    for name in names:
        path = folder / name
        require(path.is_file() and not path.is_symlink() and hashes[name] == sha(path),
                'changed task evidence ' + name)


def verify_setup(plan,report,prequeue_ns):
    left,right=report['cpu_setup_ns']
    require(type(left) is type(right) is type(prequeue_ns) is int and
            0<left<right<=prequeue_ns<report['client_started_ns'] and
            canonical(plan['cpu_setup_ns'])==canonical([left,right]),
            'invalid pre-admission CPU setup interval')
    return (right-left)/1e9


def trusted_lease(folder, report, identity, names, *, diagnostic=False):
    """Repeat the job, host, channel and receipt checks before any result is consumed."""
    from drain import belongs
    archive=reviewed(identity['sealed'])['archive']
    evidence = report['evidence_sha256']
    read = lambda name: strict_json((folder/name).read_bytes())
    plan, job, ready = map(read, ('plan.json','job.json','ready.json'))
    launch = ready['launch']
    cmd = launch['command']
    prefix = ['ready.frame','prequeue.json','plan.json','ready.json']
    bound = [*prefix,*names]
    if identity['route']=='router':
        bound.extend(ROUTER)
    require(type(report['server_rc']) is int and report['server_rc'] == 0
            and 'collection_interval_ns' in report
            and report['server_sha256'] == evidence['server.log']
            and launch['host'] == identity['identities']['build']
            and canonical(launch) == canonical(report['launch'])
            and report['job'] == launch['job'] and re.fullmatch('[a-f0-9]{32}',report['job'])
            and report['frozen'] == identity['manifest'] and type(report['trace']) is int
            and report['trace'] == identity['trace']
            and report['reset'] is identity['reset'] and report['context'] == identity['limits']['context']
            and type(report['wall']) in (int,float) and 0 < report['wall'] and math.isfinite(report['wall'])
            and report['route']==identity['route'] and report['split']==identity['split']
            and report['comparison']==identity['experiment'] and not report.get('scope') and not ready.get('scope')
            and not report.get('shutdown_errors'), 'invalid live receipt')
    failed = [] if diagnostic else [f"failed-{item['ordinal']}.json" for item in report['attempts']
                                    if item['status'] in ('timeout','transport')]
    bound.extend(failed)
    require(set(report['receipt_sha256']) == set(bound)
            and set(evidence)==set(bound)|{'job.json','server.log'}, 'unexpected campaign receipts')
    for name in bound:
        require(evidence[name] == report['receipt_sha256'][name], 'unbound evidence ' + name)
    match_files(folder, evidence, [*bound,'job.json','server.log'])
    for k in ('stock','context','reset','trace','pack','command','source_sha256','stage','input_hashes','client_started_s'):
        require(canonical(plan[k]) == canonical(report[k]), 'changed launch plan')
    seconds = int(plan['command'][2])
    require((345 if diagnostic else 645) < seconds <= 21600 and belongs(job, report['job'], seconds)
            and job['wait']==int(plan['command'][3])==30
            and canonical(job) == canonical(report['ledger_row'])
            and type(job['created']) is type(job['changed']) is int
            and 0 < job['created'] <= job['changed'], 'invalid drained lease')
    port = int(cmd[cmd.index('--port')+1])
    ctx = identity['limits']['context']
    argv = [str(live.PROJECT/'card.sh'),'live',str(seconds),'30','--',str(live.PACK/'serve.sh'),
            str(port),str(ctx)]
    if report['stock']:
        argv += ['--stock']
    argv += ['--reset-far-padding','--trace-committed',str(identity['trace'])]
    require(0<port<=65535 and argv==plan['command'], 'unexpected task lease settings')
    require(sha(archive/'live.sha256') == identity['sealed'] and sha(archive/'assets.json') == identity['assets'],
            'archived diagnostic pack unavailable')
    # Reuse the same launch, READY, traffic-window, shutdown and PASS checks
    # without querying the present queue, devices or project stop state.
    a = SimpleNamespace(out=folder,pin=identity['sealed'],stage='protocol',
                        ctx=ctx,overlay=not report['stock'],trace=identity['trace'],
                        reset=True,prefix_ram=False,seconds=seconds,sources=launch_sources(archive))
    if diagnostic:
        a.sources.append(live.PROJECT/'long-context-plan/tasks.py')
    c = SimpleNamespace(a=a, report=dict(report), frozen_files=report['receipt_sha256'],
                        port=port,_source_sha=live.SOURCE_SHA,started_ns=plan.get('client_started_ns'),
                        started_epoch_ns=plan.get('client_started_epoch_ns'))
    hashes = live.attest.manifest(c, live.PROJECT, archive, live.HERE)
    expected = {str(live.PACK/Path(k).relative_to(archive)) if Path(k).is_relative_to(archive)
                else k: value for k,value in hashes.items()}
    require(expected == report['input_hashes'], 'wrong archived collector or launch files')
    packed=reviewed(identity['sealed'])['adapter']
    source=ADAPTER if identity['sealed']==Q08_NUM else packed
    require(expected[str(HY/'hy41_serve.py')]==source and
            packed==sha(archive/'build/engines/hy41/hy41_serve.py'),'launch adapter differs from reviewed pack')
    pre = read('prequeue.json')
    require(pre['result']=='preflight_passed' and pre['blocked_by']==[] and pre['jobs']==[]
            and canonical(pre['queue_clear_cards']) == canonical([0,1,2]), 'invalid preflight record')
    log = (folder/'server.log').read_text()
    snapshot(c,log,archive,live.HERE)
    if 'channels' in launch:
        require(weight_kind(identity['sealed'],report['stock'])==report.get('weight_kind'),
                'unbound weight classification')
        require('cpu_setup_ns' in plan and 'cpu_setup_ns' in report,
                'missing pre-admission CPU setup interval')
        verify_setup(plan,report,live.admission_frame((folder/'ready.frame').read_bytes()))
    c.report.pop('pulses',None)
    c.report.pop('child_diagnostics',None)
    c.report.pop('child_launch',None)
    c.report.pop('loaded_modules',None)
    live.attest.telemetry(c.report,log)
    origin(c.report)
    if 'channels' in launch:
        require(type(report['final_ns']) is int and report['final_ns']>=report['hardware_interval_ns'][1]
                and report['wall']==(report['final_ns']-report['client_started_ns'])/1e9,
                'supervised wall does not match finalization clock')
    require(canonical(c.report.get('observer_channels'))==canonical(report.get('observer_channels')),
            'changed observer channel receipt')
    require(canonical(c.report.get('child_launch'))==canonical(report.get('child_launch')),
            'different observer launch clock')
    require(canonical(c.report.get('child_diagnostics'))==canonical(report.get('child_diagnostics')) and
            ('child_diagnostics' in report)==(report['guard_sha256'] in live.attest.SPLIT_GUARDS),
            'different or missing child diagnostics')
    require(canonical(c.report.get('loaded_modules'))==canonical(report.get('loaded_modules')) and
            ('loaded_modules' in report)==(report['guard_sha256'] in live.attest.SPLIT_GUARDS) and
            not report.get('selector') and not report.get('loaded_modules',{}).get('d02'),
            'different or missing base kernel registration')
    require(all(canonical(c.report[k])==canonical(report[k])
                for k in ('peaks','telemetry_samples','observer_max_gap_seconds',
                          'ready_monotonic_ns','ready_temperature','hardware_interval_ns','guard_sha256'))
            and canonical(c.report.get('pulses'))==canonical(report.get('pulses')),
            'unverified readings or sample coverage')
    require(all(re.fullmatch(r'ask-[0-9a-f]{12}',case) for case in re.findall(
            r'^HY41V2 BEGIN case=(\S+)',log,re.M)), 'unexpected native case name')
    check_route(folder, identity['route'], report['context'], port, evidence)
    admissions.bind(folder,c.report,identity['route'],log)
    return port
