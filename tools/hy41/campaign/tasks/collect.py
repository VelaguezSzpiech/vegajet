#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Collect isolated executable tasks through the supervised HY41 service."""
import argparse
from copy import copy
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time

from common import (BUCKET, FREEZE, PILOT, reviewed, assess, canonical, digest,
                    identities, launch_sources, live, paired, require, selections, sha, source_hashes,
                    strict_json, verify_freeze, weight_kind, weight_scope, prepare_client, write)
from capture import Bound, audit_events, trace_slice
import admissions
from endpoints import check_route, dispatch, match_files, trusted_lease
from regrade import Replay, TRANSPORT
import scoring
import measurements
import natural
from inventory import Inventory
from interrupted import preserve_failure

RECEIPTS = ('tasks.jsonl','task-plan.json','task-summary.json','measurements.jsonl')


def admitted(c, offline, ordinal, slot, frame, stamps, arrival, start):
    """A started admission can never be silently omitted from the aggregate."""
    now=time.monotonic()
    remaining=c.end-(start if c.a.cold else now)
    if remaining>=paired.LIMITS['seconds']+5:
        return
    pending=dict(ordinal=ordinal,arm=slot['arm'],temperature=frame,outer_ns=stamps,
                 arrival_s=arrival,observed_s=now,deadline_s=c.end,remaining_s=remaining,
                 reserve_s=paired.LIMITS['seconds']+5,credit=False,reason='lease reserve during admission')
    c.report['pending_admission']=pending
    name='admission-incomplete.json'
    write(c.a.out/name,pending)
    if not offline:
        c.bind(name)
    raise RuntimeError('lease reserve during admission, collection ineligible')


def parity(rows):
    controls, effective = {}, {}
    for row in rows:
        # A nominally different arm may send the same request, including
        # strip vs preserve before the first tool result and route vs high
        # for non-tool work. Only the target, actual IDs and decode policy
        # determine whether two turns have an exactness obligation.
        cfg = row['settings']
        for i,obs in enumerate(row['observations']):
            k = (row['id'], i, cfg['overlay'], cfg['reasoning_effort'],
                 obs['ids_sha256'],obs['budget'])
            first,old = effective.setdefault(k,(row,obs))
            if first['arm']==row['arm'] or row['comparison']=='T04':
                continue
            wire = ('content_sha256','calls_sha256','finish','error','received',
                    'native_ids_sha256','eos','native_end','reasoning_tokens')
            wire_ok = all(canonical(old.get(field))==canonical(obs.get(field)) for field in wire)
            ranks = old['rank_sha256']==obs['rank_sha256']
            state = old['diagnostic_sha256']==obs['diagnostic_sha256']
            yield dict(control=first['ordinal'],candidate=row['ordinal'],id=row['id'],turn=i,
                       commits_match=ranks and wire_ok,diagnostic_match=ranks and wire_ok and state,
                       wire_match=wire_ok,rank_bits_match=ranks,state_match=state)
        key = (row['id'], 'template' if row['comparison'] == 'T04' else row['arm'])
        if key in controls:
            first = controls[key]
            def values(r, keys):
                return [[obs.get(field) for field in keys] for obs in r['observations']]
            wire = ['history_sha256','ids_sha256','render_sha256','content_sha256','calls_sha256',
                    'finish','error','native_ids_sha256','eos','native_end']
            wire_ok = (values(first, wire) == values(row, wire)
                       and first['answer_sha256'] == row['answer_sha256']
                       and first['status'] == row['status'])
            ranks = values(first, ['rank_sha256']) == values(row, ['rank_sha256'])
            state = values(first, ['diagnostic_sha256']) == values(row, ['diagnostic_sha256'])
            yield dict(control=first['ordinal'], candidate=row['ordinal'], id=row['id'],
                       commits_match=ranks and wire_ok, diagnostic_match=ranks and wire_ok and state,
                       wire_match=wire_ok, rank_bits_match=ranks, state_match=state)
        else:
            controls[key] = row


def scores(rows, elapsed, offline=False, split='pilot'):
    """Report observed workload only. No scaling a slice to a complete score."""
    total = sum(r['solved'] for r in rows)
    checks = Counter(r['status'] for r in rows)
    coding = [r for r in rows if r['kind'] in ('fix','feature')]
    tool = [r for r in rows if r['kind'] == 'tool']
    stats = dict(count=len(rows), solved=total, statuses=dict(checks), coding_tasks=len(coding),
                 coding_solved=sum(r['solved'] for r in coding), tool_tasks=len(tool),
                 tool_solved=sum(r['solved'] for r in tool), valid_calls=sum(r['calls'] for r in tool),
                 retries=sum(r['retries'] for r in rows), discarded=sum(r['discarded'] for r in rows),
                 generated=sum(r['native_generated'] for r in rows), final_answers=sum(r['final'] for r in rows),
                 reasoning_tokens=sum(r['reason_tokens'] for r in rows), promotion=False,
                 task_scope='synthetic offline' if offline else split + (' natural groups' if rows[0].get('natural')
                              else ' cold serial' if rows[0]['cold'] else ' warm serial'),
                 # Only verified post-normalization transport expiries count as
                 # eligible zeros. Preserve trial, render and cold clocks for
                 # diagnosis, including all earlier tool turns.
                 unverified_timeouts=sum(r['status']=='timeout' and r.get('deadline_class')!='session'
                                         for r in rows),
                 verified_timeouts=sum(r['status']=='timeout' and r.get('deadline_class')=='session'
                                       for r in rows),
                 transport_errors=sum(e['error'] in TRANSPORT for r in rows for e in r['observations']),
                 worker_timeouts=sum(r.get('worker_timeout',False) for r in rows),
                 invalid_tool_outputs=sum(e['error']=='invalid_tool_output' for r in rows for e in r['observations']),
                 incomplete_tools=sum(r['calls'] < 2 for r in tool),
                 complete_tool_receipts=sum(r['calls']==2 and r['solved'] for r in tool))
    if not offline:
        stats.update({k:sum((o['proposals'] or {}).get(k,0) for row in rows for o in row['observations'])
                      for k in ('copy_offered','copy_taken','model_offered','model_taken')})
        wall = sum(r['end_to_end_s'] for r in rows)
        stats.update(graded_seconds=wall, graded_solved_per_hour=3600*total/wall,
                     task_wall_seconds=sum(r['wall_s'] for r in rows),
                     elapsed_s=elapsed, elapsed_solved_per_hour=3600*total/elapsed)
        if coding:
            stats['coding_solved_per_hour'] = 3600*stats['coding_solved']/sum(r['end_to_end_s'] for r in coding)
    return stats


def validate_row(row, record):
    idx, case, slot = record
    require(row['ordinal'] == idx and canonical({k:row[k] for k in slot}) == canonical(slot)
            and row['kind'] == case.kind and canonical(row['settings']) == canonical(paired.settings(case, slot['arm'])),
            'wrong task or arm')
    render_timeout=row.get('deadline_class')=='render'
    submitted=row['turns'][:-1] if render_timeout else row['turns']
    require(row['total'] == (len(case.tests) or 1) and 0 < len(submitted) == len(row['observations'])
            and len(row['turns']) <= len(case.steps)+1, 'incomplete trial')
    frame = row['temperature']
    require(len(frame)==5 and all(type(v) is int for v in frame) and 0<frame[0]<=65
            and 0<frame[1]<=74 and 0<frame[2]<=118 and frame[3]==0 and frame[4]>0,
            'unverified task temperature frame')
    for turn,obs in zip(submitted,row['observations'],strict=True):
        require(all(type(turn[k]) is int and turn[k]>=0 for k in ('tokenizer_cpu_ns','render_ns'))
                and type(turn['hit']) is bool and type(obs['received']) is bool
                and turn['ids_sha256']==obs['ids_sha256'] and turn['prompt_tokens']==obs['prompt']
                and turn['history_bytes']==obs['history_bytes']
                and (not obs['received'] or turn['render_sha256']==obs['render_sha256']),
                'different rendered history or invalid timing')
    if row['final']:
        require(row['calls'] == len(case.steps) and len(row['turns']) == len(case.steps)+1 and
                row['observations'][-1].get('finish') == 'stop' and all(
                   not e['error'] and e['received'] for e in row['observations']),
                'missing final or tool receipt')
    assess(row)
    measurements.validate_costs(row)


def complete_admission(folder,report):
    require('terminal_attempt' not in report and not any(folder.glob('terminal-*.json')),
            'terminal task failure blocks the collection')
    require('pending_admission' not in report and not (folder/'admission-incomplete.json').exists(),
            'admission interrupted during cooling')


def prior(folder, identity, all_slots, offline=False, replay=None):
    """Only final, drained and hash-matched collections can satisfy a resume ordinal."""
    require(folder.resolve().is_relative_to(live.ROOT.resolve()), 'untrusted results path')
    report = strict_json((folder/'live.json').read_bytes())
    complete_admission(folder,report)
    allowed = ('FIXTURE',) if offline else ('OBSERVATION_ONLY', 'COLLECTED', 'HOLD_STATE', 'HOLD_DRIFT')
    require(report['stage'] == 'protocol' and report['status'] in allowed
            and report['drained'] is (not offline) and not report.get('error')
            and report.get('tasks_offline') is offline and report['pack'] == identity['sealed']
            and report['native_count'] > 0, 'unverified prior collection')
    evidence = report['evidence_sha256']
    require(not folder.is_symlink() and (folder/'live.json').is_file()
            and not (folder/'live.json').is_symlink(), 'invalid results directory')
    if not offline:
        require(folder.resolve().parent == BUCKET.resolve(), 'unexpected live collection path')
        trusted_lease(folder, report, identity, RECEIPTS)
        require(report['guard_sha256']==live.attest.PAIRED_GUARD and report.get('child_launch')
                and report.get('child_diagnostics'),
                'old launch cannot establish task performance')
    match_files(folder,evidence,[*RECEIPTS,'server.log'])
    plan = strict_json((folder/'task-plan.json').read_bytes())
    require(canonical(plan['identity']) == canonical(identity) and plan['offline'] is offline and
            plan['weights']==weight_kind(identity['sealed'],report['stock']),
            'different or incomparable workload')
    rows = [strict_json(line) for line in (folder/'tasks.jsonl').read_text().splitlines()]
    span = measurements.retained(folder/'measurements.jsonl',rows,None if offline else report,
                                 attempts=report['attempts'])
    log = (folder/'server.log').read_text()
    audit_events(rows, log,identity,offline=offline)
    grouped='natural' in identity
    require(report.get('natural_only',False) is grouped and
            plan['fresh_process'] is (identity['cold'] or grouped) and (not identity['cold'] or len(rows)==1),
            'cold process identity mismatch')
    if grouped:
        selected=plan['selected']
        require(selected and selected==list(range(selected[0],selected[0]+len(selected))) and
                selected[0]//60==selected[-1]//60 and all(i in all_slots for i in selected),
                'natural launch crosses arm or ordinal')
        all_slots={i:natural.physical(all_slots[i],i==selected[0]) for i in selected}
    require(len(rows) == len(report['attempts']) and rows
            and sum(len(r['observations']) for r in rows) == report['native_count']
            and canonical(report['pairs']) == canonical(list(parity(rows)))
            and canonical(report['quality']) == canonical(strict_json((folder/'task-summary.json').read_bytes()))
            and [r['ordinal'] for r in rows] == plan['selected'][:len(rows)], 'partial or reordered receipts')
    for j,(row, item) in enumerate(zip(rows, report['attempts'], strict=True)):
        require(item['ordinal']==row['ordinal'] and row['first_in_process'] is (j==0),'foreign trial row')
        require(row['ordinal'] in all_slots, 'unknown task ordinal')
        validate_row(row, all_slots[row['ordinal']])
        require(report['stock'] is (not row['settings']['overlay']), 'mixed weight arm')
        require(all(o['via']==identity['route'] for o in row['observations']), 'mixed route')
    if replay:
        replay.collection(rows,all_slots,log,identity,
                clocks=[strict_json(line)['trial'] for line in (folder/'measurements.jsonl').read_bytes().splitlines()])
    if not offline:
        elapsed = report['quality']['elapsed_s']
        require(type(elapsed) in (float,int) and math.isfinite(elapsed)
                and max(span,sum(r['end_to_end_s'] for r in rows)) <= elapsed <= report['wall'],
                'impossible lease timing')
        recomputed = scores(rows,elapsed,False,identity['split'])
        require(all(canonical(recomputed[k])==canonical(report['quality'][k]) for k in recomputed),
                'reported trial totals changed')
        expected = 'OBSERVATION_ONLY' if not report['pairs'] else 'COLLECTED'
        if any(not p['commits_match'] for p in report['pairs']):
            expected = 'HOLD_DRIFT'
        elif any(not p['diagnostic_match'] for p in report['pairs']):
            expected = 'HOLD_STATE'
        require(report['status'] == expected, 'inconsistent task status')
    return rows, report


def distinct_leases(identity, inputs):
    seen=set()
    if identity['split']=='confirmation':
        seen.update(identity['pilot_jobs'])
        require(seen and len(seen)==len(identity['pilot_jobs']) and
                all(t['created']>=identity['pilot_drained'] and
                    t['started_epoch_ns']>identity['pilot_final_epoch_ns'] for t in inputs),
                'confirmation lease before the end of the pilot')
    for entry in inputs:
        require(entry['job'] not in seen,'duplicate task lease or reused pilot')
        seen.add(entry['job'])
    require(all(x['drained']<=y['created'] and x['final_epoch_ns']<y['started_epoch_ns']
                for x,y in zip(inputs,inputs[1:])),'out-of-order supervised collections')


def parents(folder,inputs):
    stored=strict_json((folder/'task-plan.json').read_bytes())['resumed']
    require(canonical(stored)==canonical(inputs),'resumed collection is not this ordered prefix')


def gather(a, identity, offline=False, regrade=False):
    grouped='natural' in identity
    require(grouped is getattr(a,'quality_only',False),'cannot mix natural and timed records')
    order=(natural.roster(a.experiment,a.split) if grouped else
           selections(a.experiment,a.blocks,a.arm,a.split,a.cold))
    slots = {i: (i, c, s) for i,c,s in order}
    completed = {}
    inputs = []
    archive=reviewed(identity['sealed'])['archive']
    replay = Replay(archive/'build/engines/hy41/tokenizer.json') if regrade and a.resume else None
    for folder in a.resume:
        records, report = prior(folder, identity, slots, offline, replay)
        parents(folder,inputs)
        for row in records:
            require(row['ordinal'] not in completed, 'duplicate receipt for task leg')
            completed[row['ordinal']] = row
        ledger = report.get('ledger_row',{})
        origin=report.get('client_started_epoch_ns')
        final=None if offline else origin+report['final_ns']-report['client_started_ns']
        inputs.append(dict(path=str(folder), live_sha256=sha(folder/'live.json'),
                           status=report['status'], seconds=report['wall'], job=report.get('job'),
                           created=ledger.get('created'), drained=ledger.get('changed'),
                           started_epoch_ns=origin,final_epoch_ns=final,
                           ordinals=[r['ordinal'] for r in records]))
    if not offline:
        distinct_leases(identity,inputs)
        if grouped:
            natural.chronology(inputs,list(completed.values()),slots)
        if grouped or identity['split']=='confirmation':
            Inventory(identity).verify(inputs)
    return slots, completed, inputs


def remaining(a, slots, completed):
    require(a.start >= 0 and a.count > 0, 'invalid slice')
    if getattr(a,'quality_only',False):
        return natural.select(a,slots,completed)
    if a.split=='confirmation':
        require(not a.task_id and list(completed)==list(range(len(completed))) and a.start<=len(completed),
                'confirmation requires the next chronological ordinal')
    if a.experiment=='Q08' and a.blocks==5 and not a.cold:
        require(not a.task_id and set(completed)==set(range(len(completed))) and a.start<=len(completed),
                'five-block Q08 requires the next chronological same-weight run')
    chosen = []
    for i, record in slots.items():
        _, case, slot = record
        if i < a.start or i in completed or a.task_id and case.id != a.task_id:
            continue
        if a.experiment == 'Q08' and (slot['arm'] == 'overlay') != a.overlay:
            if chosen:
                break
            if a.blocks==5 and not a.cold:
                raise ValueError(f'next Q08 leg {i} requires {slot["arm"]} on a fresh process')
            continue
        chosen.append(record)
        if a.cold or len(chosen) == a.count:
            break
    require(chosen, 'no unsatisfied leg in selected slice')
    return chosen


class Collector:
    @staticmethod
    def prepare(tokenizer):
        return measurements.ObservedRenderer(tokenizer),Bound.prepare(tokenizer)

    def __init__(self, client, tokenizer, identity, selected, inputs, offline=False, *, prepared=None):
        self.client, self.a, self.tokenizer = client, client.a, tokenizer
        self.identity, self.selected, self.inputs = identity, selected, inputs
        self.offline = offline
        require(offline or prepared is not None,'prepare task text state before admission')
        self.renderer,reader=prepared if prepared is not None else self.prepare(tokenizer)
        self.bound = Bound(client, self.renderer, identity, reader)
        client.final_check = self.final_check
        self.saved = None
        client.report.update(tasks_offline=offline, frozen=FREEZE, comparison=self.a.experiment,
                             route=self.a.route, split=self.a.split,client_started_s=client.started)
        if 'natural' in identity:
            client.report['natural_only']=True
        write(self.a.out/'task-plan.json', dict(identity=identity, offline=offline, resumed=inputs,
              selected=[i for i,_,_ in selected], weights=weight_kind(identity['sealed'],not self.a.overlay),
              tokenizer_cache='paired.Renderer CPU only', fresh_process=self.a.cold or 'natural' in identity,
              campaign_claim=client.report.get('campaign_claim')))
        client.bind('task-plan.json')

    def credit(self):
        return digest({k:self.client.report[k] for k in ('attempts','quality','pairs','comparison','split','route')})

    def final_check(self, log):
        c = self.client
        n = self.bound.final_check(log)
        require(self.saved and self.saved == self.credit(), 'task verdict or attempt changed')
        match_files(self.a.out,c.frozen_files,RECEIPTS)
        rows = [strict_json(line) for line in (self.a.out/'tasks.jsonl').read_text().splitlines()]
        measurements.retained(self.a.out/'measurements.jsonl',rows,None if self.offline else c.report,
                              attempts=c.report['attempts'])
        checks = [x['sha256'] for x in c.report['attempts']]
        require([digest(r) for r in rows] == checks and canonical(list(parity(rows))) == canonical(c.report['pairs'])
                and len(rows) == c.report['quality']['completed'], 'changed task comparison')
        require(n == audit_events(rows,log,self.identity,offline=self.offline), 'missing task trace')
        check_route(self.a.out,self.a.route,self.a.ctx,c.port,c.frozen_files)
        admissions.bind(self.a.out,c.report,self.a.route,log,complete=not self.offline)
        parents(self.a.out,self.inputs)
        if not self.offline:
            distinct_leases(self.identity,[*self.inputs,dict(job=c.report['job'],
                    started_epoch_ns=c.report['client_started_epoch_ns'],created=c.report['ledger_row']['created'])])
        return n

    def run(self, prepare_fixture=None, profiles=None):
        c, a = self.client, self.a
        require((prepare_fixture is not None) == self.offline, 'fixture cannot be used for a live run')
        self.bound.verify_launch()
        with dispatch(c, profiles or live.PACK/'engines/vegajet_profiles.json') as port:
            self.bound.port = port
            self.trials(prepare_fixture)

    def trials(self, prepare_fixture):
        c, a = self.client, self.a
        rows = []
        require(not a.cold or len(self.selected)==1, 'one task per cold process')
        start = c.started if a.cold or 'natural' in self.identity else time.monotonic()
        with (a.out / 'tasks.jsonl').open('x') as out,(a.out/'measurements.jsonl').open('x') as clocks:
            for index, case, slot in self.selected:
                # A lease cutoff must never silently shorten a task or count an unfinished attempt.
                if c.end-(start if a.cold else time.monotonic()) < paired.LIMITS['seconds']+5:
                    break
                entry=time.monotonic_ns()
                arrival = time.monotonic()
                waiting=time.monotonic_ns()
                frame = c.cool()
                cooled=time.monotonic_ns()
                admitted(c,self.offline,index,slot,frame,[entry,waiting,cooled],arrival,start)
                if self.offline:
                    prepare_fixture(case, slot)
                offset = c.log.stat().st_size
                prepared=time.monotonic_ns()
                ready = time.monotonic()
                with preserve_failure(self,index,slot,frame,offset,arrival,ready,start,
                                      [entry,waiting,cooled,prepared]) as attempt:
                    row = self.renderer.trial.run(case, slot, self.bound, self.renderer, a.out)
                    attempt.row=row
                    attempt.phase='measurement'
                    returned=time.monotonic_ns()
                    graded = time.monotonic()
                    outer=[entry,waiting,cooled,prepared,returned,time.monotonic_ns()]
                    proof = measurements.record(index,self.renderer,self.bound,arrival,ready,graded,start,outer)
                    attempt.proof=proof
                    print(canonical(proof).decode(),file=clocks,flush=True)
                    setup = arrival-start if slot['cold'] else 0.
                    request = row['wall_s']
                    charged = request + (ready-start if slot['cold'] else 0.)
                    row.update(ordinal=index,worker_timeout=proof['worker_timeout'],
                               cooling_s=ready-arrival, startup_s=setup, request_s=request,
                               wall_s=charged, end_to_end_s=graded-arrival+setup, first_in_process=not rows,
                               grade_overhead_s=max(0.0,graded-ready-request), temperature=frame)
                    if charged >= paired.LIMITS['seconds']:
                        row.update(status='timeout', passed=0, solved=False)
                    if row['status']=='timeout':
                        row['deadline_class']=measurements.deadline_class(row,proof,self.bound.events)
                    # A transport failure can make STOP asynchronous. Do not start another task
                    # or silently mark a partial generation as a complete observation.
                    failed = row['status'] in ('timeout','transport') or self.bound.undispatched is not None
                    if failed:
                        write(a.out / f'failed-{index}.json', dict(row=row, turns=self.bound.events,
                              undispatched=self.bound.undispatched,
                              marked_prefill=self.identity['marked_prefill'],fixture=self.offline,
                              native_outcome='pending verification'))
                        if not self.offline:
                            c.bind(f'failed-{index}.json')
                        if not self.bound.events or self.bound.undispatched is not None:
                            # Preserve any earlier real tool turns. A locally
                            # expired continuation cannot have a synthetic trace.
                            completed=len(self.bound.events)
                            if completed:
                                self.bound.reconcile(row,trace_slice(c,offset,completed))
                            name=f'terminal-{index}.json'
                            terminal=dict(ordinal=index,grade_credit=False,quality_eligible=False,
                                          reason=('local-before-dispatch' if self.bound.undispatched is not None
                                                  else row.get('deadline_class','transport-before-dispatch')),
                                          end_to_end_s=row['end_to_end_s'],native_requests=completed)
                            c.report['terminal_attempt']=terminal
                            write(a.out/name,dict(summary=terminal,trial=row,proof=proof,
                                                  undispatched=self.bound.undispatched))
                            if not self.offline:
                                c.bind(name)
                            raise RuntimeError('pre-dispatch terminal failure retained, no grade credit')
                    attempt.phase='native-reconciliation'
                    self.bound.reconcile(row, trace_slice(c,offset,len(self.bound.events)))
                    attempt.phase='validation'
                    validate_row(row, (index,case,slot))
                    measurements.check(row,proof)
                    c.report['attempts'].append(measurements.attempt(row,proof))
                    print(canonical(row).decode(), file=out, flush=True)
                    rows.append(row)
                if 'natural' in self.identity:
                    print('recorded',index+1,'of 120',flush=True)
                else:
                    print(index,case.id,slot['arm'],row['status'],row['generated'],flush=True)
                if failed:
                    break
        require(rows, 'no complete attempt within lease reserve')
        verify_freeze(self.tokenizer)
        require(self.identity['sources'] == source_hashes(), 'quality transport changed')
        c.report['pairs'] = list(parity(rows))
        summary_ns=time.monotonic_ns()
        summary = scores(rows, summary_ns/1e9-start, self.offline, a.split)
        summary['summary_ns']=summary_ns
        summary.update(selected=len(self.selected), completed=len(rows),
                       first=rows[0]['ordinal'], last=rows[-1]['ordinal'],
                       next_unsatisfied=self.selected[len(rows)][0] if len(rows)<len(self.selected) else None)
        write(a.out/'task-summary.json', summary)
        c.bind('tasks.jsonl','task-summary.json','measurements.jsonl')
        c.report['quality'] = summary
        self.saved = self.credit()


def result(a, identity):
    slots, completed, inputs = gather(a, identity,regrade=True)
    require(completed, 'no observations')
    distinct_leases(identity,inputs)
    ordered = [completed[i] for i in sorted(completed)]
    report = scores(ordered, sum(x['seconds'] for x in inputs), split=a.split)
    checks = list(parity(ordered))
    job = {i:x['job'] for x in inputs for i in x['ordinals']}
    report.update(expected=len(slots), missing=sorted(set(slots)-set(completed)), input_collections=inputs,
                  comparison=a.experiment, split=a.split, route=a.route, blocks=identity['blocks'], cold=a.cold,
                  identities=digest(identity), parity_checks=len(checks), continuous=len(inputs)==1,
                  regraded=len(ordered),
                  ordered_inputs=list(completed)==sorted(completed) and
                     all(x['drained']<=y['created'] for x,y in zip(inputs,inputs[1:])),
                  intact_brackets=(not a.cold and a.experiment!=PILOT and
                     all(len({job.get(i),job.get(i+1),job.get(i+2)})==1 and i in job
                         for i in range(0,len(slots),3))),
                  drift=[pair for pair in checks if not pair['diagnostic_match']])
    if 'natural' in identity:
        report['intact_brackets']=False
        report['natural']=natural.summarize(ordered,inputs,identity)
        if a.experiment=='Q08':
            report['weights_scope']=weight_scope(identity)
        natural.verdict(report)
        return report
    if not report['missing'] and a.experiment != PILOT:
        require(report['ordered_inputs'] and (a.cold or a.experiment=='Q08' or report['intact_brackets']),
                'out-of-order or split comparative result')
        report['paired'] = paired.summarize(ordered, a.split, a.experiment, a.cold, a.blocks)
        report['paired_end_to_end'] = scoring.compare(ordered, a.experiment, a.split, identity['blocks'], a.cold)
    if a.experiment == 'Q08':
        report['weights_scope'] = weight_scope(identity)
        report['interleaved_brackets'] = False
    report['eligible_for_confirmation'] = scoring.pilot_eligible(report)
    return report


def authorize(a, identity):
    if a.split == 'pilot':
        require(not a.pilot_runs, 'pilot cannot consume finalist receipts')
        return identity
    required=1 if 'natural' in identity else 5
    require(a.split == 'confirmation' and not a.cold and a.experiment in paired.PAIRS and a.blocks == required
            and a.pilot_runs, 'confirmation requires named comparison and full pilot receipts')
    previous = copy(a)
    previous.split = 'pilot'
    previous.resume = list(a.pilot_runs)
    pilot = result(previous, {**identity,'split':'pilot'})
    require(pilot['eligible_for_confirmation'], 'pilot does not justify confirmation')
    return {**identity,'pilot_result':digest(pilot),
            'pilot_jobs':[entry['job'] for entry in pilot['input_collections']],
            'pilot_final_epoch_ns':max(entry['final_epoch_ns'] for entry in pilot['input_collections']),
            'pilot_drained':max(entry['drained'] for entry in pilot['input_collections'])}


def summarize(a, identity):
    report = result(a, identity)
    if 'natural' in identity and not report['natural']['complete']:
        # Audit receipts stay private. Partial public progress discloses no
        # per-arm scores or selected failures while observations are pending.
        report=dict(count=report['count'],expected=report['expected'],status='INCOMPLETE',
                    eligible_for_confirmation=False,quality_gain=False,timing_promotion=False,promotion=False)
        write(a.out,report)
        print(json.dumps(report))
        return
    write(a.out, report)
    print(json.dumps({k:report[k] for k in ('count','expected','solved','statuses')}))


def options():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('action', choices=('live','summarize'))
    p.add_argument('--pin', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seconds', type=int)
    p.add_argument('--experiment', choices=[PILOT, *paired.PAIRS], default=PILOT)
    p.add_argument('--route', choices=['direct','router'], default='direct')
    p.add_argument('--cold', action='store_true', help='one task only on a fresh process, including startup time')
    p.add_argument('--split', choices=['pilot','confirmation'], default='pilot')
    p.add_argument('--pilot-runs', type=Path, nargs='+', default=[])
    p.add_argument('--arm', choices=('high','no_think','route','stock'), default='stock')
    p.add_argument('--overlay', action='store_true', help='Q08 alternative arm, coverage is fixed by --pin')
    p.add_argument('--reset', action='store_true')
    p.add_argument('--trace', type=int, choices=(1,2), default=1)
    p.add_argument('--blocks', type=int, choices=(3,5))
    p.add_argument('--quality-only',action='store_true',
                   help='one natural completion per task per arm, no timing promotion')
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--count', type=int)
    p.add_argument('--task-id')
    p.add_argument('--resume', type=Path, nargs='+', default=[])
    p.set_defaults(stage='protocol', ctx=paired.LIMITS['context'], prefix_ram=False)
    a = p.parse_args()
    if a.quality_only:
        require(a.blocks is None and not a.cold and a.experiment in paired.PAIRS and
                a.start==0 and a.task_id is None and (a.count is None or 1<=a.count<=60),
                'natural quality assessment uses complete arm groups in strict order')
    a.blocks=1 if a.quality_only else (a.blocks or 3)
    if a.count is None:
        a.count=60 if a.quality_only else 1
    require(a.out.is_absolute() and a.out.resolve().is_relative_to(live.ROOT.resolve()),
            'new path in HY41 bulk build tree required')
    require(not a.overlay or a.experiment=='Q08', 'overlay requires a separate Q08 collection')
    require(a.experiment == PILOT or a.arm == 'stock', 'paired arm order is frozen')
    require(not a.cold or a.count==1, 'one cold leg per launch')
    require(a.reset, 'pilot controls require the validated reader padding fix')
    require(a.action == 'summarize' or a.seconds and 645 < a.seconds <= 21600,
            'provide more than 645 seconds including startup and shutdown reserve')
    return a


def main():
    a = options()
    archive=reviewed(a.pin)['archive']
    if a.action == 'summarize':
        summarize(a, authorize(a, identities(archive/'build/engines/hy41', archive/'assets.json', a)))
        return 0
    require(sha(live.PACK/'live.sha256') == a.pin, 'unstaged diagnostic pack')
    identity = authorize(a, identities(live.BUILD, live.PACK/'assets.json', a))
    slots, completed, inputs = gather(a, identity,regrade=True)
    selected = remaining(a, slots, completed)
    a.sources = launch_sources(live.PACK)
    client,prepared = prepare_client(a,identity,Collector.prepare)
    claim=None
    if a.quality_only or a.split=='confirmation':
        journal=Inventory(identity)
        claim=journal.reserve(inputs,a.out,selected)
        client.report['campaign_claim']=digest(claim)
    try:
        runner = Collector(client, live.BUILD/'tokenizer.json', identity, selected, inputs,prepared=prepared)
        with client.opened():
            runner.run()
    finally:
        if claim is not None:
            journal.close(claim)
    return 0 if client.report['status'] in ('COLLECTED','OBSERVATION_ONLY') else 1


if __name__ == '__main__':
    sys.exit(main())
