#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Replay the 60 small diagnostics separately from the executable task competition."""
import argparse
from collections import Counter
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace
import random
import sys
import time
from common import (BUCKET, FREEZE, PILOT, canonical, digest, fingerprint, identities, launch_sources,
                    live, localhost, paired, require, reviewed, sha, strict_json, write)
from capture import records, trace_slice, weights
import proposals
from endpoints import check_route, dispatch, match_files, trusted_lease
from common import text, weight_kind, Q08_NUM, prepare_client
Parser=text.Parser
from regrade import rejection
from evidence import success
from workload import CHAT
from measurements import origin
import admissions
import transport_guard

TASKS = live.PROJECT / 'long-context-plan/tasks.py'
PROGRAM = '712f6d562e19b39ca5caea4cff5066db0069b1b346def78634c613c829ed8a3a'
CASES = '6f8817b00d04d19fe18e2b172ebd68f86cf140e48b1b6151f92f9f38c9bf34a0'
FILES = ('diagnostic-plan.json','diagnostic.jsonl','diagnostic-summary.json')


def schedule():
    require(sha(TASKS) == PROGRAM, 'different diagnostic generator')
    spec = importlib.util.spec_from_file_location('frozen_diagnostics', TASKS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cases = list(module.tasks())
    require(len(cases)==60 and paired.digest(json.dumps(cases).encode())==CASES, 'different diagnostic prompts')
    random.Random(39).shuffle(cases)
    ordered = []
    for j,(kind, i, prompt, reference) in enumerate(cases):
        for mode in (('high','no_think') if j%2==0 else ('no_think','high')):
            request = dict(model=localhost.MODEL, messages=[dict(role='user',content=prompt)],
                           max_tokens=512, reasoning_effort=mode, drafts=True, prefix_cache='off',
                           return_token_ids=True, temperature=0)
            if kind=='tool':
                request['tools']=[module.tool]
            ordered.append((kind,i,request,reference))
    return module, ordered


def score(module, kind, expected, message, finish):
    if finish != ('tool_calls' if kind=='tool' else 'stop'):
        return False
    try:
        # Keep the original grader and additionally reject duplicated JSON fields,
        # nonfinite numbers and arguments with the wrong scalar types.
        if kind in ('ledger','codec'):
            strict_json(message['content'])
        if kind=='tool':
            call, = message['tool_calls']
            if message.get('content') not in ('',None) or canonical(strict_json(
                    call['function']['arguments'])) != canonical(expected):
                return False
        return bool(module.score(kind, expected, message))
    except (SyntaxError, ValueError, TypeError, KeyError, AttributeError, ArithmeticError, RecursionError):
        return False


def replay(tok, request, output, end, choice=None):
    parser = Parser(tok, request['reasoning_effort']=='high', request.get('tools'))
    parts = dict(reasoning='',content='')
    reasoning = 0
    for token in output:
        reasoning += parser.mode=='reasoning' and token not in parser.ids
        for key,piece in parser.feed(token):
            if key != 'tool':
                parts[key] += piece
    for key,piece in parser.end(end):
        if key != 'tool':
            parts[key] += piece
    calls = [call['function'] for call in parser.calls]
    message=dict(role='assistant',content=parts['content'] or (None if calls else ''),
                 tool_calls=parser.calls,reasoning_content=parts['reasoning'])
    if choice is not None:
        wire=choice['message']
        received=wire.get('tool_calls',[])
        ids=[t['id'] for t in received]
        require(wire['role']=='assistant' and wire.get('reasoning_content','') == parts['reasoning']
                and wire['content'] == message['content'] and len(ids)==len(set(ids))
                and all(type(t['id']) is str and t['id'] and t['type']=='function' for t in received)
                and canonical(calls) == canonical([c['function'] for c in received])
                and choice['finish_reason'] == ('tool_calls' if calls else end),
                'diagnostic wire content inconsistent with replay')
    return reasoning, digest(calls), paired.digest(parts['content'].encode()), message


def summary_for(rows,offline):
    summary = dict(promotion=False, diagnostic_only=True, synthetic=offline, requests=len(rows),
                   cases=len({(r['kind'],r['i']) for r in rows}), partial=len(rows)!=120,
                   generated=sum(r['generated'] for r in rows), modes={})
    for mode in ('high','no_think'):
        data = [row for row in rows if row['mode']==mode]
        summary['modes'][mode] = dict(count=len(data),correct=sum(r['solved'] for r in data),
            finishes=dict(Counter(r['finish'] for r in data)), generated=sum(r['generated'] for r in data),
            invalid_tool=sum(r['invalid_tool'] for r in data),
            observed_reasoning_tokens=sum(r['reasoning_tokens'] or 0 for r in data))
    return summary


def check_times(row):
    seen=row['observed_ns']
    stamp=row['temperature'][4]
    require(type(seen) is int and stamp<=seen<=round(row['start']*1e9)<=stamp+750000000,
            'diagnostic admission not observed before dispatch')
    expected='unavailable in frozen transport' if row['route']=='router' else 'direct'
    require(row['router_wait']==expected,'unknown diagnostic router timing')
    if not row['invalid_tool']:
        delay=row['queue_ms']
        require(type(delay) in (float,int) and math.isfinite(delay) and
                0<=delay<=1000*row['wall_s']+.001,'impossible diagnostic queue')


def chronology(last,report):
    job=report['ledger_row']
    start=report['client_started_epoch_ns']
    end=start+report['final_ns']-report['client_started_ns']
    require(last[0]<=job['created'] and last[1]<start<end,'diagnostic runs out of order')
    return job['changed'],end


def diagnostic_attempt(row):
    check_times(row)
    return dict(ordinal=row['ordinal'],sha256=digest(row),temperature=row['temperature'],
                start=row['start'],wall=row['wall_s'],observed_ns=row['observed_ns'])


def select_weights(a):
    """Keep structural diagnostics outside both the held-out and timing cohorts."""
    arm=getattr(a,'q08',None)
    require((a.pin==Q08_NUM)==(arm in ('stock','full')), 'Q08 diagnostics require an explicit arm and numeric pin')
    a.q08_diagnostic=arm is not None
    a.overlay=arm=='full'
    a.experiment='Q08' if a.q08_diagnostic else PILOT


def plan_for(a,first,end,offline=False):
    result=dict(scope='fixture' if offline else 'diagnostic only',
                generator=PROGRAM,cases=CASES,route=a.route,selected=[first,end],
                reset=a.reset,context=a.ctx,trace=a.trace,comparison='high vs no_think')
    if getattr(a,'q08_diagnostic',False):
        result.update(experiment='Q08',weights=weight_kind(a.pin,not a.overlay),pin=a.pin)
    return result


class Diagnostic:
    @staticmethod
    def prepare(tokenizer):
        module,cases=schedule()
        arm=(Path(tokenizer).parent/'arm.txt').read_text().strip()
        tok=localhost.Tokenizer(str(tokenizer))
        return module,cases,arm,tok,localhost.Chat(tokenizer=tok)

    def __init__(self, client, tokenizer, offline=False, *, identity=None, prepared=None):
        self.c, self.a, self.offline = client, client.a, offline
        self.identity=identity
        self.module,self.cases,self.arm,self.tok,self.chat=(
            prepared if prepared is not None else self.prepare(tokenizer))
        require(not self.tok.known,'diagnostic tokenizer was prewarmed')
        self.stops = {self.tok.special[f'<｜hy_{k}:opensource｜>'] for k in ('start','end')}
        self.events = []
        client.final_check = self.final_check
        self.saved = None

    def turn(self, ordinal, request, entry, port):
        c = self.c
        kind, i, _, ref = entry
        before = c.cool()
        observed_ns=time.monotonic_ns()
        require(c.end - time.monotonic() > 305, 'insufficient guarded time for a diagnostic')
        start = time.monotonic()
        text = self.chat.render(request['messages'], request.get('tools'), request['reasoning_effort'])
        prompt = self.tok.encode(text)
        binary, tag = fingerprint(tuple(prompt))
        offset = c.log.stat().st_size
        row = dict(ordinal=ordinal,kind=kind,i=i,mode=request['reasoning_effort'],request_sha256=digest(request),start=start,
                   prompt=len(prompt),prompt_sha256=binary,temperature=before,solved=False,route=self.a.route,
                   observed_ns=observed_ns,router_wait=('direct' if self.a.route=='direct' else
                                                       'unavailable in frozen transport'),
                   calls=0,reasoning_tokens=None,invalid_tool=False)
        try:
            reply = transport_guard.exchange(port,CHAT,start+300,request)
        except ValueError as exc:
            if str(exc) != 'invalid tool output':
                raise
            reply = None
        row['wall_s'] = time.monotonic()-start
        native, = list(records(trace_slice(c,offset,1),self.arm))
        b, e = native['begin'], native['end']
        for field,value in dict(input=tag,prompt=len(prompt),context=self.a.ctx,budget=512,cache='off',
                  reused=0,source='miss',drafts=1,reset=1,detail=int(self.a.trace==2),kv=8).items():
            require(b[field] == value, 'different diagnostic input ' + field)
        ids = [r['id'] for r in native['rows']]
        eos = ids.pop() if ids and ids[-1] in self.stops else None
        require(not self.stops.intersection(ids) and (eos is not None)==(e['reason']=='stop'),
                'diagnostic stop token mismatch')
        row.update(visible=len(ids) if reply else 0,generated=len(ids),eos=eos,native_end=e,
                   proposals=native['proposal_counts'],copy_sha256=native['copy_sha256'],
                   event_sha256=native['event_sha256'],case=native['case'],rank_sha256=digest(native['rows']),
                   native_ids_sha256=digest(ids))
        if reply is None:
            rejection(self.tok,request,ids,e['reason'],'invalid_tool_output',False,chat=True)
            row.update(finish='invalid',invalid_tool=True)
        else:
            success(reply,CHAT)
            choice, = reply['choices']
            u, tm = reply['usage'], reply['timings']
            require(reply['model']==localhost.MODEL and reply['object']=='chat.completion'
                    and type(choice['index']) is int and choice['index']==0
                    and canonical(reply['token_ids'])==canonical(ids) and e['reason'] in ('stop','length')
                    and not tm.get('tool_retries') and tm['prefix_source']=='miss'
                    and u['prompt_tokens_details']['cached_tokens']==tm['reused_tokens']==0
                    and tm['drafts_taken']==e['taken'] and tm['drafts_offered']==e['offered']
                    and u['prompt_tokens']==len(prompt) and u['completion_tokens']==len(ids)
                    and u['total_tokens']==len(ids)+len(prompt), 'diagnostic usage mismatch')
            proposals.validate(native,tm,native['counter'],self.arm)
            reason, calls_hash, answer, _ = replay(self.tok,request,ids,e['reason'],choice)
            finish = choice['finish_reason']
            message = choice['message']
            row.update(finish=finish,reasoning_tokens=reason,calls_sha256=calls_hash,answer_sha256=answer,
                       calls=len(message.get('tool_calls',[])),solved=score(self.module,kind,ref,message,finish),
                       queue_ms=tm['queue_ms'],prefill_ms=tm['prompt_ms'],decode_ms=tm['decode_ms'],
                       ttft_ms=tm['first_token_ms'])
        self.events.append((row['case'],row['event_sha256'],row['copy_sha256']))
        c.trace_count+=1
        return row

    def run(self, prepare=None, profiles=None):
        require((prepare is not None) == self.offline, 'unexpected CPU script')
        a,c = self.a,self.c
        write(a.out/FILES[0],plan_for(a,a.start,a.start+a.count,self.offline))
        c.bind(FILES[0])
        rows = []
        with dispatch(c,profiles or live.PACK/'engines/vegajet_profiles.json') as port:
            with (a.out / FILES[1]).open('x') as out:
                for index in range(a.start,a.start+a.count):
                    case = self.cases[index]
                    if prepare:
                        prepare(case)
                    row = self.turn(index,case[2],case,port)
                    print(canonical(row).decode(),file=out,flush=True)
                    rows.append(row)
                    c.report['attempts'].append(diagnostic_attempt(row))
        c.bind(FILES[1])
        summary = summary_for(rows,self.offline)
        write(a.out/FILES[2], summary)
        c.bind(FILES[2])
        c.report['diagnostic'] = summary
        self.saved = digest([summary,c.report['attempts']])

    def final_check(self, log):
        c = self.c
        traces = list(records(log,self.arm))
        match_files(self.a.out,c.frozen_files,FILES)
        check_route(self.a.out,self.a.route,self.a.ctx,c.port,c.frozen_files)
        admissions.bind(self.a.out,c.report,self.a.route,log,complete=not self.offline)
        rows = [strict_json(line) for line in (self.a.out/FILES[1]).read_text().splitlines()]
        require(self.saved and self.saved==digest([c.report['diagnostic'],c.report['attempts']])
                and [digest(r) for r in rows] == [r['sha256'] for r in c.report['attempts']]
                and len(traces)==c.trace_count==len(rows)==self.a.count
                and self.events == [(t['case'],t['event_sha256'],t['copy_sha256']) for t in traces]
                and sha(TASKS) == PROGRAM, 'unexpected diagnostic traffic or changed receipts')
        self.verify(rows,traces,log,c.report)
        return len(traces)

    def verify(self,rows,traces,log,report):
        """Reconstruct prompts, parser output, grades and counted attempts from committed IDs."""
        weights(log,self.identity,getattr(self.a,'overlay',False))
        if not self.offline:
            origin(report)
        require(canonical(summary_for(rows,self.offline))==canonical(report['diagnostic'])
                and len(rows)==len(traces)==self.a.count and all(
                   canonical(r)==canonical(diagnostic_attempt(row))
                   for r,row in zip(report['attempts'],rows,strict=True)),
                'different diagnostic cohort or grade totals')
        last=0 if self.offline else report['ready_monotonic_ns']
        for index,(row,native) in enumerate(zip(rows,traces,strict=True),self.a.start):
            kind,i,request,ref=self.cases[index]
            frame=row['temperature']
            require(len(frame)==5 and all(type(v) is int for v in frame) and
                    0<frame[0]<=65 and 0<frame[1]<=74 and 0<frame[2]<=118 and frame[3]==0
                    and last<=frame[4] and (self.offline or frame[4]<=report['hardware_interval_ns'][1]),
                    'invalid diagnostic temperature')
            last=frame[4]
            if 'pulses' in report:
                require(report['pulses']['first']<=last<=report['pulses']['last'],
                        'diagnostic outside heartbeat interval')
            prompt=self.tok.encode(self.chat.render(request['messages'],request.get('tools'),
                                                   request['reasoning_effort']))
            binary,tag=fingerprint(tuple(prompt))
            expected=dict(input=tag,prompt=len(prompt),context=self.a.ctx,budget=512,cache='off',
                         reused=0,source='miss',drafts=1,reset=1,detail=int(self.a.trace==2),kv=8)
            require(all(native['begin'][k]==v for k,v in expected.items()),'unmatched diagnostic prompt')
            e=native['end']
            ids=[r['id'] for r in native['rows']]
            eos=ids.pop() if ids and ids[-1] in self.stops else None
            require(ids or eos is not None,'missing diagnostic answer')
            require(not self.stops.intersection(ids) and (eos is not None)==(e['reason']=='stop'),
                    'diagnostic stop token drift')
            fields=dict(ordinal=index,kind=kind,i=i,mode=request['reasoning_effort'],request_sha256=digest(request),
                prompt=len(prompt),prompt_sha256=binary,temperature=frame,solved=False,route=self.a.route,
                observed_ns=row['observed_ns'],router_wait=row['router_wait'],
                calls=0,reasoning_tokens=None,invalid_tool=False,wall_s=row['wall_s'],start=row['start'],generated=len(ids),
                eos=eos,native_end=e,proposals=native['proposal_counts'],copy_sha256=native['copy_sha256'],
                event_sha256=native['event_sha256'],case=native['case'],rank_sha256=digest(native['rows']),
                native_ids_sha256=digest(ids))
            require(type(row['wall_s']) is float and 0<row['wall_s']<=301,'invalid diagnostic wall time')
            if row['invalid_tool']:
                rejection(self.tok,request,ids,e['reason'],'invalid_tool_output',False,chat=True)
                fields.update(finish='invalid',visible=0,invalid_tool=True)
            else:
                require(e['reason'] in ('stop','length'),'cancelled response credited')
                reason,call_hash,answer,message=replay(self.tok,request,ids,e['reason'])
                finish='tool_calls' if message['tool_calls'] else e['reason']
                fields.update(finish=finish,visible=len(ids),calls=len(message['tool_calls']),
                    calls_sha256=call_hash,answer_sha256=answer,reasoning_tokens=reason,
                    solved=score(self.module,kind,ref,message,finish))
                for k in ('queue_ms','decode_ms','prefill_ms','ttft_ms'):
                    require(type(row[k]) in (int,float) and math.isfinite(row[k]) and row[k]>=0,
                            'invalid diagnostic time')
                    fields[k]=row[k]
            require(canonical(fields)==canonical(row),'diagnostic grade or native evidence changed')


def summarize(a):
    """Revalidate and pool disjoint diagnostic slices without opening a service."""
    require(a.out.resolve().is_relative_to(live.ROOT.resolve()),'use campaign bulk output')
    archive=reviewed(a.pin)['archive']
    build=archive/'build/engines/hy41'
    identity=identities(build,archive/'assets.json',a)
    trial=Diagnostic(SimpleNamespace(a=a),build/'tokenizer.json',identity=identity)
    completed,inputs,jobs={},{},set()
    last=(0,0)
    for folder in a.summarize:
        require(folder.resolve().parent==BUCKET.resolve() and not folder.is_symlink() and
                not (folder/'live.json').is_symlink(),'unexpected diagnostic run path')
        read=lambda name:strict_json((folder/name).read_bytes())
        report=read('live.json')
        require(report['stage']=='protocol' and report['status']=='OBSERVATION_ONLY'
                and report['pack']==a.pin and report['drained'] is True and not report.get('error')
                and report['stock'] is (not a.overlay) and report['pairs']==[] and report['job'] not in jobs,
                'failed, mixed or repeated diagnostic lease')
        trusted_lease(folder,report,identity,FILES,diagnostic=True)
        require(report['guard_sha256']==live.attest.PAIRED_GUARD and report.get('child_launch')
                and report.get('child_diagnostics'),
                'old launch cannot establish diagnostic performance')
        jobs.add(report['job'])
        last=chronology(last,report)
        plan=read(FILES[0])
        first,end=plan['selected']
        require(type(first) is type(end) is int and 0<=first<end<=120 and
                end-first==report['native_count']==report['expected_turns']
                and canonical(plan)==canonical(plan_for(a,first,end)),'different diagnostic selection')
        a.start,a.count=first,end-first
        rows=[strict_json(line) for line in (folder/FILES[1]).read_bytes().splitlines()]
        log=(folder/'server.log').read_text()
        trial.verify(rows,list(records(log,trial.arm)),log,report)
        require(canonical(read(FILES[2]))==canonical(report['diagnostic'])
                and sum(r['wall_s'] for r in rows)<=report['wall'],'invalid diagnostic duration or summary')
        for row in rows:
            require(row['ordinal'] not in completed,'repeated diagnostic case')
            completed[row['ordinal']]=row
        inputs[str(folder)]=sha(folder/'live.json')
    require(completed,'empty diagnostic collection')
    summary=summary_for(list(completed.values()),False)
    summary.update(route=a.route,missing=sorted(set(range(120))-completed.keys()),inputs=inputs,
                   weights=weight_kind(a.pin,not a.overlay),promotion=False,task_credit=False,
                   identity=digest(identity),regraded=len(completed))
    write(a.out,summary)
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--pin',required=True)
    parser.add_argument('--q08',choices=('stock','full'),help='numeric Q08 structural diagnostics only')
    parser.add_argument('--route',choices=['direct','router'],default='direct')
    parser.add_argument('--trace',type=int,choices=[1,2],default=1)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--seconds',type=int)
    parser.add_argument('--summarize',type=Path,nargs='+',help='offline verification of drained runs')
    parser.add_argument('--reset',action='store_true',required=True)
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--count',type=int,default=120)
    parser.set_defaults(ctx=262144,overlay=False,stage='protocol',prefix_ram=False,
                        experiment=PILOT,blocks=1,arm='stock',split='pilot',cold=False)
    a=parser.parse_args()
    select_weights(a)
    if a.summarize:
        require(a.seconds is None and a.start==0 and a.count==120,'unexpected offline options')
        summarize(a)
        return 0
    require(sha(live.PACK/'live.sha256') == a.pin, 'unexpected diagnostic pack')
    require(0<=a.start<120 and 0<a.count<=120-a.start and a.seconds and 345<a.seconds<=21600,'invalid diagnostic range')
    identity=identities(live.BUILD, live.PACK/'assets.json', a)
    a.sources = [*launch_sources(live.PACK),TASKS]
    c,prepared=prepare_client(a,identity,Diagnostic.prepare)
    c.report.update(expected_turns=a.count,route=a.route,frozen=FREEZE,comparison=a.experiment,split='pilot',
                    client_started_s=c.started)
    trial=Diagnostic(c,live.BUILD/'tokenizer.json',identity=identity,prepared=prepared)
    with c.opened():
        trial.run()
    return 0 if c.report['status']=='OBSERVATION_ONLY' else 1


if __name__ == '__main__':
    sys.exit(main())
