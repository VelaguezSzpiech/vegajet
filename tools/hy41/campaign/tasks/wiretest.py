#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Test actual loopback handlers and attached CLI against authored replies. No engine load."""
import argparse
from contextlib import redirect_stdout
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch
from common import (ARCHIVE, BUCKET, HERE, PROTOCOL, ROOT, canonical, digest, identities, live, paired, require,
                    sha, strict_json, write)
from collect import Collector, gather, parity, prior, remaining
from diagnostic import Diagnostic
import endpoints
from regrade import Replay


def fixture(module, path):
    spec = importlib.util.spec_from_file_location(module, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


http = fixture('handler_fixture', PROTOCOL/'offline.py')
task = fixture('task_fixture', HERE/'offline.py')
PROFILES = ROOT/'engines/vegajet_profiles.json'
BUILD = ARCHIVE/'build/engines/hy41'


class Reply:
    """Supply token frames only at the API boundary, never replace HTTP exchange or scoring."""
    def __init__(self, client, renderer):
        self.client, self.renderer = client, renderer
        self.writer = task.ScriptedHTTP(client)
        self.writer.renderer = renderer
        self.script = []

    def diagnostic(self, case):
        kind,_,request,answer = case
        require(not self.script, 'unfinished diagnostic')
        if kind == 'tool':
            text = task.scripted_block('weather', answer)
        elif kind == 'codec':
            a,b = answer
            text = canonical({'send.py':f'x*{a}+{b}', 'recv.py':f'(x-{b})//{a}'}).decode()
        elif kind == 'ledger':
            text = canonical(answer).decode()
        else:
            text = answer
        self.script.append((request['reasoning_effort'],text))

    def pilot(self, case, slot):
        require(not self.script, 'unfinished previous task')
        mode = paired.settings(case,slot['arm'])['reasoning_effort']
        self.script.extend((mode,task.scripted_block(name,args)) for name,args,_ in case.steps)
        self.script.append((mode,canonical(case.reference).decode()))

    def ask(self, ids, new, drafts, policy, check_client, info):
        require(drafts and policy == ' off' and self.script, 'unexpected synthetic generation')
        check_client()
        mode, text = self.script.pop(0)
        prefix = 'PRIVATE-FIXTURE-WIRE</think:opensource>' if mode=='high' else ''
        tokens = self.renderer.tok.encode(prefix+text)
        require(len(tokens) < new, 'authored answer over budget')
        self.writer.trace(ids,tokens,new)
        name='synthetic-'+str(self.writer.serial)
        # Authored replies enter directly without queueing.
        info['queue_ms'] = 0.0
        yield ['START',name,0,1,'miss']
        yield ['TOK',name,*tokens,self.renderer.tok.special['<｜hy_end:opensource｜>']]
        yield ['END',name,'stop',len(tokens),0,0,1]


def run(root, renderer, route, kind):
    diagnostic = kind=='diagnostic'
    paired_test = kind=='T02'
    a = task.options(root/(route+'-'+kind),experiment='T02' if paired_test else task.PILOT,
                     task_id='pilot-tool-00' if paired_test else None, seconds=3600, stage='protocol',
                     route=route, count=120 if diagnostic else (3 if paired_test else 60))
    a.out.mkdir(mode=0o700)
    identity = identities(BUILD, BUCKET/'assets.json', a)
    with http.fixture(a,renderer,BUILD/'hy41_serve.py') as (c, data):
        data['launch']['host'] = identity['identities']['build']
        data['launch']['command'] += ['--trace-committed','1','--reset-far-padding']
        # A local fixture receipt for attachment tests only. Never pass to live.initialize.
        (a.out/'ready.json').write_bytes(canonical(data))
        c.bind('ready.json')
        c.report.update(launch=data['launch'],scope='SYNTHETIC CPU ONLY')
        source = Reply(c,renderer)
        c.engine.ask=source.ask
        if diagnostic:
            job=Diagnostic(c,BUILD/'tokenizer.json',offline=True)
            job.run(source.diagnostic,PROFILES)
            rows = [strict_json(line) for line in (a.out/'diagnostic.jsonl').read_text().splitlines()]
            require(len(rows)==120 and all(row['solved'] for row in rows), 'diagnostic control failed')
            require(sum(r['calls'] for r in rows)==24, 'missing weather control')
        else:
            slots, done, inputs=gather(a,identity,True)
            selected=remaining(a,slots,done)
            job=Collector(c,BUILD/'tokenizer.json',identity,selected,inputs,offline=True)
            job.run(source.pilot,PROFILES)
            rows = [strict_json(line) for line in (a.out/'tasks.jsonl').read_text().splitlines()]
            require(len(rows)==a.count and all(row['solved'] for row in rows), 'authored pilot failure')
            if paired_test:
                checks = list(parity(rows))
                require(len(checks)==2 and checks[0].get('turn')==0 and
                        'turn' not in checks[1] and all(p['diagnostic_match'] for p in checks),
                        'paired tool replay failed')
            else:
                require(sum(r['calls'] for r in rows)==24 and sum(r['passed'] for r in rows)==408,
                        'incomplete grading coverage')
        log = c.log.read_text()
        n = c.final_check(log)
        require(not source.script and n==source.writer.serial, 'unused scripted output')
        task.rejected(lambda:c.final_check(log.replace('3f800000','3f800001',1)))
        task.rejected(lambda:c.final_check(log+log))
        task.rejected(lambda:c.final_check(log.replace('MEASURED COPY','removed counter',1)))
        task.rejected(lambda:c.final_check(log.replace('MEASURED SKIP','removed counter',1)))
        mutations = 4
        if route=='router':
            for mutation in ('wrong_model','wrong_context'):
                def corrupt(raw):
                    obj=strict_json(raw)
                    if 'argv' in obj and 'result' in obj:
                        result=obj['result']
                        if mutation=='wrong_model':
                            result['routes'][next(iter(result['routes']))]='wrong-engine'
                        else:
                            result['hy41_long_profiles'][result['profile']]=1024
                    return obj
                with patch.object(endpoints,'strict_json',corrupt):
                    task.rejected(lambda:c.final_check(log))
                    mutations+=1
        for name in sorted(c.frozen_files.keys() - {'ready.json'}):
            value = c.frozen_files[name]
            c.frozen_files[name] = '0'*64
            task.rejected(lambda:c.final_check(log))
            c.frozen_files[name] = value
            mutations+=1
        c.report['attempts'][0]['sha256']='bad'
        task.rejected(lambda:c.final_check(log))
        c.report['attempts'][0]['sha256']=digest(rows[0])
        mutations+=1
        require(c.final_check(log)==n, 'fixture cleanup failed')
        c.report.update(drained=False,status='FIXTURE',native_count=n,wall=None,receipt_sha256=c.frozen_files,
                        evidence_sha256={p.name:sha(p) for p in a.out.iterdir() if p.is_file()})
        write(a.out/'live.json',c.report)
        if not diagnostic:
            prior(a.out,identity,slots,True,Replay(BUILD/'tokenizer.json'))
            task.rejected(lambda:prior(a.out,identity,slots,False))
            mutations+=1
        for path in a.out.glob('*.json*'):
            require('PRIVATE-FIXTURE-WIRE' not in path.read_text(), 'private fixture content leaked')
    return rows,dict(route=route, workload=kind, authored_cases=len(rows), turns=n,
                     rejected_mutations=mutations, model_measurements=0)


def fingerprint(row):
    # Compare delivered answer, tool actions, prompt and committed ranks across transport.
    if 'kind' in row and 'mode' in row:
        return [row[k] for k in ('ordinal','request_sha256','native_ids_sha256','rank_sha256','answer_sha256',
                                 'calls_sha256','finish','eos','solved')]
    return [row['ordinal'],row['solved'],row['answer_sha256'],
            [[o[k] for k in ('history_sha256','calls_sha256','content_sha256','native_ids_sha256',
                            'rank_sha256','diagnostic_sha256','eos','finish')] for o in row['observations']]]


def main():
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workload',choices=['pilot','T02','diagnostic','all'],default='all')
    a=parser.parse_args()
    require(a.out.resolve().is_relative_to(live.ROOT.resolve()), 'require private bulk storage')
    a.out.mkdir(mode=0o700,parents=True,exist_ok=False)
    engine=http.Renderer(BUILD)
    checks=[]
    phases=['T02','pilot','diagnostic'] if a.workload=='all' else [a.workload]
    with (a.out/'fixture.log').open('x') as out,redirect_stdout(out):
        for kind in phases:
            baseline=None
            for route in ('direct','router'):
                rows,stats=run(a.out,engine,route,kind)
                checks.append(stats)
                view=[fingerprint(r) for r in rows]
                if baseline is not None:
                    require(canonical(view)==canonical(baseline), 'direct and routed trials differ')
                baseline=view
    summary=dict(scope='SYNTHETIC AUTHOR RESPONSES ONLY',status='PASS',checks=checks,
                 confirmation_requests=0,model_measurements=0,promotion=False)
    write(a.out/'fixture.json',summary)
    print(json.dumps(summary))


if __name__=='__main__':
    main()
