#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""No device or queue access. Inject broker and wrapper faults into the foreground client."""
import copy
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock, patch
from live import HERE, PROJECT, Client, write, attest, drain, require, sha, series, read_trace

def check(root,pack):
    p=root/'n8stock'
    log=(p/'server.log').read_text()
    record=json.loads((p/'live.json').read_text())
    job=json.loads((p/'job.json').read_text())
    # Private in-memory fixture derived from a real earlier run. Never edit
    # historical files or apply current attestation retroactively to a run.
    with tempfile.TemporaryDirectory(dir=root) as work:
        out=Path(work)
        a=SimpleNamespace(ctx=1048576,out=out,stage='raw8',trace=1,overlay=False,seconds=350,
                          pin=record['pack'],reset=True,prefix_ram=False)
        require(a.pin==sha(pack/'live.sha256'),'supply the archived live2 package')
        client=Client(a)
        client.port=int(record['command'][6])
        client.trace_count=1
        for name in ('ready.json','prequeue.json','ready.frame','job.json'):
            shutil.copyfile(p/name,out/name)
        record.update(input_hashes=attest.manifest(client,PROJECT,pack,HERE),expected_turns=1,
                      source_sha256=client._source_sha,ledger_row=job,fixture=True)
        old=record['attempts'][0]
        record['collection_interval_ns']=[round(old['start']*1e9),
                                          round((old['start']+old['wall'])*1e9)]
        client.log.write_text(log)
        for key,t in read_trace(log.splitlines(True)).items():client.remember(key,t)
        write(out/'plan.json',dict(record,attempts=[],pairs=[]))
        write(out/'turn-000.json',record['attempts'][0])
        client.bind('ready.frame','prequeue.json','plan.json','ready.json','turn-000.json')
        client.report=copy.deepcopy(record)
        client.log.write_text(log)
        attest.validate(client,log,PROJECT,pack,HERE)
        require(client.report['status']=='OBSERVATION_ONLY','should not credit a single case as a pair')
        mutations=['trailing','wrong_wire','order','more','no_exit','no_ack','ras','launcher','missing_pair',
                   'bits','flag','stop','reader','no_ledger','changed_turn','bad_source','bad_argv','bad_type']
        faults={'queue':'[vegajet::kfd] QUARANTINE rank=2 type=COMPUTE queue_id=7 errno=5',
                'allocation':'[vegajet::kfd] QUARANTINE type=BO op=FREE handle=7',
                'release':'[vegajet::kfd] release refused: handle 9 is not in the ownership registry',
                'uncertain':'[vegajet::kfd] uncertain submission; process quarantined, restart required',
                'fence':'VJSDMA: GPU 1 SDMA fence timeout after 200000 us'}
        ack='HY41 shutdown '+job['id']+' requested'
        addr='address check: 14130 launches PASS\n'
        copy_line=next(l for l in log.splitlines(True) if l.startswith('MEASURED COPY '))
        skip=next(l for l in log.splitlines(True) if l.startswith('MEASURED SKIP '))
        ready=next(l for l in log.splitlines(True) if l.startswith('ready on '))
        changes={
            'duplicate_sclk':log.replace('"sclk":','"sclk":0,"sclk":'),
            'nonfinite_reading':log.replace('"sclk":','"bad":1e999,"sclk":'),
            'extra_ready':log.replace(ready,ready+ready.replace('stock','uncensored')),
            'late_copy':log.replace(copy_line,'').replace('engine ended with 0\n','engine ended with 0\n'+copy_line),
            'impossible_detail':log.replace('369 @walk','999999 @walk'),
            'changed_skip':log.replace(skip,skip.replace('0 0 0','0 0 1')),
            'foreign_skip':log.replace(skip,skip.replace('case ask-','case other-')),
            'extra_skip':log.replace(skip,skip*2),
            'no_skip':log.replace(skip,''),
            'extra_stop':log.replace(ack,ack+'\n'+ack.replace('requested','signal')),
            'wrong_stop':log.replace(ack,ack.replace('requested','signal')),
            'early_pass':addr+log.replace(addr,''),
            'duplicate_pass':log.replace(addr,addr*2),
            'bad_pass':log.replace(addr,addr+'address check: 7 launches FAIL\n'),
            'no_pass':log.replace(addr,''),
            'no_copy':log.replace(copy_line,''),
            'extra_copy':log.replace(copy_line,copy_line*2),
            'changed_copy':log.replace(copy_line,copy_line.replace('0 of 11','1 of 11')),
            'wrong_arm':log.replace(copy_line,copy_line.replace('@copy@','@other@')),
        }
        mutations.extend(changes)
        mutations.extend(('no_interval','late_start','early_end','reversed_interval'))
        mutations.extend(faults)
        for problem in mutations:
            client.report=copy.deepcopy(record)
            r=client.report
            data=log
            if problem in changes:
                data=changes[problem]
                require(data!=log,'invalid mutation')
            if problem in faults:
                data=log.replace('engine ended with 0',faults[problem]+'\nengine ended with 0')
            if problem=='trailing':data+='HY41V2 BEGIN case=bad\n'
            if problem=='wrong_wire':r['attempts'][0]['ids'][0]+=1
            if problem=='no_interval':del r['collection_interval_ns']
            if problem=='late_start':r['collection_interval_ns'][0]+=1
            if problem=='early_end':r['collection_interval_ns'][1]-=1
            if problem=='reversed_interval':r['collection_interval_ns'].reverse()
            if problem=='order':r['attempts'][0]['native_case']='bogus'
            if problem=='more':r['expected_turns']=2
            if problem=='no_exit':data=data.replace('engine ended with 0','engine ended with 1')
            if problem=='no_ack':data=data.replace('HY41 shutdown','HY41 no_shutdown')
            if problem=='ras':r['launch']['initial']['cards'][0]['errors']['umc']['ue']=1
            if problem=='launcher':r['input_hashes'][str(pack/'vegajet-run')]='changed'
            if problem=='missing_pair':r['require_pairs']=True
            if problem=='bits':data=data.replace('41d781a4','41d781a5',1)
            if problem=='flag':data=data.replace('reset=1','reset=0')
            if problem=='stop':data=data.replace('reason=length','reason=stop')
            if problem=='reader':data=''.join(line for line in log.splitlines(True) if not line.startswith('HY41V2 READER '))
            if problem=='no_ledger':(out/'job.json').rename(out/'saved')
            if problem=='changed_turn':(out/'turn-000.json').write_text('{}')
            if problem=='bad_source':r['source_sha256']='bad'
            if problem=='bad_argv':data=data.replace('"--stock"','"--unknown"')
            if problem=='bad_type':
                fake=dict(job,cards=[False,True,2])
                (out/'job.json').write_text(json.dumps(fake))
                r['ledger_row']=fake
            client.log.write_text(data)
            try:attest.validate(client,data,PROJECT,pack,HERE)
            except (ValueError,TypeError,FileNotFoundError):pass
            else:raise AssertionError(problem)
            if problem=='no_ledger':(out/'saved').rename(out/'job.json')
            if problem=='bad_type':shutil.copyfile(p/'job.json',out/'job.json')
            if problem=='changed_turn':
                (out/'turn-000.json').rename(out/'badturn')
                write(out/'turn-000.json',record['attempts'][0])
    cases=['ok','marker','wait','ledger','wrong-id','wrong-purpose','wrong-mask','wrong-uid',
           'wrong-cards','wrong-max_sec','wrong-op','damaged-log','killpg']
    for case in cases:
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            t=Path(tmp)
            client.a.out=t
            client.log=t/'test.log'
            client.log.write_text(log if case!='damaged-log' else 'HY41 live {')
            client.report=dict(job=job['id'],status='INCOMPLETE')
            if case in ('marker','killpg'):(t/('shutdown.'+job['id'])).touch()
            if case=='marker':client.report['error']='original'
            process=client.server=Mock(pid=77)
            process.poll.side_effect=[None,0 if case not in ('marker','wait','killpg') else None]
            process.wait.return_value=0
            if case=='wait':process.wait.side_effect=subprocess.TimeoutExpired('fixture',30)
            item=copy.deepcopy(job)
            if case.startswith('wrong-'):item[case[6:]]=None
            with patch.object(drain.os,'killpg') as kill,patch.object(drain.time,'sleep'),\
                 patch.object(drain.subprocess,'check_output') as broker:
                if case=='killpg':kill.side_effect=PermissionError
                broker.return_value=b'{' if case=='ledger' else json.dumps({'jobs':[item]})
                drain.finish(client,t,write)
                require(broker.called,'wrapper failure skipped reconciliation')
                if case in ('marker','killpg','wait'):kill.assert_called_once_with(77,signal.SIGINT)
                require((case=='ok')==('error' not in client.report),'cleanup fault credited '+case)
                if case=='marker':require(client.report['error']=='original','lost primary error')
                if case in ('marker','wait','killpg'):require(client.report['drained'],'lost terminal record')
    for stage in ('raw64','prefix','tails8','8k','order','edges','historical','traffic'):
        a.stage=stage
        a.process='shorter-2633-1229'
        cases2=list(series(a))
        require(len(cases2)>=2,'empty phase')
        require(max(len(t.prompt) for t in cases2)<=(65536 if stage=='raw64' else 8192),'unexpected length')
    print('PASS private historical replay,',len(mutations),'faults,',len(cases),'broker/wrapper states, 8 bounded stages')

if __name__=='__main__':check(*map(Path,sys.argv[1:]))
