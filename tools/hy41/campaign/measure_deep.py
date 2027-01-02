#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Replay one retained long-context acquisition with no device, server or active pack."""
import argparse
from array import array
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import measure_serial as ms
import paired_clock
from live import sha,require,proposals,PACK,BUILD
from transcript import same
from drain import strict_json

ROOT=ms.crosscheck.p.ROOT

def pinned_reader(r):
    # Load only the archived parser included in the audited acquisition inventory.
    pack=ROOT/ms.crosscheck.INVENTORIES[r['pack']]
    require(sha(pack/'live.sha256')==r['pack'],'unknown runtime')
    entries=dict(line.split(maxsplit=1)[::-1] for line in (pack/'live.sha256').read_text().splitlines())
    folder=pack/'build/engines/hy41'
    for name in ('hy41_text.py','chat_template.jinja','tokenizer.json','arm.txt'):
        path=folder/name
        require(not path.is_symlink() and path.is_file() and
                entries['build/engines/hy41/'+name]==sha(path)==r['input_hashes'][str(BUILD/name)],
                'changed tokenizer input '+name)
    path=folder/'hy41_text.py'
    if 'hy41_text' not in sys.modules:
        spec=importlib.util.spec_from_file_location('hy41_text',path)
        text=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(text)
        sys.modules['hy41_text']=text
    import deep_read as reader
    text=reader.inputs.hy41_text
    require(Path(text.__file__).resolve()==path.resolve(),'reader from another inventory')
    return reader,text

def remake(r):
    meta=r['fixture']
    read,text=pinned_reader(r)
    stage=meta['stage']
    require(stage in read.inputs.STAGES,'unknown generator')
    speed=stage in ('repeat','coding','edit','json')
    opts=SimpleNamespace(stage=stage,deep_stage=stage,ctx=r['context'],seed=meta['seed'],
            share=meta['share'],slot=meta['slot'],slots=meta['slots'],drafts=meta['drafts'],
            length=meta['prompt'] if speed else None,budget=meta['budget'] if speed else None)
    tok=text.Tokenizer()
    fixture=read.inputs.make(opts,tok,text.Chat(tokenizer=tok))
    require(same(fixture.meta,meta),'changed fixture or answer key')
    return read,opts,fixture,tok

def overflow(ctx):
    for n,b in ((ctx,1),(ctx+1,1),(ctx-1,2),(ctx-4096,4097)):
        message=f'the text has {n} tokens'
        if n<ctx:message+=f' and {b} were requested'
        yield dict(prompt=n,budget=b,response={'error':dict(message=message+f', the context holds {ctx}',
                   type='invalid_request_error',param=None,code=400)})

def verify(name,pin,score):
    require(re.fullmatch(r'[a-z0-9][a-z0-9_-]{1,63}',name) and
            all(re.fullmatch('[a-f0-9]{64}',s) for s in (pin,score)),'expected slug and two immutable pins')
    path=ROOT/name
    require(sha(path/'live.json')==pin and sha(path/'score.json')==score,'changed receipt or grade')
    report=ms.data(path/'live.json')
    require(report['status']=='OBSERVATION_ONLY' and report['stage']=='protocol' and
            report['timing_credit'] is False and not report['pairs'] and
            report['require_pairs'] is False and report['expected_turns']==report['native_count']==1,
            'not one complete serial measurement')
    exact,=ms.load(path,pin)
    witness=paired_clock.regrade(ROOT,name)
    require(witness['live_sha256']==pin,'different thermal acquisition')
    read,opts,fixture,tok=remake(report)
    tr,=ms.crosscheck.load(path)[1]
    expected=fixture.case
    turn,=report['attempts']
    wire=ms.data(path/'wire.json')
    log=(path/'server.log').read_text()
    content=array('I',expected.prompt)
    require(content.itemsize==4 and sys.byteorder=='little' and
            sha(path/'prompt.u32')==hashlib.sha256(content.tobytes()).hexdigest()==turn['sha256']
            and (path/'prompt.u32').stat().st_size==4*len(content),'different input IDs')
    for key,value in expected.identity().items():
        require(same(turn[key],value),'changed request identity '+key)
    details=read.receipt.align(tok,expected,wire,tr,opts.ctx)
    require(all(same(turn[k],v) for k,v in details.items()),'different HTTP tokens or timing')
    read.receipt.adapter(log,turn)
    trace=proposals.parse(log)
    diag=read.receipt.decode(log,turn,trace.get(turn['native_case']),report['decode_tag'],
                             report['selector'],expected.prompt)
    require(same(report['decode_observation'],diag),'wrong decode counters')
    files={'ready.frame','prequeue.json','plan.json','ready.json','prompt.u32','wire.json',
           'turn-000.json','server.log','job.json'}
    if opts.stage=='last':
        files.add('limit.json')
        require(report['overflow_cases']==4 and same(ms.data(path/'limit.json'),list(overflow(opts.ctx)))
                and tr['rows'][-1]['at']==opts.ctx-1,'overflow or last position not established')
    require(set(report['evidence_sha256'])==files and
            {p.name for p in path.iterdir()}==files|{'score.json','live.json'} and
            all(p.is_file() and not p.is_symlink() for p in path.iterdir()),'unbound depth evidence')
    with tempfile.TemporaryDirectory(dir=ROOT) as td:
        quality=read.score(opts,fixture,wire['choices'][0]['text'],details['finish'],Path(td))
    recorded=dict(quality,live_sha256=pin,wire_sha256=sha(path/'wire.json'),fixture=fixture.meta,
                  lease_job=report['job'],elapsed=report['wall'])
    require(same(ms.data(path/'score.json'),recorded),'not the retained grade')
    require(sha(path/'live.json')==pin and sha(path/'score.json')==score
            and all(sha(path/n)==d for n,d in report['evidence_sha256'].items()),'late receipt change')
    return dict(result='SERIAL_OBSERVATION',fixture=fixture.meta,score_sha256=score,
                quality=quality,timing=exact,watch=witness,diagnostics=diag,
                last_position=tr['rows'][-1]['at'],active_context=opts.ctx,
                active_sessions=1,promotion=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('name')
    p.add_argument('live_sha256')
    p.add_argument('score_sha256')
    a=p.parse_args()
    print(json.dumps(verify(a.name,a.live_sha256,a.score_sha256),allow_nan=False,indent=2))
