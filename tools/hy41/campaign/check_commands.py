#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise real campaign CLIs against sealed archives, absolutely stopping before live.initialize."""
import argparse
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE/'tasks'),str(HERE/'protocol')]
from common import ARCHIVE, BUCKET, RAW5, live, require, reviewed, sha, write
from pack_identity import TIMED_PACKS, ARCHIVED, SPLIT_PACKS
from check_channel import manifest
import collect
import diagnostic
import run


class StoppedBeforePreflight(Exception):
    pass


def fail(*args,**kwargs):
    raise AssertionError('attempted child process, network or live preflight')


def invocation(script,pin,route,options,designation,*,overlay=False):
    folder=BUCKET/designation
    pack=reviewed(pin)['archive']
    build=pack/'build/engines/hy41'
    require(pack!=live.PACK and build!=live.BUILD and not folder.exists(),'archive and new output required')
    prefix={collect:['live'],diagnostic:[],run:['--live']}[script]
    argv=[str(Path(script.__file__).resolve()),*prefix,'--pin',pin,'--reset',*options,
          '--route',route,'--out',str(folder)]
    def stop(a):
        require(a.stage=='protocol' and a.reset is True and a.trace==1 and a.ctx==262144
                and a.pin==pin and a.route==route and a.prefix_ram is False and a.overlay is overlay
                and 180<=a.seconds<=21600 and a.out.parent==BUCKET and
                re.fullmatch('[a-z0-9][a-z0-9_-]{1,63}',a.out.name),'incorrect parser defaults')
        inputs=live.attest.manifest(type('Client',(),dict(a=a)),live.PROJECT,pack,live.HERE)
        require(inputs and str(pack/'engines/vegajet_profiles.json') in inputs and
                str(HERE/'protocol/pack_identity.py') in inputs,'missing frozen inputs')
        raise StoppedBeforePreflight(dict(inputs=len(inputs),argv=argv,stage=a.stage,
                                         seconds=a.seconds,archive=str(pack)))
    with patch.object(sys,'argv',argv),patch.multiple(live,PACK=pack,BUILD=build,
                  initialize=stop,preflight=fail),patch.object(subprocess,'Popen',fail), \
                  patch.object(socket.socket,'connect',fail),patch.object(socket.socket,'bind',fail):
        try:
            script.main()
        except StoppedBeforePreflight as ended:
            require(not folder.exists(),'CLI created live output')
            return ended.args[0]
    raise AssertionError('did not stop before preflight')


def exercise(protocol_only=False):
    commands=[]
    rejects=[]
    def reject(expected,*args):
        try:
            invocation(*args)
        except ValueError as error:
            require(expected in str(error),'failed unintended gate '+str(error))
            rejects.append(expected)
        else:
            raise AssertionError('invalid command reached owner')
    stream=['--ctx','262144','--seconds','1800','--trace','1','--phase','stream-tools']
    cancel=['--ctx','262144','--seconds','300','--trace','1','--phase','cancel']
    task=['--seconds','900','--count','1']
    diag=['--seconds','600','--start','0','--count','4']
    for pin in sorted(ARCHIVED):
        reject('historical only',run,pin,'both',stream,'invalid-pre-split')
        if protocol_only:
            continue
        reject('historical only',collect,pin,'direct',task,'invalid-pre-split-task')
        reject('historical only',diagnostic,pin,'direct',diag,'invalid-pre-split-diag')
    for pin,entry in SPLIT_PACKS.items():
        name='r7n' if entry['marked_prefill'] else 'r6n'
        pack=reviewed(pin)['archive']
        manifest(pack/'live.sha256',pin,[])
        manifest(pack/'build/engines/hy41/runtime.sha256',entry['runtime'],['BUILT'])
        commands.append(invocation(run,pin,'both',stream,'t03-stream-'+name+'-01'))
        args=(run,pin,'both',cancel,'t03-cancel-'+name+'-01')
        if entry['marked_prefill']:
            commands.append(invocation(*args))
        else:
            reject('cancellation trace capability',*args)
        if protocol_only:
            continue
        for route in ('direct','router'):
            commands.append(invocation(collect,pin,route,task,'task-first-'+name+'-'+route))
            commands.append(invocation(diagnostic,pin,route,diag,'diagnostic-first-'+name+'-'+route))
            for exp in ('T01-direct','T01-route','T02','T04','Q08'):
                bracket=['--seconds','2100','--count','3'] if exp!='Q08' else task
                commands.append(invocation(collect,pin,route,bracket+['--experiment',exp,'--blocks','5'],
                                           exp.lower()+'-pilot-'+name+'-'+route))
                commands.append(invocation(collect,pin,route,['--seconds','7200','--experiment',exp,
                                           '--quality-only'],exp.lower()+'-natural-'+name+'-'+route))
    reject('untimed release',run,RAW5,'both',stream,'invalid-legacy-protocol')
    if not protocol_only:
        reject('untimed release',collect,RAW5,'direct',task,'invalid-legacy-task')
        reject('untimed release',diagnostic,RAW5,'direct',diag,'invalid-legacy-diagnostic')
    require(commands,'no current isolated release available')
    return commands,rejects


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--protocol-only',action='store_true')
    a=p.parse_args()
    target=a.out
    require(target.resolve().is_relative_to((BUCKET/'tools').resolve()) and not target.exists(),
            'new CPU evidence path required')
    commands,rejected=exercise(a.protocol_only)
    summary=dict(status='PASS',scope='Argument parsing and archived release checks only',
                 authorization=False,preflight=False,device_access=False,live=False,model_measurements=0,
                 commands=len(commands),rejected=rejected,checker_sha256=sha(Path(__file__)),
                 protocol_only=a.protocol_only)
    write(target,dict(summary,validated=commands))
    print(json.dumps(summary))
