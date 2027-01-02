#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Measure CPU setup placement before an in-memory admission boundary. No launcher or service."""
import argparse
from contextlib import contextmanager, ExitStack
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from unittest.mock import patch

import check_commands as cmds
from common import BUCKET, Q08_NUM, canonical, live, require, reviewed, sha, write
from endpoints import verify_setup
from inventory import Inventory

from pack_identity import RAS_NUM as PIN


class Probed(Exception):
    pass


def execute(root,mode):
    q08=mode.startswith('q08')
    pin=Q08_NUM if q08 else PIN
    pack=reviewed(pin)['archive']
    build=pack/'build/engines/hy41'
    require(pack!=live.PACK and build!=live.BUILD,'only archived inputs')
    if mode.startswith('t03'):
        script=cmds.run
        phase='cancel' if mode=='t03-cancel' else 'stream-tools'
        opts=['--live','--ctx','262144','--phase',phase,'--seconds','300' if phase=='cancel' else '1800',
              '--route','both']
    elif mode.endswith('diag'):
        script=cmds.diagnostic
        opts=['--seconds','900' if q08 else '720','--start','0','--count','8','--route','router']
        if q08:
            opts+=['--q08','full']
    else:
        script=cmds.collect
        opts=['live','--quality-only','--experiment','Q08' if q08 else 'T01-direct',
              '--seconds','7200','--route','direct']
    args=[script.__file__,*opts,'--reset','--pin',pin,'--out',str(root)]
    samples={}
    class Local(Inventory):
        def __init__(self,identity):
            super().__init__(identity,root/'synthetic-journal')

    def fake_initialize(a):
        require(a.out==root and a.pin==pin and sha(pack/'live.sha256')==pin,'wrong synthetic boundary')
        samples['admission']=time.monotonic_ns()
        return live.Client(a)

    @contextmanager
    def before_submission(client):
        a=client.a
        require(a.out==root and not client.server and not client.report['attempts'] and
                client.initial_pin==a.pin==sha(pack/'live.sha256'),'unexpected client')
        # Mirror only CPU work between preflight and the final admission check.
        # Never enter Client.opened, use the queue, or issue any network call.
        samples['before_manifest']=time.monotonic_ns()
        inputs=live.attest.manifest(client,live.PROJECT,pack,live.HERE)
        receipt=dict(scope='SYNTHETIC CPU ONLY',inputs=inputs,report=client.report)
        write(root/'cpu-manifest.json',receipt)
        client.bind('cpu-manifest.json')
        require(client.frozen_files['cpu-manifest.json']==sha(root/'cpu-manifest.json'),
                'corrupt synthetic manifest')
        samples['after_manifest']=time.monotonic_ns()
        if script is not cmds.run:
            samples['loader_s']=verify_setup(dict(client.report),client.report,samples['admission'])
            runner=client.final_check.__self__
            if script is cmds.collect:
                require(runner.renderer.tok is not runner.bound.tok and not runner.renderer.tok.known
                        and not runner.bound.tok.known and not runner.renderer.prefixes
                        and len(runner.selected)==60 and (root/'task-plan.json').is_file(),
                        'pilot layout or independent text state lost')
            else:
                require(not runner.tok.known and len(runner.cases)==120,'diagnostic text state prewarmed')
        samples['inputs']=len(inputs)
        raise Probed
        yield

    def prohibit(*args,**kw):
        raise AssertionError('attempted device, socket or child process access')

    with ExitStack() as context:
        context.enter_context(patch.object(sys,'argv',args))
        context.enter_context(patch.multiple(live,PACK=pack,BUILD=build,initialize=fake_initialize,
                                            choose_port=lambda n:4077,preflight=prohibit))
        context.enter_context(patch.object(live.Client,'opened',before_submission))
        context.enter_context(patch.object(cmds.collect,'Inventory',Local))
        context.enter_context(patch.object(subprocess,'Popen',prohibit))
        context.enter_context(patch.object(socket.socket,'connect',prohibit))
        context.enter_context(patch.object(socket.socket,'bind',prohibit))
        started=time.monotonic_ns()
        try:
            script.main()
        except Probed:
            pass
        else:
            raise AssertionError('unexpected return from guarded entry point')
    enter=samples['admission']
    elapsed=samples['after_manifest']-enter
    require(0<elapsed<750_000_000,'CPU overhead exceeded startup allowance')
    return dict(scope='SYNTHETIC CPU setup and manifest only',status='PASS',mode=mode,pack=pin,
                cpu_before_s=(enter-started)/1e9,loader_s=samples.get('loader_s'),
                after_boundary_ms=elapsed/1e6,post_prepare_ms=(samples['before_manifest']-enter)/1e6,
                inputs=samples['inputs'],preflight=False,device_access=False,authorization=False,
                model_measurements=0,task_credit=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--mode',required=True,choices=('t03-stream','t03-cancel','stock-diag','q08-diag',
                                                'stock-pilot','q08-pilot'))
    a=p.parse_args()
    require(a.out.resolve().is_relative_to((BUCKET/'tools').resolve()) and not a.out.exists(),
            'isolated non-creditable test directory required')
    a.out.mkdir(mode=0o700)
    result=execute(a.out,a.mode)
    write(a.out/'summary.json',result)
    print(json.dumps(result))
