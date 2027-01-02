# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only control-flow tests. Mock all queue, child-process and socket calls."""
from contextlib import ExitStack, redirect_stdout, redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
import signal
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import canary as c


def health():
    return dict(status='ok', model='hy4.1-flash', context=262144, active_slots=1,
                weights='stock', waiting=0, temperature=[52,62,107,0,time.monotonic_ns()])


def trace(case,index,reset,change):
    name = f'ask-{index}'
    n = len(case.prompt)
    lines = [f"HY41V2 BEGIN case={name} input={case.identity()['input']} prompt={n} "
             f"context=262144 budget={case.budget} kv=8 drafts=0 reused=0 "
             f"source=miss cache=off reset={int(reset)} detail=0"]
    for row in range(-int(n>=512),case.budget):
        kind = 'READER' if row < 0 else 'ROW'
        nonwinner = '3f800001' if row == 0 and change else '3f800000'
        lines.append(f'HY41V2 {kind} case={name} at={n+max(0,row)} id=42 '
                     f'r0=40000000:42 r1={nonwinner}:40322 r2=3f800000:80577')
    lines.append(f'HY41V2 END case={name} count={case.budget} reason=length offered=0 taken=0')
    return '\n'.join(lines)+'\n'


def response(case):
    n = len(case.prompt)
    count = case.budget
    return dict(token_ids=[42]*count,choices=[dict(finish_reason='length')],
                usage=dict(prompt_tokens=n,completion_tokens=count,total_tokens=n+count,
                           prompt_tokens_details=dict(cached_tokens=0)),
                timings=dict(prefix_source='miss', reused_tokens=0, rounds=count-1,
                             drafts_offered=0, drafts_taken=0))


class Child:
    def __init__(self,test,cmd,stdout,**other):
        self.test = test
        self.log = Path(stdout.name)
        self.returncode = None
        test.assertEqual(cmd, c.command(test.args,32123))
        test.assertEqual(cmd[1:3], ['serve','hy41'])
        test.assertIn('--stock',cmd)
        test.assertEqual('--reset-far-padding' in cmd,test.args.reset_far_padding)
        self.write('ready on http://127.0.0.1:32123, context 262144, stock weights\n')

    def write(self,text):
        with self.log.open('a') as f:
            f.write(text)

    def poll(self):
        return self.returncode

    def send_signal(self,sig):
        self.test.assertEqual(sig,signal.SIGINT)
        self.test.drains += 1
        if self.test.inject == 'fault':
            self.write('completion failed GPU 2\n')
        if self.test.inject == 'traffic':
            self.write(trace(self.test.cases[0],32,False,False))
        self.write('engine ended with 0\n')
        if self.test.inject != 'missing_peaks':
            self.write('peak HBM, junction, VrMem1 raw [54, 72, 111]\n')
        self.returncode = 75 if self.test.inject == 'guard' else 0

    def wait(self):
        self.test.assertIsNotNone(self.returncode)
        return self.returncode


class Canary(unittest.TestCase):
    def execute(self,section='tiny',reset=False,inject=None):
        self.inject = inject
        self.drains = 0
        self.index = 0
        self.handlers = {}
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            home = root/'home'
            build = home/'build/engines/hy41'
            build.mkdir(parents=True)
            for name in ('diagnostic','runtime.sha256','hy41_flash'):
                (build/name).write_text('1\n')
            out = root/'builds/hy41/report'
            self.args = SimpleNamespace(model=root/'model', out=out, port=0, section=section,
                                        trace_committed=1, timeout=30, reset_far_padding=reset)
            self.cases = list(c.requests(section))
            stack.enter_context(patch.dict(os.environ,DEV_BULK=str(root),VEGAJET_HOME=str(home),
                                           GPUQ_JOB_ID='test', GPUQ_CARDS='0,1,2'))
            stack.enter_context(patch.object(c.subprocess,'run',return_value=SimpleNamespace(returncode=0)))
            stack.enter_context(patch.object(c.subprocess,'Popen',side_effect=self.start))
            stack.enter_context(patch.object(c.signal,'signal',side_effect=self.handlers.__setitem__))
            stack.enter_context(patch.object(c.signal,'alarm'))
            stack.enter_context(patch.object(c.os,'umask'))
            stack.enter_context(patch.object(c,'choose_port',return_value=32123))
            stack.enter_context(patch.object(c,'http_json',side_effect=self.http))
            stack.enter_context(redirect_stdout(StringIO()))
            err = stack.enter_context(redirect_stderr(StringIO()))
            code = c.run(self.args)
            if inject == 'fault':
                self.assertIn('completion failed GPU 2',err.getvalue())
            self.assertEqual(self.drains,1)
            report = json.loads((out/'result.json').read_text())
            self.assertEqual(code,report['exit'])
            return code,report

    def start(self,*args,**kwargs):
        self.child = Child(self,*args,**kwargs)
        return self.child

    def http(self,port,path,payload=None):
        self.assertEqual(port,32123)
        if path == '/health':
            h = health()
            if self.inject == 'trip':
                h['temperature'][2] = 126
            return h
        self.assertEqual(path,'/v1/completions')
        if self.inject == 'cancel':
            self.handlers[signal.SIGTERM](signal.SIGTERM,None)
        if self.inject == 'timeout':
            self.handlers[signal.SIGALRM](signal.SIGALRM,None)
        case = self.cases[self.index]
        self.assertEqual(payload,case.request())
        self.assertFalse(payload['drafts'])
        self.assertEqual(payload['prefix_cache'],'off')
        self.child.write(trace(case,self.index,self.args.reset_far_padding,
                               self.inject=='drift' and self.index==1))
        self.index += 1
        reply = response(case)
        if self.inject == 'ids':
            reply['token_ids'][0] = 43
        if self.inject == 'cached':
            reply['usage']['prompt_tokens_details']['cached_tokens'] = 1
        return reply

    def test_sections(self):
        for name,expected in [('tiny',[128]),('2633',[2633]*2),('3497',[3497]*2),
                              ('pair',[2633]*2+[3497]*2),('reverse',[3497]*2+[2633]*2)]:
            with self.subTest(section=name):
                code,report = self.execute(name,reset=(name=='reverse'))
                self.assertEqual(code,0,report.get('error'))
                samples = report['samples']
                self.assertEqual([s['prompt'] for s in samples],expected)
                self.assertEqual([s['cold_process'] for s in samples],[True]+[False]*(len(expected)-1))
                self.assertEqual(len(report['pairs']),len(expected)//2)
                self.assertEqual(report['verdict'],'TINY_ONLY' if name=='tiny' else 'OBSERVED_MATCH')
                self.assertEqual(samples[0]['budget'],1 if name=='tiny' else 12)

    def test_drift(self):
        code,report = self.execute('pair',inject='drift')
        self.assertEqual((code,report['verdict']),(1,'HOLD_DRIFT'))
        self.assertTrue(report['pairs'][0]['ids_equal'])
        self.assertFalse(report['pairs'][0]['bits_equal'])

    def test_abort(self):
        for scenario,expected in [('ids',1),('cached',1),('trip',1),('guard',75),
                                  ('missing_peaks',1),('fault',1),('traffic',1),('cancel',75),('timeout',124)]:
            with self.subTest(error=scenario):
                code,report = self.execute(inject=scenario)
                self.assertEqual((code,report['verdict']),(expected,'FAILED'))
                if scenario in ('trip','cancel','timeout'):
                    self.assertEqual(self.index,0)

    def test_guard_contract(self):
        for k,bad in enumerate((72,90,126,2,time.monotonic_ns()-800_000_000)):
            h = health()
            h['temperature'][k] = bad
            with self.assertRaises(ValueError):
                c.validate_health(h)
        h = health()
        h['temperature'][3] = 1
        self.assertFalse(c.validate_health(h))
        for bad in ('', 'engine ended with 0\npeak HBM, junction, VrMem1 raw [54, 79, 126]\n',
                    'engine ended with 143\npeak HBM, junction, VrMem1 raw [54, 70, 111]\n'):
            with self.assertRaises(ValueError):
                c.read_peaks(bad)

    def test_no_reservation(self):
        with (patch.dict(os.environ,clear=True),patch.object(c.subprocess,'run') as check,
              patch.object(c.subprocess,'Popen') as launch,redirect_stderr(StringIO())):
            self.assertEqual(c.run(None),75)
            check.assert_not_called()
            launch.assert_not_called()


if __name__ == '__main__':
    unittest.main()
