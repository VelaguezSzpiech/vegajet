# SPDX-License-Identifier: AGPL-3.0-only
"""CPU interaction between the real Nano HTTP server and the published swarm client.
The child fixture implements READY/result, not model inference or a measured speed."""
import base64
import contextlib
import http.client
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools/m5n'))
import nano
import nano_delegate as client

ARM = '0.85:subspace:' + '7' * 64
OTHER = '1.0:nearest:' + '6' * 64


class Wire(unittest.TestCase):
    def test_native_loader_proof_required(self):
        self.assertIsNone(nano.loaded_r5d({}, False))  # an old binary may serve plain base
        self.assertEqual(nano.loaded_r5d({'nano_r5d': 'off'}, False), 'off')
        self.assertEqual(nano.loaded_r5d({'nano_r5d': ARM}, True), ARM)
        for arm, request in [(None, True), ('off', True), (ARM, False), (42, True), ('0.85:subspace:path', True)]:
            with self.subTest(arm=arm), self.assertRaises(ValueError):
                nano.loaded_r5d({'nano_r5d':arm}, request)

    def test_old_and_wrong_servers_are_not_controls(self):
        self.assertEqual(client.r5d_fields(None, {}), {})
        for expected,info in [('off', {}), (ARM, {}), (None, {'nano_r5d':ARM}), (OTHER, {'nano_r5d':ARM}), ('off', {'nano_r5d':ARM})]:
            with self.subTest(expected=expected), self.assertRaises(ValueError):
                client.r5d_fields(expected, info)
        for profile, heretic, concise in [('fast-concise',False,None), ('q8', True,None), ('q8',False,0)]:
            with self.assertRaises(ValueError): client.r5d_fields(ARM,{'nano_r5d':ARM},profile,heretic,concise)
        self.assertEqual(client.r5d_fields('off',{'nano_r5d':'off'}), {'nano_r5d':'off'})

    def test_ten_slot_http_and_delegate(self):
        specials = ['<s>', '</s>', '[INST]', '[/INST]', '[MODEL_SETTINGS]', '[/MODEL_SETTINGS]',
                    '[THINK]', '[/THINK]', '[SYSTEM_PROMPT]', '[/SYSTEM_PROMPT]']
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td); tok = tmp/'tiny.json'; engine = tmp/'protocol-fixture'
            tok.write_text(json.dumps({'config':{'default_num_special_tokens':256},
                'special_tokens':[{'token_str':s, 'rank':i} for i,s in enumerate(specials)],
                'vocab':[{'rank':i,'token_bytes':base64.b64encode(bytes([i])).decode()} for i in range(256)]}))
            engine.write_text('#!/usr/bin/env python3\nimport json,sys\n'
                + 'print("VJ_M5N_READY "+json.dumps('+repr({'positions':250880,'lanes':10,'nano_r5d':ARM,'native_profile':'q8'})+'),flush=True)\n'
                + 'for line in sys.stdin:\n q=json.loads(line); print("VJ_M5N_RESULT "+json.dumps(dict(id=q["id"],ids=[344,1],prefill_ms=1,decode_ms=1,drafted=0,accepted=0)),flush=True)\n')
            engine.chmod(0o700)
            with socket.socket() as sock:
                sock.bind(('127.0.0.1',0)); addr = sock.getsockname()
            env = dict(os.environ, VJ_NANO_R5D_OVERLAY='fixture-request', SWARM_USE_ROUTER='0', SWARM_STATE_DIR=str(tmp/'state'))
            cmd = [sys.executable,'-B',str(ROOT/'tools/m5n/nano.py'),'--port',str(addr[1]),'serve','--swarm','--independent',
                   '--profile','q8','--max-concurrent-requests','8','--ctx','250000','--model',str(tmp/'p.gguf'),'--tokenizer',str(tok),'--engine',str(engine)]
            with subprocess.Popen(cmd,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True) as server:
                try:
                    with mock.patch.object(client,'ROOT',addr), mock.patch.dict(os.environ,env):
                        for _ in range(100):
                            if server.poll() is not None: self.fail(server.stderr.read())
                            try: details=client.ready(); break
                            except RuntimeError: time.sleep(.025)
                        else: self.fail('server failed to start')
                        self.assertEqual((details['profile'],details['lanes'],details['nano_r5d']),('q8',10,ARM))
                        self.assertEqual((details['max_concurrent_requests'],details['context_length']),(8,250000))
                        for extra in ({}, {'nano_r5d':'off'}, {'nano_r5d':OTHER}, {'nano_r5d':ARM,'concise_scale':.85}):
                            with contextlib.closing(http.client.HTTPConnection(*addr,timeout=2)) as conn:
                                conn.request('POST','/v1/chat/completions',json.dumps({'messages':[{'role':'user','content':'x'}],**extra}),{'Content-Type':'application/json'})
                                response=conn.getresponse(); self.assertEqual(response.status,400,response.read())
                        output = io.StringIO()
                        with contextlib.redirect_stdout(output):
                            self.assertEqual(client.main(['--json','--r5d-arm',ARM,'x']),0)
                        result=json.loads(output.getvalue()); self.assertEqual(result['nano_r5d'],ARM)
                        self.assertEqual(result['replies'][0]['text'],'X')
                        self.assertEqual(result['replies'][0]['finish_reason'],'stop')
                finally:
                    server.terminate()
                    server.wait(timeout=5)


if __name__ == '__main__': unittest.main()
