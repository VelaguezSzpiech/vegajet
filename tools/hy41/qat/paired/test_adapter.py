#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Run the real private parser and adapter loop with a CPU-only pipe fixture."""
import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from email.message import Message
import io
import json
import os
import sys
import threading
from types import SimpleNamespace
import unittest

from install import BASE,PILOT,adapter,checked,roster

# Load method definitions only. No constructor, socket listener or native process.
def definitions():
    checked(BASE/"hy41_text.py","94a90d3c2d2e116fc8c1b55b82fea9e2225b0a23a16fc4d8a72a119ca819d644")
    checked(BASE/"tokenizer.json","2e3f3d22065c2be5765ce99ab2410411ae338b32ce809ea20dcdb61d00198e83")
    sys.path.insert(0,str(BASE))
    body=ast.parse(adapter())
    body.body=[n for n in body.body if isinstance(n,(ast.ClassDef,ast.FunctionDef,ast.Import,ast.ImportFrom))]
    namespace={}
    exec(compile(body,"private/hy41_serve.py","exec"),namespace)
    tok=namespace["Tokenizer"]()
    namespace.update(T=tok,STOPS=[120025,120000],NAME="hy4.1-flash",TEMPLATE_KEY="X-VJ-Template-Key")
    return namespace


class Admission(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.n=definitions()
        cls.names=roster()
        cls.cases={}
        for name in cls.names:
            folder=PILOT/name.split("-")[1]/name
            ids=list(map(int,(folder/"request").read_text().split()[2:]))
            cls.cases[name]=(dict(prompt=ids,drafts=False,return_token_ids=True,max_tokens=192,
                                  prefix_cache="off"),(folder/"wire").read_text())
        cls.sample=next(iter(cls.cases.values()))[0]

    def setUp(self):
        # Plain inputs to the pure launch predicates only. No process mutation.
        self.args=dict(stock=True,ctx=262144,prefix_ram=False,no_drafts=False,more="",
                       mod="fixture",engine="fixture/hy41_flash",port=8080)
        self.environment=dict(GPUQ_CARDS="0,1,2",GPUQ_JOB_ID="0"*32,HY41_TRACE_COMMITTED="1",
                              HY41_RESET_FAR_PADDING="1",HY41_PULSE_SOCKET="fixture")

    def make(self,env=None,args=None):
        config=SimpleNamespace(**(args or self.args))
        return self.n["Q07Admission"](self.names,config,"fixture",[120025,120000],env or self.environment)

    def test_launch_contract(self):
        for k in self.environment:
            with self.subTest(key=k),self.assertRaises(ValueError):
                self.make({k1:v for k1,v in self.environment.items() if k1!=k})
        for key in ("HY41_Q07_PRIVATE_DIR","HY41_OVERLAY_DIR","LD_PRELOAD"):
            with self.subTest(key=key),self.assertRaises(ValueError):
                self.make(dict(self.environment,**{key:"poison"}))
        for key,value in dict(stock=False,ctx=1048576,prefix_ram=True,no_drafts=True,more="--profile",
                              mod="alt",engine="alt").items():
            with self.subTest(key=key),self.assertRaises(ValueError):
                self.make(args=dict(self.args,**{key:value}))

    def test_one_of_many(self):
        policy=self.make()
        def claim(_):
            try:
                policy.claim(self.sample["prompt"],192,False," off")
                return 1
            except ValueError:
                return 0
        with ThreadPoolExecutor(4) as pool:
            self.assertEqual(sum(pool.map(claim,range(32))),1)

    def post(self,payload,path="/v1/completions"):
        h=self.n["Handler"].__new__(self.n["Handler"])
        data=payload if type(payload) is bytes else json.dumps(payload).encode()
        h.path=path
        h.headers=Message()
        h.headers["Content-Length"]=str(len(data))
        h.rfile=io.BytesIO(data)
        h.connection,w=os.pipe()
        received=[]
        h.reply=lambda code,body,**kw:received.append((code,body))
        try:
            with redirect_stdout(io.StringIO()):
                h.do_POST()
        finally:
            os.close(w)
            os.close(h.connection)
        result,=received
        return result

    def fake_pipe(self):
        n=self.n
        e=n["Engine"].__new__(n["Engine"])
        e.context=262144
        e.jobs={}
        e.waiting=0
        e.lock=threading.Lock()
        e.gone=threading.Event()
        writes=[]
        token=n["T"].encode(" true")
        self.assertEqual(len(token),1)
        def accept(wire):
            writes.append(wire)
            ident=wire.split()[1]
            for w in (["START",ident,"0","10","miss"],["TOK",ident,str(token[0]),"120025"],
                      ["END",ident,"stop","1","0","0","10"]):
                e.jobs[ident].put(w)
        e.to=SimpleNamespace(write=accept)
        n.update(E=e,Q07=self.make(),a=SimpleNamespace(**self.args))
        return writes,token

    def test_all_signed_requests(self):
        for name,(body,wire) in self.cases.items():
            with self.subTest(name=name):
                writes,token=self.fake_pipe()
                self.assertEqual(self.n["Q07"].validate("/v1/completions",body),name)
                status,resp=self.post(body)
                self.assertEqual(status,200,resp)
                self.assertEqual(resp["token_ids"],token)
                self.assertEqual(resp["choices"][0]["finish_reason"],"stop")
                self.assertNotEqual(self.post(body)[0],200)
                self.assertEqual(writes,[wire])
                self.assertFalse(self.n["E"].lock.locked())
                self.assertFalse(self.n["E"].jobs)

    def test_bad_route_body_or_explicit_id(self):
        writes,_=self.fake_pipe()
        for path in ("/v1/chat/completions","/v1/completions?x=1","/v1/messages"):
            self.assertEqual(self.post(self.sample,path)[0],400)
        for key,value in [("prompt",[1]),("prompt",[True]),("prompt",self.sample["prompt"][:-1]),
                          ("prompt","English text"),("drafts",0),("drafts",True),("return_token_ids",1),
                          ("max_tokens",192.0),("max_tokens",191),("prefix_cache","ram"),("stream",False),
                          ("stop",[120000]),("id","q07-heldout-packaging-parse")]:
            with self.subTest(key=key):
                self.assertEqual(self.post(dict(self.sample,**{key:value}))[0],400)
        for tail in (b',"max_tokens":192}',b',"k":NaN}'):
            self.assertEqual(self.post(json.dumps(self.sample).encode()[:-1]+tail)[0],400)
        self.assertEqual(writes,[])


if __name__=="__main__":
    unittest.main()
