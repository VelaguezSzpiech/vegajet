#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Replay genuine reader inputs with positive and negative oracle controls."""
import copy
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import measure_deep as md

def main():
    root=md.ROOT
    pin='0bce1171b63ce2ac4fe5dde56b0a45199650e2bd5be3ceab15af8814e263abcf'
    pack=root/md.ms.crosscheck.INVENTORIES[pin]
    names=('hy41_text.py','chat_template.jinja','tokenizer.json','arm.txt')
    report=dict(pack=pin,input_hashes={str(md.BUILD/n):md.sha(pack/'build/engines/hy41'/n)
                                       for n in names})
    reader,text=md.pinned_reader(report)
    count=0
    def reject(f,*args):
        nonlocal count
        try:f(*args)
        except (ValueError,TypeError,KeyError):
            count+=1
            return
        raise AssertionError('bad depth input accepted')
    for n in names:
        changed=copy.deepcopy(report)
        changed['input_hashes'][str(md.BUILD/n)]='f'*64
        reject(md.pinned_reader,changed)
    reject(md.pinned_reader,dict(report,pack='f'*64))
    tok=text.Tokenizer()
    chat=text.Chat(tokenizer=tok)
    with tempfile.TemporaryDirectory(dir=root) as td:
        for stage in ('depth','coding','dependency','last','ledger'):
            speed=stage=='coding'
            opts=SimpleNamespace(stage=stage,ctx=262144,seed=1229,share=0,slot=0,slots=1,
                        drafts=True,length=8192 if speed else None,budget=512 if speed else None)
            f=reader.inputs.make(opts,tok,chat)
            raw=dict(report,fixture=f.meta,context=262144)
            _,a,g,_=md.remake(raw)
            assert md.same(f.meta,g.meta) and f.case.prompt==g.case.prompt
            if stage in ('depth','ledger','dependency'):
                if stage=='dependency':
                    wire=reader.grade.canonical(g.answers.reference).decode()
                else:wire='\n'.join(g.answers)
                score=lambda s,end:reader.score(a,g,s,end,Path(td))['solved']
                assert score(wire,'stop') and not score(wire,'length')
                assert not score(wire+' more','stop')
            for k,v in (('stage','invalid'),('slots',7),('seed',999),('slot',-1)):
                reject(md.remake,dict(raw,fixture=dict(f.meta,**{k:v})))
            print(stage,f.meta['prompt'],f.meta['budget'],f.meta['sha256'])
    for ctx in (262144,524288,1048576):
        class Fake:
            def __init__(self):
                self.rows=iter(md.overflow(ctx))
                self.log=SimpleNamespace(read_text=lambda:'')
            def request(self,path,body,status):
                row=next(self.rows)
                assert path=='/v1/completions' and status==400 and len(body['prompt'])==row['prompt']
                assert body['max_tokens']==row['budget']
                return row['response']
        assert md.same(reader.rejected(Fake(),ctx),list(md.overflow(ctx)))
    print('PASS CPU sealed generator replay, 12 overflow controls,',count,
          'negative fixtures. No hardware observation.')

if __name__=='__main__':main()
