# SPDX-License-Identifier: AGPL-3.0-only
"""Original coding conversations rendered locally. Never persist text or session keys."""
import copy
from dataclasses import dataclass
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import secrets
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cases import module, fingerprint
from compare import require


FORWARD = dict(A0=0,B0=1024,A1=1280,B1=1280,A2=2560,rewind=1280,edit=2560,
               branch=1024,isolated=0)
REVERSE = dict(edit=0,rewind=1024,A2=1280,B1=1024,A1=1280,B0=1024,A0=1280,
               isolated=0,branch=1024)
SECTIONS = dict(probe=('off','multi'),off=('off',),multi=('multi',),forced=('forced',),
                paired=('off','multi'),all=('off','multi','forced'))


@dataclass
class Turn:
    tag: str
    mode: str
    q: dict
    ids: tuple
    expect: int
    shared: int
    stops: tuple
    parser: object

    def identity(self):
        sha,tag = fingerprint(self.ids)
        return dict(label=self.mode+'-'+self.tag,mode=self.mode,tag=self.tag,prompt=len(self.ids),
                    budget=8,sha256=sha,input=tag,cache=self.q['prefix_cache'],drafts=self.q['drafts'],
                    expected_reuse=self.expect,shared=self.shared)


def prepare(project,build,section,drafts=False,reverse=False):
    g=project/'spg/src'
    client=module(g/'tests/hy41_sprint/session_client.py')
    adapter=module(build/'hy41_text.py')
    tokenizer=adapter.Tokenizer()
    template=adapter.Chat(tokenizer=tokenizer)
    policy=module(build/'hy41_g_policy.py')
    start=Path.cwd()
    try:
        os.chdir(g)
        streams=[]
        for tag in ('A','B'):
            path,=(project/'sprint-1227b/sessions').glob(f'*-{tag}.jsonl')
            streams.append(client.turns(path))
    finally:
        os.chdir(start)
    a,b=streams
    edit=copy.deepcopy(a[2])
    edit[-1]['content']='edited: '+edit[-1]['content']
    data=dict(A0=a[0],B0=b[0],A1=a[1],B1=b[1],A2=a[2],rewind=a[0],edit=edit,
              branch=a[2],isolated=a[2])
    stops=tuple(tokenizer.special[t] for t in ('<｜hy_end:opensource｜>','<｜hy_start:opensource｜>'))
    rendered={k:template.render(m,client.TOOLS,'high') for k,m in data.items()}
    inputs={k:tuple(tokenizer.encode(text)) for k,text in rendered.items()}
    digests={k:fingerprint(ids)[0] for k,ids in inputs.items()}
    digest=hashlib.sha256(json.dumps(digests,sort_keys=True).encode()).hexdigest()
    require(digest=='ba82192ef8d065fc26c9f323ca1ee8cc5245d329df16fb8e9c7bfbfff5dcc7e7',
            'pinned G token IDs differ')
    caps={name:secrets.token_hex(32) for name in ('A','B','branch','isolated','group')}
    order=REVERSE if reverse else FORWARD
    result=[]
    for mode in SECTIONS[section]:
        for tag,expected in order.items():
            if section=='probe' and tag not in ('A0','B0'):
                continue
            q=dict(messages=data[tag],tools=client.TOOLS,max_tokens=8,return_token_ids=True,
                   prefix_cache='off' if mode=='off' else 'multi',drafts=drafts,reasoning_effort='high')
            shared=0
            if mode!='off':
                which=tag if tag in ('branch','isolated') else 'B' if tag.startswith('B') else 'A'
                q['cache_session']=caps[which] if mode=='multi' else secrets.token_hex(32)
                if mode=='multi' and tag!='isolated':
                    q['cache_group']=caps['group']
                    shared=1059
                wire=policy.policy(q,inputs[tag],tokenizer,template,client.TOOLS,'high')
                require(int(wire.split(':')[-2])==shared,'G sharing policy changed')
            parser=partial(adapter.Parser,tokenizer,rendered[tag].endswith('<think:opensource>'),
                           client.TOOLS,'auto',True)
            result.append(Turn(tag,mode,q,inputs[tag],expected if mode=='multi' else 0,shared,stops,parser))
    return result
