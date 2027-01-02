"""The recorded real Pi system prompt and one document shared across concurrent readers."""
from pathlib import Path
import array, json, os, sys, re, functools
b=Path(__file__).resolve().parents[1]
w=b/'wave-3';fi=b/'pi-fixture'
meta=json.loads((fi/'manifest.json').read_text())
system=meta['system']
project=b/'pi-capture/project'
assert str(project) in system['content']
def messages(text):
    return [system,dict(role="user",content=text)]
def topic(i):
    return ['a telephone exchange during a blackout','a gardener protecting a rare orchard from an early frost','a bicycle courier delivering a lost letter to a distant village','a shoemaker opening a workshop on a canal boat'][i]
def essay(i):
    return 'Write a 750 word original short story in English about '+topic(i)+'. Open with an unexpected incident and follow two people with different priorities across a single day. Include a vivid conversation and a satisfying ending. Give the story directly, without analysis or a preamble.'
def follow(i):
    return 'Write a second, unrelated 750 word original short story in English about '+['two sisters restoring the family bakery','a young engineer maintaining an island lighthouse','a village welcoming new neighbors','a kite maker preparing for the summer festival'][i]+'. Open with an unexpected incident and follow two people with different priorities across a single day. Include a vivid conversation and a satisfying ending. Give the story directly, without analysis or a preamble.'
def recall(n,i):
    return (fi/f'{n}.{i+1}.txt').read_text()
def codes(n,i):
    return [x['code'] for x in meta['checkpoints'][str(n)]['lanes'][str(i+1)]['facts']]
@functools.lru_cache(maxsize=3)
def doc(n):
    return (fi/f'{n}.txt').read_text()
def ids(path):
    return list(array.array('i',path.read_bytes()))
if __name__=='__main__':
    sys.path.insert(0,str(b/'integration/tools/m5n'))
    from nano import Tekken,TOKENIZER,encode
    tok=Tekken(TOKENIZER); template=json.loads((b/'pi-capture/prompt.json').read_text())
    assert template['messages'][0]==system and template['reasoning_effort']=='low'
    original=tok.encode
    for n,c in [(1047552,2),(249984,4),(524288,1)]:
        raw=ids(fi/f'{n}.ids')
        a=doc(n)
        assert len(raw)==n and a.endswith('\n')
        p=encode(tok,messages(a+recall(n,0)),'low')
        assert raw+ids(fi/f'{n}.1.ids')==p,(n,len(raw),len(p))
        tokens=original(a)
        assert raw[-len(tokens):]==tokens
        for i in range(c):
            assert ids(fi/f'{n}.{i+1}.ids')==original(recall(n,i))+[tok.special['[/INST]']]
            assert essay(i)[0].isalpha()
            assert len(original(essay(i)))+len(original(follow(i)))+2*256+8 <1024
        print(n,c,'Pi envelope and private fact prompts match. Two 256-token turns fit.',flush=True)
        if n==524288:
            # Stay within one 512K slot while retaining the late fact.
            assert all(x['offset']<n-2048 for x in meta['checkpoints'][str(n)]['lanes']['1']['facts'])
            tail=ids(fi/f'{n}.1.ids')
            top=524288-128-len(tail)
            # This long paragraph need not contain a standalone newline.
            # Add one on a round-tripping word boundary and keep the old root.
            j=top-1
            while j>n-1024 and not tok.decode([raw[j-1]]).isascii(): j-=1
            prefix=tok.decode(tokens[:j-n]).rstrip()+"\n"
            full=encode(tok,messages(prefix+recall(n,0)),'low')
            assert full[:249984]==ids(fi/'249984.ids')
            assert full[-len(tail):]==tail and 523264<=len(full)<=n-8
            (w/'growth.txt').write_text(prefix)
            print('Growth prompt',len(full),'tokens,',n-len(full),'reserved. Facts',codes(n,0))
