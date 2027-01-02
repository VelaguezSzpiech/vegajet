# SPDX-License-Identifier: AGPL-3.0-only
"""Private English pilot. Only read local, pinned source docs; never execute them."""
import ast
import hashlib
import json
from pathlib import Path
import sys

# One upstream repository per split. No campaign sessions or generated answers.
SOURCES = {
    'train': ('jinja2/filters.py', '8e4c3c3f6619f2e107e0bf019e73e11513aa38f6a2ae2721e8552b2033e4723a', {
        'do_replace': 'Write two template tests showing the effect of a replacement limit.',
        'do_unique': 'Explain which duplicate survives. Give a short example with mixed case names.',
        'do_default': 'Show how to distinguish a missing setting from an intentionally empty string.',
        'do_filesizeformat': 'Write a concise user guide comparing decimal and binary units for a file browser.'}),
    'eval': ('click/core.py', '8faa045ad1a01a76bc25aac3e96c615e6367c4b9df463c178256c173ef23afb5', {
        'ParameterSource': 'Describe how a command can explain where its configuration came from.',
        'Context': 'Sketch a small command group that passes shared state to a subcommand.'}),
    'heldout': ('packaging/version.py', '5e34412cd2b5ed430380b78ff141e7ab0898dd37528b4df1150511b5e736d750', {
        'parse': 'Implement a version parser that reports bad inputs without skipping subsequent rows.',
        'Version': 'Explain why sorting release tags as strings can fail. Include a regression test.'}),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def build(packages, docs, tokenizer, out):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from hy41_text import Tokenizer, Chat
    tok_id = sha(tokenizer.read_bytes())
    if tok_id != '2e3f3d22065c2be5765ce99ab2410411ae338b32ce809ea20dcdb61d00198e83':
        raise ValueError('tokenizer drift')
    tok = Tokenizer(tokenizer)
    chat = Chat(tokenizer=tok)
    stops = [tok.special[f'<｜hy_{word}:opensource｜>'] for word in ('end','start')]
    out.mkdir(mode=0o700)
    manifest = {}
    for split,(source,pin,tasks) in SOURCES.items():
        data = (packages/source).read_bytes()
        if sha(data) != pin:
            raise ValueError('source drift: '+source)
        project = source.split('/')[0]
        dest = out/split
        dest.mkdir(mode=0o700)
        (dest/'copyright').write_bytes((docs/('python3-'+project)/'copyright').read_bytes())
        nodes = {getattr(n,'name',None):n for n in ast.parse(data).body}
        for symbol,task in tasks.items():
            doc = ast.get_docstring(nodes[symbol]).split('\n\n:param')[0][:1150]
            text = f'{project} documentation for {symbol}:\n{doc}\n\n{task} Answer in English.'
            name = f'q07-{split}-{project}-{symbol.lower().replace("_","-")}'
            case = dest/name
            case.mkdir(mode=0o700)
            (case/'turn.txt').write_text(text)
            ids = tok.encode(chat.render([{'role':'user','content':text}]))
            if not 0 < len(ids) < 512 or not all(0 <= t < 120832 for t in ids):
                raise ValueError(name)
            request = f'{name} 192 '+ ' '.join(map(str,ids))+'\n'
            manifest[name] = dict(split=split,repository=project,source=pin,language='en',
                                  tokenizer=tok_id,template=chat.identity.hex(),stop=stops,
                                  turn=sha(text.encode()),request=sha(request.encode()))
            # Never enqueue held-out material or send it to the training exporter.
            if split != 'heldout':
                (case/'request').write_text(request)
                (case/'wire').write_text(f'GEN {name} 192 0 {stops[0]},{stops[1]} {len(ids)} '
                                         +' '.join(map(str,ids))+' off\n')
            print(name,len(ids))
    for key in ('turn','request'):
        if len({r[key] for r in manifest.values()}) != len(manifest):
            raise ValueError('duplicate '+key)
    path = out/'corpus.json'
    path.write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n')
    print(sha(path.read_bytes()),path)


if __name__ == '__main__':
    build(*map(Path,sys.argv[1:]))
