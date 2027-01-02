#!/usr/bin/env python3
"""Prepare an exact, offline-tokenized coding prompt; no character/token fallback or GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', required=True, type=Path)
    ap.add_argument('--tokenizer', required=True, type=Path)
    ap.add_argument('--target', type=int, default=65536)
    ap.add_argument('--context', type=int, default=73728)
    ap.add_argument('--outdir', required=True, type=Path)
    ap.add_argument('files', nargs='+', type=Path)
    a = ap.parse_args()
    if a.target <= 0 or a.context <= a.target + 3072 + 8:
        ap.error('context must leave room for three 1024-token replies and framing')
    sys.path[:0] = [str(a.source), str(a.source / 'tools')]
    import strata_tokenizer as ST
    from serve.frontend import ChatTemplate
    tok_cfg = json.loads((a.tokenizer / 'tokenizer.json').read_text())
    vocab = json.loads((a.tokenizer / 'vocab.json').read_text())
    tokens = [None] * len(vocab)
    for t, i in vocab.items(): tokens[i] = t
    tok = ST.Tokenizer(tokens, (a.tokenizer / 'merges.txt').read_text().split('\n'),
                       json.loads((a.tokenizer / 'token_type.json').read_text()),
                       tok_cfg['pre'], tok_cfg.get('special_ids'))
    template = ChatTemplate(a.tokenizer / 'chat_template.jinja')
    if len({p.resolve() for p in a.files}) != len(a.files):
        ap.error('source files must be unique')
    corpus = '\n\n'.join(f'===== {p.name} =====\n' + p.read_text() for p in a.files)
    if any(tag in corpus for tag in ('<|', '<think>', '</think>')):
        ap.error('code contains control-looking literals; choose other unique code files')
    prefix = ('Review the following GPU inference source code for correctness and performance. '
              'Identify one concrete issue, explain why it matters, and propose a bounded fix.\n\n')
    kwargs = {'enable_thinking': False}

    def render(n):
        content = prefix + corpus[:n]
        text = template.render([{'role': 'user', 'content': content}], tools=None,
                               add_generation_prompt=True, **kwargs)
        return content, text, tok.encode(text, parse_special=True)

    if len(render(len(corpus))[2]) < a.target:
        ap.error('unique source corpus is too short')
    lo, hi = 0, len(corpus)
    while lo < hi:
        mid = (lo + hi) // 2
        count = len(render(mid)[2])
        if count < a.target: lo = mid + 1
        else: hi = mid
    match = None
    # BPE length is not strictly monotonic at every byte boundary. Check the local neighborhood.
    for n in range(max(0, lo - 128), min(len(corpus), lo + 128) + 1):
        content, rendered, ids = render(n)
        if len(ids) == a.target:
            match = (n, content, rendered, ids)
            break
    if match is None:
        ap.error('no exact prefix found; refusing an approximate prompt')
    n, content, rendered, ids = match
    assert tok.decode(ids) == rendered
    a.outdir.mkdir(parents=True, exist_ok=True)
    base = a.outdir / f'depth-{a.target}'
    base.with_suffix('.txt').write_text(content)
    (a.outdir / f'depth-{a.target}.ids.json').write_text(json.dumps(ids))
    (a.outdir / f'depth-{a.target}.rendered.txt').write_text(rendered)
    manifest = {'target_prompt_tokens': a.target, 'observed_prompt_tokens': len(ids),
                'context': a.context, 'source_prefix_characters': n,
                'request': {'reasoning_effort': 'none', 'chat_template_kwargs': kwargs},
                'template_kwargs': kwargs, 'add_generation_prompt': True,
                'prompt_sha256': sha(base.with_suffix('.txt')),
                'rendered_sha256': hashlib.sha256(rendered.encode()).hexdigest(),
                'files': [{'path': str(p.resolve()), 'sha256': sha(p)} for p in a.files],
                'tokenizer': {p.name: sha(p) for p in sorted(a.tokenizer.iterdir()) if p.is_file()},
                'source': str(a.source.resolve()), 'roundtrip': True,
                'note': 'Exact first-turn template token count; server usage must independently confirm it. Follow-up depth grows.'}
    (a.outdir / f'depth-{a.target}.manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps({'prompt': str(base.with_suffix('.txt')), 'tokens': len(ids), 'sha256': manifest['prompt_sha256']}))


if __name__ == '__main__':
    main()
