"""Whole-server check. Run by the admitted worker, or with the CPU stand-in."""
import json
from pathlib import Path
import struct
import sys
import urllib.request


def run(port, golden):
    url = f'http://127.0.0.1:{port}/v1/completions'
    tokens = list(struct.unpack('<2113I', (golden / 'long.i32').read_bytes()[:2113*4]))

    def ask(tag, prompt, source, drafts=True, session='alpha', policy='ram'):
        body = dict(prompt=prompt, max_tokens=24, return_token_ids=True, drafts=drafts,
                    prefix_cache=policy, cache_session=session)
        req = urllib.request.Request(url, json.dumps(body).encode(), {'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=100) as response:
            result = json.load(response)
        t = result['timings']
        print('PREFIX_CASE', tag, json.dumps(t), flush=True)
        if t['prefix_source'] != source or not result['token_ids'] or t['first_token_ms'] < 0:
            raise ValueError(f'{tag}: wrong source or missing result')
        if source == 'miss' and t['reused_tokens']:
            raise ValueError('unexpected cross-session reuse')
        return result['token_ids']

    fresh = ask('fresh', tokens, 'miss')
    live = ask('same', tokens, 'live', False)
    branch = tokens[:-1] + [(tokens[-1] + 1) % 50000, 13]
    changed = ask('branch', branch, 'live')
    ask('append', branch + changed[:4] + [10], 'live')
    ask('rewind', tokens[:2050], 'live')
    ask('isolate', tokens[:31], 'miss', session='beta')
    restored = ask('ram', tokens, 'ram', False)
    ask('disable', tokens[:30], 'miss', policy='off')
    alt = ask('ram-branch', branch, 'ram', False)
    cold = ask('uncached', tokens, 'miss', False, policy='off')
    if live != restored or changed != alt or fresh != cold or fresh != restored:
        raise ValueError('different generated token sequence')
    print('PASS prefix raw, drafts, fresh, live, RAM, branch, rewind, isolation and cache off')


if __name__ == '__main__':
    run(int(sys.argv[1]), Path(sys.argv[2]))
