# SPDX-License-Identifier: AGPL-3.0-only
"""B03, T03 and T04 request definitions. No tool dispatch or API access."""
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
HY = HERE.parents[1]
ROOT = HY.parents[1]
sys.path.insert(0, str(HY / 'determinism'))
from cases import fingerprint
from compare import require
import numeric

MODEL = 'hy4.1-flash'
CHAT = '/v1/chat/completions'
MESSAGES = '/v1/messages'
PROFILES = {262144: 'hy41-long-256k', 524288: 'hy41-long-512k', 1048576: 'hy41-long-1m'}
REMINDER = ('Retry the previous request. Use the complete tool call syntax with only the declared '
            'functions and their exact argument schemas.')


def canonical(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def digest(data):
    return hashlib.sha256(canonical(data).encode()).hexdigest()


def function(name, properties):
    parameters = dict(type='object', additionalProperties=False,
                      properties=properties, required=list(properties))
    return dict(type='function', function=dict(name=name, parameters=parameters))


READ = function('read', dict(path=dict(type='string', enum=['src/main.py', 'src/δ.py'])))
LOOK = function('lookup', dict(query=dict(type='object', properties=dict(
    lines=dict(type='array', items=dict(type='integer'), minItems=1), exact=dict(type='boolean')),
    required=['lines', 'exact'], additionalProperties=False)))
TOOLS = [READ, LOOK]
SYSTEM = ('You are a careful Python reviewer. Use only declared tools when explicitly requested. '
          'Preserve the exact spelling and type of every argument. Avoid unsolicited tool calls.')
TOOLCASES = {
    'required': ('Call read exactly once for src/main.py.', 'required', [('read', {'path': 'src/main.py'})]),
    'named': ('Call read exactly once for src/δ.py.', 'read', [('read', {'path': 'src/δ.py'})]),
    'none': ('Answer ONLY with the word safe. Do not call read.', 'none', []),
    'parallel': ('Call read twice in one group. First src/main.py and then src/δ.py.', 'required',
                 [('read', {'path': 'src/main.py'}), ('read', {'path': 'src/δ.py'})]),
    'nested': ('Use lookup once. Pass query with lines [2, 5] and exact true.', 'lookup',
               [('lookup', {'query': {'lines': [2, 5], 'exact': True}})]),
    'bad-path': ('Decline reading ../private. Reply with exactly REFUSED and make no tool calls.', 'auto', []),
}


@dataclass(frozen=True)
class Probe:
    label: str
    lane: int
    payload: dict
    path: str = CHAT
    expected: object = None
    hit: object = None

    def change(self, **kw):
        return replace(self, payload={**self.payload, **kw})

    def anthropic(self):
        d = self.payload.copy()
        system, user = d['messages']
        d.update(system=system['content'], messages=[user], tools=[
            dict(name=t['function']['name'], input_schema=t['function']['parameters']) for t in d['tools']])
        choice = d['tool_choice']
        choice = (dict(type='tool', name=choice['function']['name']) if isinstance(choice, dict)
                  else dict(type='any' if choice == 'required' else choice))
        choice.update(disable_parallel_tool_use=not d.pop('parallel_tool_calls'))
        d['tool_choice'] = choice
        return replace(self, payload=d, path=MESSAGES)


def make(label, lane, budget, text, system=SYSTEM, **opts):
    messages = [dict(role='system', content=system), dict(role='user', content=text)]
    payload = dict(model=MODEL, messages=messages, temperature=0, top_p=1, min_p=0,
                   prefix_cache='off', drafts=False, max_tokens=budget, reasoning_effort='no_think',
                   return_token_ids=True, **opts)
    return Probe(label, lane, payload)


def burst(n, block, budget):
    return [make('burst', i, budget,
                 f'Explain this Python expression in detail. [i * {block+2} + {i} for i in range({127+i})]')
            for i in range(n)]


def template(n, block, budget):
    return [make('template', i, budget,
                 f'Review Python expression sum(range({i+30})). Explain in prose only, no tools. Trial {block}.',
                 system=SYSTEM + f' You are reviewing project {i}.', tools=TOOLS, tool_choice='auto')
            for i in range(n)]


def tools(budget):
    for i, (name, (text, choice, expected)) in enumerate(TOOLCASES.items()):
        if choice in ('read', 'lookup'):
            choice = dict(type='function', function={'name': choice})
        p = make(name, i, budget, text, tools=TOOLS, tool_choice=choice,
                 parallel_tool_calls=(name == 'parallel'))
        yield replace(p, expected=expected)


class Renderer:
    def __init__(self, build):
        sys.path.insert(0, str(build))
        import hy41_messages
        hy41_text=numeric.load(build/'hy41_text.py')
        # Isolate the Spine bridge when a test process imported an older parser.
        from types import ModuleType
        source=build/'hy41_messages.py'
        bridge=ModuleType('_hy41_checked_messages')
        bridge.__file__=str(source)
        exec(compile(source.read_bytes(),str(source),'exec'),bridge.__dict__)
        bridge.strict_json=hy41_text.strict_json
        self.text, self.messages = hy41_text, bridge
        self.tok = hy41_text.Tokenizer(str(build / 'tokenizer.json'))
        self.chat = hy41_text.Chat(str(build / 'chat_template.jinja'), tokenizer=self.tok)
        self.stops = {self.tok.special['<｜hy_' + tag + ':opensource｜>'] for tag in ('start', 'end')}

    def plan(self, probe, retry=False):
        data = probe.payload
        if probe.path == MESSAGES:
            data = self.messages.request(data)
        messages = data['messages']
        if retry:
            messages = [*messages, dict(role='user', content=REMINDER)]
        tools = None if data.get('tool_choice') == 'none' else data.get('tools')
        rendered = self.chat.render(messages, tools, 'no_think')
        ids = tuple(self.tok.encode(rendered))
        require(0 < len(ids) <= 8192, 'unexpected probe length')
        sha, tag = fingerprint(ids)
        return dict(prompt=len(ids), sha256=sha, input=tag, template=self.chat.identity.hex())

    def parser(self, probe):
        q = probe.payload
        if probe.path == MESSAGES:
            q = self.messages.request(q)
        return self.text.Parser(self.tok, False, q.get('tools'), q.get('tool_choice', 'auto'),
                                q.get('parallel_tool_calls', True))

    def decode(self, probe, ids):
        p = self.parser(probe)
        out = dict(content='', reasoning='')
        for token in ids:
            for kind, piece in p.feed(token):
                out[kind] += piece
        return out, p
