# SPDX-License-Identifier: AGPL-3.0-only
"""Anthropic Messages wire format for the HY41 adapter.

The adapter owns the HTTP envelope. Both directions use Spine's C++20 tool
normalizers. Tool validation, tokenization and generation stay in the shared
HY path. No code in this module can execute a tool.
"""
import ctypes as ct
from functools import lru_cache
import json
from pathlib import Path
import uuid

from hy41_text import strict_json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


class _Call(ct.Structure):
    _fields_ = [('id', ct.c_char_p), ('name', ct.c_char_p), ('arguments', ct.c_char_p)]


@lru_cache(maxsize=1)
def _load():
    lib = ct.CDLL(str(Path(__file__).resolve().with_name('chat_normalize.so')))
    lib.vj_chat_normalize_v1.argtypes = [ct.POINTER(_Call), ct.c_size_t, ct.c_int]
    lib.vj_chat_normalize_v1.restype = ct.c_void_p
    lib.vj_chat_free.argtypes = [ct.c_void_p]
    lib.vj_chat_free.restype = None
    return lib


def normalize(calls, to_anthropic):
    """IDs and argument bytes are passed through as data, never re-parsed as tags."""
    rows = (_Call * len(calls))()
    for i, fields in enumerate(calls):
        require(all(isinstance(x, str) and x and '\0' not in x for x in fields),
                'invalid tool ID, name or input')
        rows[i] = _Call(*(x.encode('utf-8') for x in fields))
    lib = _load()
    result = lib.vj_chat_normalize_v1(rows, len(rows), int(to_anthropic))
    require(result, 'Spine rejected the tool call cluster')
    try:
        return strict_json(ct.string_at(result))
    finally:
        lib.vj_chat_free(result)


def text_of(value):
    if isinstance(value, str):
        return value
    require(isinstance(value, list) and all(
        isinstance(b, dict) and b.get('type') == 'text' and isinstance(b.get('text'), str)
        and b.keys() <= {'type', 'text'} for b in value), 'expected text or text blocks')
    return ''.join(b['text'] for b in value)


def history(messages):
    """Preserve ordered tool groups. Reject dangling, duplicate and foreign results."""
    require(isinstance(messages, list) and messages, 'messages must be a nonempty array')
    out, seen, pending = [], set(), {}
    for message in messages:
        require(isinstance(message, dict) and message.keys() == {'role', 'content'},
                'each message needs role and content')
        role, blocks = message['role'], message['content']
        require(role in ('user', 'assistant'), 'unsupported message role')
        if isinstance(blocks, str):
            blocks = [{'type': 'text', 'text': blocks}]
        require(isinstance(blocks, list) and blocks, 'expected nonempty content blocks')
        require(not pending or role == 'user', 'tool calls require user results')
        parts, thinking, calls = [], [], []
        for b in blocks:
            require(isinstance(b, dict), 'expected a content block')
            kind = b.get('type')
            if kind == 'text':
                require(not calls and not pending, 'text must precede calls and follow results')
                parts.append(text_of([b]))
            elif kind == 'thinking' and role == 'assistant':
                require(not parts and not calls and isinstance(b.get('thinking'), str)
                        and b.keys() <= {'type', 'thinking', 'signature'} and b.get('signature', '') == '',
                        'expected local thinking before assistant content')
                thinking.append(b['thinking'])
            elif kind == 'tool_use' and role == 'assistant':
                cid, name, args = b.get('id'), b.get('name'), b.get('input')
                require(b.keys() == {'type', 'id', 'name', 'input'}
                        and isinstance(cid, str) and cid and cid not in seen
                        and isinstance(name, str) and name and isinstance(args, dict),
                        'invalid or duplicate tool_use block')
                calls.append((cid, name, encode(args)))
                seen.add(cid)
            elif kind == 'tool_result' and role == 'user':
                cid = b.get('tool_use_id')
                require(b.keys() <= {'type', 'tool_use_id', 'content', 'is_error'}
                        and isinstance(cid, str) and cid in pending and not parts
                        and type(b.get('is_error', False)) is bool, 'unmatched or invalid tool_result')
                value = text_of(b.get('content', ''))
                out.append(dict(role='tool', name=pending.pop(cid), tool_call_id=cid,
                                content=('Error: ' if b.get('is_error') else '') + value))
            else:
                raise ValueError('unsupported message content block')
        require(not pending, 'missing result for a tool call')
        if parts or thinking or calls:
            turn = dict(role=role, content=''.join(parts))
            if thinking:
                turn['reasoning_content'] = ''.join(thinking)
            if calls:
                turn['tool_calls'] = normalize(calls, False)
                pending = {cid: name for cid, name, _ in calls}
            out.append(turn)
    require(not pending, 'missing result for a tool call')
    return out


def request(data):
    """Convert supported Messages fields explicitly. Fail on unsupported sampling or caps."""
    extensions = {'reasoning_history', 'reasoning_effort', 'chat_template_kwargs', 'template_cache',
                  'prefix_cache', 'cache_session', 'tool_retries', 'drafts', 'return_token_ids'}
    common = {'model', 'messages', 'system', 'stream', 'max_tokens', 'tools', 'tool_choice',
              'thinking', 'stop_sequences', 'temperature', 'top_p', 'top_k', 'min_p', 'metadata'}
    require(data.keys() <= common | extensions, 'unsupported Messages parameter')
    require(data.get('model') in ('hy41', 'hy41-flash', 'hy4.1-flash'), 'expected the HY41 model')
    require(type(data.get('max_tokens')) is int and data['max_tokens'] > 0,
            'max_tokens is required and must be a positive integer')
    require(type(data.get('stream', False)) is bool, 'stream must be a boolean')
    for field, expected in (('temperature', 0), ('top_p', 1), ('min_p', 0)):
        value = data.get(field, expected)
        require(type(value) in (float, int) and value == expected, 'HY41 only supports greedy sampling')
    k = data.get('top_k', 0)
    require(type(k) is int and k in (0, 1), 'HY41 only supports greedy sampling')
    opts = {key: data[key] for key in extensions if key in data}
    opts.update(max_tokens=data['max_tokens'], stream=data.get('stream', False))
    if 'thinking' in data:
        val = data['thinking']
        require(isinstance(val, dict) and val.keys() == {'type'}
                and val['type'] in ('enabled', 'disabled', 'adaptive'),
                'unsupported thinking mode or budget')
        require('reasoning_effort' not in opts and 'chat_template_kwargs' not in opts,
                'do not mix thinking controls')
        opts['reasoning_effort'] = 'no_think' if val['type'] == 'disabled' else 'high'
    if 'reasoning_effort' in opts:
        require(opts['reasoning_effort'] in ('high', 'no_think'), 'unsupported reasoning effort')
    if 'chat_template_kwargs' in opts:
        kw = opts['chat_template_kwargs']
        require(isinstance(kw, dict) and kw.keys() <= {'enable_thinking', 'preserved_thinking'}
                and all(type(v) is bool for v in kw.values()) and not (
                    'reasoning_effort' in opts and 'enable_thinking' in kw),
                'unsupported or conflicting template options')
    if 'stop_sequences' in data:
        stops = data['stop_sequences']
        require(isinstance(stops, list) and len(stops) <= 16 and
                all(isinstance(s, str) and s for s in stops), 'invalid stop_sequences')
        opts['stop'] = stops
    opts['messages'] = history(data.get('messages'))
    if 'system' in data:
        system = text_of(data['system'])
        if system:
            opts['messages'].insert(0, dict(role='system', content=system))
    if 'tools' in data:
        require(isinstance(data['tools'], list), 'expected an array of tools')
        opts['tools'] = []
        for tool in data['tools']:
            require(isinstance(tool, dict) and tool.keys() <= {'type', 'name', 'description', 'input_schema'}
                    and tool.get('type', 'custom') == 'custom' and isinstance(tool.get('name'), str)
                    and isinstance(tool.get('input_schema'), dict)
                    and isinstance(tool.get('description', ''), str), 'invalid custom tool')
            fn = dict(name=tool['name'])
            if 'description' in tool:
                fn['description'] = tool['description']
            fn['parameters'] = tool['input_schema']
            opts['tools'].append(dict(type='function', function=fn))
    if 'tool_choice' in data:
        tc = data['tool_choice']
        require(isinstance(tc, dict) and tc.keys() <= {'type', 'name', 'disable_parallel_tool_use'}
                and tc.get('type') in ('auto', 'none', 'any', 'tool')
                and ('name' in tc) == (tc['type'] == 'tool')
                and type(tc.get('disable_parallel_tool_use', False)) is bool, 'invalid tool_choice')
        opts['parallel_tool_calls'] = not tc.get('disable_parallel_tool_use', False)
        opts['tool_choice'] = (dict(type='function', function={'name': tc['name']})
                               if tc['type'] == 'tool' else 'required' if tc['type'] == 'any' else tc['type'])
    return opts


def event(kind, **fields):
    payload = encode(dict(type=kind, **fields))
    return f'event: {kind}\ndata: {payload}\n\n'.encode()


class Messages:
    """One HTTP request, one encoder. No reasoning, content or IDs survive reuse."""

    def __init__(self, model):
        _load()  # A missing or incompatible library must fail before generation.
        self.model = model
        self.id = 'msg_' + uuid.uuid4().hex
        self.index = 0
        self.open = None

    def envelope(self, blocks, reason, stop, usage):
        return dict(id=self.id, type='message', role='assistant', model=self.model,
                    content=blocks, stop_reason=reason, stop_sequence=stop, usage=usage)

    def start(self):
        message = self.envelope([], None, None, dict(input_tokens=0, output_tokens=0))
        return event('message_start', message=message) + event('ping')

    def close(self):
        if self.open is None:
            return b''
        self.open = None
        self.index += 1
        return event('content_block_stop', index=self.index - 1)

    def delta(self, piece):
        if 'role' in piece:
            return self.start()
        thinking = 'reasoning_content' in piece
        kind = 'thinking' if thinking else 'text'
        text = piece['reasoning_content' if thinking else 'content']
        buf = b''
        if self.open != kind:
            buf += self.close()
            self.open = kind
            block = {'type': kind, kind: ''}
            buf += event('content_block_start', index=self.index, content_block=block)
        delta = {'type': kind + '_delta', kind: text}
        return buf + event('content_block_delta', index=self.index, delta=delta)

    def finish(self, stream, out, calls, end, stop, usage):
        """Return a Message or a single buffer containing every validated tool event."""
        tools = normalize([(c['id'], c['function']['name'], c['function']['arguments'])
                           for c in calls], True) if calls else []
        counts = dict(input_tokens=usage['prompt_tokens'], output_tokens=usage['completion_tokens'])
        reason = ('tool_use' if tools else 'stop_sequence' if stop is not None
                  else 'max_tokens' if end == 'length' else 'end_turn')
        if not stream:
            content = []
            if out['reasoning']:
                content.append(dict(type='thinking', thinking=out['reasoning'], signature=''))
            if out['content']:
                content.append(dict(type='text', text=out['content']))
            return self.envelope(content + tools, reason, stop, counts)
        buf = bytearray(self.close())
        for call in tools:
            buf += event('content_block_start', index=self.index, content_block={**call, 'input': {}})
            delta = dict(type='input_json_delta', partial_json=encode(call['input']))
            buf += event('content_block_delta', index=self.index, delta=delta)
            buf += event('content_block_stop', index=self.index)
            self.index += 1
        buf += event('message_delta', delta=dict(stop_reason=reason, stop_sequence=stop), usage=counts)
        buf += event('message_stop')
        return bytes(buf)
