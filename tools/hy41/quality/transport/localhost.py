# SPDX-License-Identifier: AGPL-3.0-only
"""Warm-only paired.Client for trusted, independently identified HY41 endpoints."""
import hashlib
import http.client
import json
from pathlib import Path
import socket
import threading
import time

from hy41_text import Chat, Parser, Tokenizer, strict_json

MODEL = 'hy4.1-flash'
HERE = Path(__file__).resolve().parents[2]


def remaining(deadline):
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError
    return left


def exchange(port, path, deadline, body=None):
    # No DNS names, environment proxies, redirects, reconnects or retries.
    data = None if body is None else json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=remaining(deadline))
    alarm = None
    try:
        conn.connect()
        sock = conn.sock

        def expire():
            # A socket timeout alone restarts on every partial read.
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

        alarm = threading.Timer(remaining(deadline), expire)
        alarm.start()
        conn.request('GET' if data is None else 'POST', path, data,
                     {'Content-Type': 'application/json', 'Connection': 'close'})
        with conn.getresponse() as response:
            if response.length is None or response.length > 8 << 20:
                raise OSError('unexpected HTTP framing')
            obj = strict_json(response.read().decode('utf-8'))
            if response.status != 200:
                if (response.status == 502 and isinstance(obj, dict)
                        and isinstance(obj.get('error'), dict)
                        and obj['error'].get('type') == 'invalid_tool_output'):
                    raise ValueError('invalid tool output')
                raise OSError(f'HTTP {response.status}')
            if not isinstance(obj, dict):
                raise ValueError('expected JSON object')
            return obj
    except http.client.HTTPException as exc:
        raise OSError('incomplete HTTP exchange') from exc
    finally:
        if alarm:
            alarm.cancel()
        conn.close()
        remaining(deadline)


class Client:
    def __init__(self, tokenizer, stock, overlay=None):
        """Bindings are (port, externally verified identity), not experiment pins."""
        self.endpoints = {}
        for enabled, binding in ((False, stock), (True, overlay)):
            if binding is None and enabled:
                continue
            port, identity = binding
            if type(port) is not int or not 1 <= port <= 65535 or (enabled and port == stock[0]):
                raise ValueError('expected distinct loopback ports')
            hashes = dict(identity)
            if ((hashes['overlay'] is not None) != enabled or
                    hashes['tokenizer'] != hashlib.sha256(Path(tokenizer).read_bytes()).hexdigest() or
                    hashes['template'] != hashlib.sha256((HERE/'chat_template.jinja').read_bytes()).hexdigest()):
                raise ValueError('endpoint identity mismatch')
            self.endpoints[enabled] = port, hashes
        self.tok = Tokenizer(tokenizer)
        self.chat = Chat(tokenizer=self.tok)

    def identity(self, *, overlay):
        if overlay not in self.endpoints:
            raise ValueError('no binding for this arm')
        return self.endpoints[overlay][1].copy()

    def begin(self, *, cold, overlay, deadline):
        if cold:
            raise RuntimeError('HTTP cannot cold-start or attest a reset')
        port, _ = self.endpoints[overlay]
        health = exchange(port, '/health', deadline)
        if (health.get('model') != MODEL or health.get('status') != 'ok' or
                health.get('weights') != ('uncensored' if overlay else 'stock') or
                type(health.get('context')) is not int or health['context'] < 262144):
            raise RuntimeError('wrong endpoint or insufficient context')
        return Session(port, self.tok, self.chat, deadline)


class Session:
    def __init__(self, port, tok, chat, deadline):
        self.port, self.tok, self.chat, self.deadline = port, tok, chat, deadline

    def complete(self, request, ids, deadline):
        deadline = min(self.deadline, deadline)
        remaining(deadline)
        effort, budget = request['reasoning_effort'], request['max_tokens']
        if (effort not in ('high', 'no_think') or request['temperature'] != 0 or
                request['prefix_cache'] != 'off' or request['drafts'] is not True or
                type(budget) is not int or not 1 <= budget <= 4096 or not ids or
                any(type(t) is not int for t in ids) or len(ids) + budget > 262144):
            raise ValueError('unexpected quality settings')
        messages, tools = request['messages'], request['tools']
        preserve = any('reasoning_content' in m for m in messages if m['role'] == 'assistant')
        text = self.chat.render(messages, tools, effort, preserved_thinking=preserve)
        if self.tok.encode(text) != ids:
            raise ValueError('prompt ID mismatch')
        body = dict(model=MODEL, stream=False, n=1, max_tokens=budget, temperature=0,
                    prefix_cache='off', drafts=True, tool_retries=0, return_token_ids=True)
        if tools:
            # Staged raw completions cannot accept tools or parse their delimiters.
            path = '/v1/chat/completions'
            body.update(messages=messages, tools=tools, reasoning_effort=effort,
                        reasoning_history='preserve' if preserve else 'strip',
                        parallel_tool_calls=False, tool_choice='auto', template_cache=False)
        else:
            path = '/v1/completions'
            body['prompt'] = ids
        reply = exchange(self.port, path, deadline, body)
        try:
            result = self.normalize(reply, body, len(ids), text)
        except (KeyError, IndexError, AttributeError) as exc:
            raise ValueError('incomplete response') from exc
        remaining(deadline)
        return result

    def normalize(self, reply, body, count, text):
        tools = body.get('tools')
        usage, info, output = reply['usage'], reply['timings'], reply['token_ids']
        choice, = reply['choices']
        finish = choice['finish_reason']
        if (reply['model'] != MODEL or reply['object'] != ('chat.completion' if tools else 'text_completion')
                or 'error' in reply or choice['index'] != 0 or finish not in ('stop', 'length', 'tool_calls')
                or type(output) is not list or not 1 <= len(output) <= body['max_tokens']
                or any(type(t) is not int or t not in self.tok.bytes and t not in self.tok.names for t in output)
                or any(type(usage[k]) is not int or usage[k] != expected for k, expected in
                       [('prompt_tokens', count), ('completion_tokens', len(output)), ('total_tokens', count+len(output))])
                or usage['prompt_tokens_details']['cached_tokens'] != 0 or info['reused_tokens'] != 0
                or info.get('tool_retries', 0) or info.get('retry_discarded_tokens', 0)):
            raise ValueError('inconsistent response or usage')
        parser = Parser(self.tok, text.endswith('<think:opensource>'), tools, parallel=False)
        parts = {'reasoning': [], 'content': []}
        reason = 0
        for token in output:
            if token in self.tok.names and token not in parser.ids:
                raise ValueError('unexpected special token')
            reason += parser.mode == 'reasoning' and token not in parser.ids
            for kind, piece in parser.feed(token):
                parts[kind].append(piece)
        for kind, piece in parser.end('stop' if finish == 'tool_calls' else finish):
            if kind != 'tool':
                parts[kind].append(piece)
        content, reasoning = ''.join(parts['content']), ''.join(parts['reasoning'])
        calls = [c['function'] for c in parser.calls]
        if bool(calls) != (finish == 'tool_calls'):
            raise ValueError('tool finish mismatch')
        if tools:
            msg = choice['message']
            expected = dict(role='assistant', content=content or (None if calls else ''))
            if reasoning:
                expected['reasoning_content'] = reasoning
            if calls:
                call, = msg['tool_calls']
                if not isinstance(call['id'], str) or not call['id']:
                    raise ValueError('missing call ID')
                expected['tool_calls'] = [dict(id=call['id'], type='function', function=calls[0])]
            if (set(choice) != {'index', 'message', 'finish_reason'} or msg != expected or
                    info['reasoning_history'] != body['reasoning_history'] or
                    info['rendered_prompt_bytes'] != len(text.encode())):
                raise ValueError('chat response disagrees with ID replay')
        else:
            # Raw HTTP starts in content mode even for a prompt ending in think.
            wire = Parser(self.tok, False)
            pieces = [s for t in output for kind, s in wire.feed(t) if kind == 'content']
            pieces.extend(s for kind, s in wire.end(finish) if kind == 'content')
            if choice != dict(index=0, text=''.join(pieces), finish_reason=finish):
                raise ValueError('raw response disagrees with ID replay')
        return dict(finish=finish, content=content, calls=calls, reasoning_content=reasoning,
                    tokens=len(output), reason_tokens=reason)
