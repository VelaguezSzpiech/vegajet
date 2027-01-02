# SPDX-License-Identifier: AGPL-3.0-only
"""Text of Hy4.1 Flash: Tencent's chat template and tokenizer.json (Jinja2); tool requests also require jsonschema 4.x."""
from array import array
from collections import OrderedDict
import hashlib, json, os, re, secrets, sys, threading, unicodedata, uuid
import jinja2.ext, jinja2.exceptions
from jinja2.sandbox import ImmutableSandboxedEnvironment
HERE = os.path.dirname(os.path.realpath(__file__))


def _classes():
    """Character classes of the regular expressions in tokenizer.json, which `re` does not know."""
    runs = {k: [] for k in 'LMNPS'}
    for i in range(sys.maxunicode + 1):
        k = unicodedata.category(chr(i))[0]
        if k in runs:
            r = runs[k]
            if r and r[-1][1] == i - 1: r[-1][1] = i
            else: r.append([i, i])
    return {k: ''.join('\\U%08x' % a if a == b else '\\U%08x-\\U%08x' % (a, b) for a, b in r) for k, r in runs.items()}


class Tokenizer:
    def __init__(self, path=HERE + '/tokenizer.json'):
        with open(path) as f: t = json.load(f)
        m = t['model']; self.vocab = m['vocab']
        self.rank = {tuple(x.split(' ')) if isinstance(x, str) else tuple(x): i for i, x in enumerate(m['merges'])}
        self.special = {a['content']: a['id'] for a in t['added_tokens']}
        c = _classes(); want = [p.get('pattern', {}).get('Regex') for p in t['pre_tokenizer']['pretokenizers']]
        if [p['type'] for p in t['pre_tokenizer']['pretokenizers']] != ['Split'] * 3 + ['ByteLevel']: raise ValueError('another tokenizer')
        self.split = [re.compile(re.sub(r'\\p\{([LMNPS])\}', lambda q: c[q[1]], self._sets(w))) for w in want[:3]]
        self.cut = re.compile('(' + '|'.join(re.escape(x) for x in sorted(self.special, key=len, reverse=True)) + ')')
        b = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); u = b[:]
        for i in range(256):
            if i not in b: b.append(i); u.append(256 + len(u) - 188)
        self.to = {x: chr(y) for x, y in zip(b, u)}; back = {chr(y): x for x, y in zip(b, u)}
        self.bytes = {}
        for s, i in self.vocab.items(): self.bytes[i] = bytes(back[ch] for ch in s) if all(ch in back for ch in s) else s.encode()
        self.names = {i: s for s, i in self.special.items()}; self.known = {}

    @staticmethod
    def _sets(w):      # \p{N} alone stands outside of brackets
        return re.sub(r'\\p\{N\}\{', r'[\\p{N}]{', w)

    def _word(self, w):
        got = self.known.get(w)
        if got is not None: return got
        p = [self.to[b] for b in w.encode('utf-8', 'surrogatepass')]
        while len(p) > 1:
            best = min(zip(p, p[1:]), key=lambda x: self.rank.get(x, 1 << 60))
            if best not in self.rank: break
            q = []; i = 0
            while i < len(p):
                if i + 1 < len(p) and (p[i], p[i + 1]) == best: q.append(p[i] + p[i + 1]); i += 2
                else: q.append(p[i]); i += 1
            p = q
        got = [self.vocab[x] for x in p]
        if len(self.known) < 500000 and len(w) < 64: self.known[w] = got
        return got

    def _pieces(self, s, level=0):
        if level == 3: yield s; return
        at = 0
        for m in self.split[level].finditer(s):
            if m.end() == m.start(): continue
            if m.start() > at: yield from self._pieces(s[at:m.start()], level + 1)
            yield from self._pieces(m[0], level + 1); at = m.end()
        if at < len(s): yield from self._pieces(s[at:], level + 1)

    def encode(self, text, special=True):
        out = []
        for i, part in enumerate(self.cut.split(text) if special else [text]):
            if i & 1: out.append(self.special[part])
            elif part:
                for w in self._pieces(part): out += self._word(w)
        return out

    def raw(self, i): return b'' if i in self.names else self.bytes.get(i, b'')


class Chat:
    def __init__(self, path=HERE + '/chat_template.jinja', tokenizer=None):
        self.special = tokenizer.special if tokenizer is not None else None
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
        env.filters['tojson'] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
        def fail(m): raise jinja2.exceptions.TemplateError(m)
        env.globals['raise_exception'] = fail
        with open(path, 'rb') as f:
            source = f.read()
        self.identity = hashlib.sha256(source).digest()
        self.t = env.from_string(source.decode('utf-8'))

    def render(self, messages, tools=None, effort='high', **more):
        m = []
        for q in messages:                                     # OpenAI sends arguments as a JSON text, the template wants an object
            if not isinstance(q, dict):
                raise ValueError('each message must be an object')
            q = dict(q)
            if q.get('role') == 'developer': q['role'] = 'system'
            if q.get('tool_calls') is not None and not isinstance(q['tool_calls'], list):
                raise ValueError('tool_calls must be a list')
            if q.get('role') == 'tool' or tools or q.get('tool_calls'):
                # Content and reasoning are interpolated as raw text by Jinja.
                # Check both individual values and contiguous text parts.
                for field in ('content', 'reasoning', 'reasoning_content'):
                    value = q.get(field)
                    _literal(value, self.special)
                    if isinstance(value, list):
                        _literal(''.join(str(part.get('text', '')) if isinstance(part, dict)
                                         else str(part) for part in value), self.special)
            if q.get('tool_calls'):
                if q.get('role') != 'assistant' or not isinstance(q['tool_calls'], list):
                    raise ValueError('tool_calls must be an assistant call list')
                calls = []
                seen = set()
                for c in q['tool_calls']:
                    if not isinstance(c, dict) or c.get('type', 'function') != 'function':
                        raise ValueError('invalid function in tool history')
                    cid = c.get('id', c.get('tool_call_id'))
                    if cid is not None:
                        if not isinstance(cid, str) or not cid or cid in seen:
                            raise ValueError('missing or duplicate tool call id')
                        seen.add(cid)
                    if not isinstance(c.get('function', c), dict):
                        raise ValueError('invalid function body')
                    f = dict(c.get('function', c))
                    _function_name(f.get('name'))
                    a = f.get('arguments', {})
                    f['arguments'] = strict_json(a) if isinstance(a, str) else a
                    if not isinstance(f['arguments'], dict): raise ValueError('arguments of a tool call must be an object')
                    _literal(f['arguments'], self.special)
                    calls.append({**c, 'function': f})
                q['tool_calls'] = calls
            m.append(q)
        return self.t.render(messages=m, tools=tools or None, reasoning_effort=effort, add_generation_prompt=True, **more)


class TemplateTokenCache:
    """Optional token-only cache for the initial HY system block.

    Each entry has a fresh random bearer key, never a client-supplied tenant ID.
    Hits compare actual rendered bytes and ordered schema bytes. Entries are
    local to a single tokenizer instance. Tokenization never runs under lock.
    """
    START = '<｜hy_start:opensource｜>system<｜hy_middle:opensource｜>'
    END = '<｜hy_end:opensource｜>'
    MAX_CHARS = 65536

    def __init__(self, tokenizer, max_entries=64, max_bytes=2 << 20):
        if max_entries < 1 or max_bytes < 1:
            raise ValueError('invalid template cache limit')
        self.tokenizer = tokenizer
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.entries = OrderedDict()
        self.bytes = 0
        self.lock = threading.Lock()
        # A future tokenizer with a special spanning this cut must take the
        # full path. The current tokenizer splits the terminal ID atomically.
        self.safe_cut = self.END in tokenizer.special and all(
            '>' not in marker[:-1] and '<' not in marker[1:] for marker in tokenizer.special)

    def encode(self, text, template_id, tools, key=None):
        """Return (complete ids, bearer key or None, reused token count)."""
        tok = self.tokenizer
        end = text.find(self.END, 0, self.MAX_CHARS)
        if not self.safe_cut or not text.startswith(self.START) or end < 0:
            return tok.encode(text), None, 0
        end += len(self.END)
        prefix = text[:end].encode('utf-8')
        # Include fields such as strict/defer_loading that the template omits.
        schema = json.dumps(tools, ensure_ascii=False, allow_nan=False,
                            separators=(',', ':')).encode('utf-8')
        if key is not None:
            with self.lock:
                entry = self.entries.get(key)
                if entry and entry[:3] == (template_id, prefix, schema):
                    self.entries.move_to_end(key)
                else:
                    entry = None
            if entry is not None:
                saved = entry[3]
                ids = list(memoryview(saved).cast('I'))
                count = len(ids)
                ids.extend(tok.encode(text[end:]))
                return ids, key, count

        ids = tok.encode(text)
        mark = ids.index(tok.special[self.END]) + 1
        packed = array('I', ids[:mark]).tobytes()
        key = secrets.token_urlsafe(32)
        size = len(key) + len(template_id) + len(prefix) + len(schema) + len(packed)
        if size > self.max_bytes:
            return ids, None, 0
        with self.lock:
            while len(self.entries) >= self.max_entries or self.bytes + size > self.max_bytes:
                _, old = self.entries.popitem(last=False)
                self.bytes -= old[-1]
            self.entries[key] = (template_id, prefix, schema, packed, size)
            self.bytes += size
        return ids, key, 0


class ToolError(ValueError):
    """Invalid generated cluster. No call is visible before a successful end()."""


def strict_json(data):
    """Never collapse duplicate keys or accept NaN, infinities or overflow."""
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError('duplicate JSON key')
            obj[key] = value
        return obj

    def finite(text):
        value = float(text)
        if not -float('inf') < value < float('inf'):
            raise ValueError('nonfinite JSON value')
        return value

    return json.loads(data, object_pairs_hook=unique, parse_constant=finite, parse_float=finite)


# The template places string values verbatim between special IDs. Even if a
# delimiter was generated as ordinary BPE bytes, replaying it would change IDs.
_CONTROL = re.compile(r'<(?:｜[^<>]*｜|/?(?:think|tool_calls?|tool_response|arg_key|arg_value):opensource)>')


def _literal(obj, special=None):
    if isinstance(obj, dict):
        for key, value in obj.items():
            _literal(key, special)
            _literal(value, special)
    elif isinstance(obj, list):
        for value in obj:
            _literal(value, special)
    elif isinstance(obj, str):
        obj.encode('utf-8')
        if '\x00' in obj or (_CONTROL.search(obj) and (special is None or any(
                m[0] in special for m in _CONTROL.finditer(obj)))):
            raise ValueError('ambiguous control symbol in tool data')


def _function_name(name):
    if not isinstance(name, str) or not name or any(ch.isspace() or not ch.isprintable() for ch in name):
        raise ValueError('invalid function name')
    _literal(name)
    return name


def _check_local_schema(obj):
    # No resolver may contact the network, read a file, or change base URI.
    if isinstance(obj, list):
        for value in obj:
            _check_local_schema(value)
    elif isinstance(obj, dict):
        for key, value in obj.items():
            if key in ('$id', '$dynamicRef', '$recursiveRef') or (
                    key == '$ref' and not (isinstance(value, str) and value.startswith('#/'))):
                raise ValueError('only local JSON pointer references are supported')
            _check_local_schema(value)


class ToolPolicy:
    """One validated, request-local set of functions and invocation constraints."""
    def __init__(self, tools=None, choice='auto', parallel=True):
        self.validators = {}
        names = set()
        self.parallel = parallel
        self.named = None
        if not isinstance(parallel, bool) or (tools is not None and not isinstance(tools, list)):
            raise ValueError('expected a tool list and a boolean parallel_tool_calls')
        if tools:
            try:
                from jsonschema import Draft202012Validator
                from jsonschema.exceptions import SchemaError
            except ImportError as exc:
                raise ValueError('tool requests require jsonschema 4.x') from exc
        for tool in tools or []:
            if not isinstance(tool, dict) or tool.get('type', 'function') != 'function':
                raise ValueError('only function tools are supported')
            f = tool.get('function', tool)
            if not isinstance(f, dict):
                raise ValueError('invalid tool definition')
            name = _function_name(f.get('name'))
            if name in names:
                raise ValueError('duplicate tool name')
            names.add(name)
            if f.get('defer_loading'):
                continue
            schema = f.get('parameters', {'type': 'object', 'additionalProperties': False})
            if not isinstance(schema, dict) or schema.get('type', 'object') != 'object':
                raise ValueError('function parameters require an object schema')
            _literal(tool)
            _check_local_schema(schema)
            uri = 'https://json-schema.org/draft/2020-12/schema'
            if schema.get('$schema', uri) not in (uri, uri + '#'):
                raise ValueError('expected a JSON Schema 2020-12 schema')
            try:
                Draft202012Validator.check_schema(schema)
            except SchemaError as exc:
                raise ValueError('invalid tool parameter schema') from exc
            self.validators[name] = Draft202012Validator(schema)
        if isinstance(choice, dict):
            if choice.get('type') != 'function' or not isinstance(choice.get('function'), dict):
                raise ValueError('invalid named tool_choice')
            self.named = _function_name(choice['function'].get('name'))
            if self.named not in self.validators:
                raise ValueError('tool_choice selects an undeclared tool')
            choice = 'required'
        if choice not in ('auto', 'none', 'required'):
            raise ValueError('invalid tool_choice')
        self.required = choice == 'required'
        if self.required and not self.validators:
            raise ValueError('tool_choice needs a declared tool')
        if choice == 'none':
            self.validators.clear()

    def validator(self, name):
        if name not in self.validators or self.named and name != self.named:
            raise ToolError('undeclared or disallowed tool call')
        return self.validators[name]

    def value(self, name, key, raw, special=None):
        validator = self.validator(name)
        schema = validator.schema
        field = schema.get('properties', {}).get(key, schema.get('additionalProperties', True))
        try:
            # String arguments are unquoted. Never convert a numeric file name
            # or a JSON-looking string into another type when text is allowed.
            if validator.evolve(schema=field).is_valid(raw):
                value = raw
            else:
                value = strict_json(raw)
                if isinstance(value, str):
                    raise ValueError('tool strings must be literal')
            _literal(value, special)
            return value
        except Exception as exc:
            raise ToolError('invalid or ambiguous tool argument') from exc

    def validate(self, name, args):
        try:
            self.validator(name).validate(args)
        except Exception as exc:
            raise ToolError('tool arguments violate the declared schema') from exc


class Parser:
    """Stream text immediately. Only end() may publish a complete tool cluster."""
    T = ':opensource'
    _next = {
        'calls': {'call': 'name'},
        'name': {'key': 'key', 'call_end': 'more'},
        'key': {'key_end': 'eq'},
        'eq': {'value': 'value'},
        'value': {'value_end': 'next'},
        'next': {'key': 'key', 'call_end': 'more'},
        'more': {'call': 'name', 'calls_end': 'done'},
    }

    def __init__(self, tok, thinking, tools=None, choice='auto', parallel=True):
        self.tok = tok
        self.mode = 'reasoning' if thinking else 'content'
        self.buf = bytearray()
        self.calls = []
        self.pending = []
        self.policy = tools if isinstance(tools, ToolPolicy) else ToolPolicy(tools, choice, parallel)
        self.ids = {}
        for tag, kind in (('think', 'think'), ('tool_calls', 'calls'), ('tool_call', 'call'),
                          ('arg_key', 'key'), ('arg_value', 'value')):
            self.ids[tok.special[f'<{tag}{self.T}>']] = kind
            self.ids[tok.special[f'</{tag}{self.T}>']] = 'answer' if kind == 'think' else kind + '_end'

    def _flush(self, end=False):
        n = len(self.buf)
        if not end:
            for back in range(1, min(4, n) + 1):
                b = self.buf[n - back]
                if b >= 0xC0:
                    if back < (2 if b < 0xE0 else 3 if b < 0xF0 else 4):
                        n -= back
                    break
                if b < 0x80:
                    break
        s = self.buf[:n].decode('utf-8', 'replace')
        del self.buf[:n]
        return [(self.mode, s)] if s else []

    def feed(self, token):
        if self.mode in ('finished', 'failed'):
            raise ToolError('parser already closed')
        try:
            return self._feed(token)
        except ValueError as exc:
            self.mode = 'failed'
            self.pending.clear()
            if isinstance(exc, ToolError):
                raise
            raise ToolError('invalid UTF-8 or control symbol in tool data') from exc

    def _feed(self, token):
        kind = self.ids.get(token)
        text_mode = self.mode in ('reasoning', 'content')
        if kind is None:
            b = self.tok.raw(token)
            if (not b and (self.policy.validators or not text_mode)) or (
                    not text_mode and self.mode not in ('name', 'key', 'value')):
                raise ToolError('unexpected text or special ID in tool cluster')
            self.buf.extend(b)
            return self._flush() if text_mode else []
        if text_mode:
            out = self._flush(True)
            if kind == 'think' and (not self.policy.validators or self.mode == 'content'):
                self.mode = 'reasoning'
            elif kind == 'answer' and (not self.policy.validators or self.mode == 'reasoning'):
                self.mode = 'content'
            elif kind == 'calls' and self.mode == 'content' and self.policy.validators:
                self.mode = 'calls'
            else:
                raise ToolError('unexpected tool delimiter')
            return out
        state = self._next.get(self.mode, {}).get(kind)
        if state is None:
            raise ToolError('invalid tool delimiter or trailing data')
        text = self.buf.decode('utf-8')
        self.buf.clear()
        if self.mode == 'name':
            self.policy.validator(text)
            self.name = text
            self.args = {}
        elif self.mode == 'key':
            _literal(text, self.tok.special)
            if not text or text in self.args:
                raise ToolError('empty or duplicate tool argument key')
            self.key = text
        elif self.mode == 'value':
            self.args[self.key] = self.policy.value(self.name, self.key, text, self.tok.special)
        if kind == 'call_end':
            self.policy.validate(self.name, self.args)
            self.pending.append({'name': self.name, 'arguments': json.dumps(self.args, ensure_ascii=False, allow_nan=False)})
        elif kind == 'call' and self.pending and not self.policy.parallel:
            raise ToolError('parallel_tool_calls is false')
        self.mode = state
        return []

    def end(self, reason='stop'):
        if self.mode in ('reasoning', 'content'):
            out = self._flush(True)
            self.mode = 'finished'
            if self.policy.required:
                raise ToolError('required tool call is missing')
            return out
        mode, self.mode = self.mode, 'finished'
        if mode != 'done' or reason != 'stop':
            self.pending.clear()
            raise ToolError('incomplete or interrupted tool cluster')
        self.calls = [{'index': i, 'id': 'call_' + uuid.uuid4().hex[:24],
                       'type': 'function', 'function': f} for i, f in enumerate(self.pending)]
        self.pending.clear()
        return [('tool', c) for c in self.calls]
