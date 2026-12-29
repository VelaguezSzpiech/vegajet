# SPDX-License-Identifier: AGPL-3.0-only
"""Text of Hy4.1 Flash: Tencent's chat template and tokenizer.json without other packages than jinja2; and the parser of what the model writes."""
import json, os, re, sys, unicodedata, uuid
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
        t = json.load(open(path)); m = t['model']; self.vocab = m['vocab']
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
    def __init__(self, path=HERE + '/chat_template.jinja'):
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
        env.filters['tojson'] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
        def fail(m): raise jinja2.exceptions.TemplateError(m)
        env.globals['raise_exception'] = fail
        self.t = env.from_string(open(path).read())

    def render(self, messages, tools=None, effort='high', **more):
        m = []
        for q in messages:                                     # OpenAI sends arguments as a JSON text, the template wants an object
            q = dict(q)
            if q.get('role') == 'developer': q['role'] = 'system'
            if q.get('tool_calls'):
                calls = []
                for c in q['tool_calls']:
                    f = dict(c.get('function') or c); a = f.get('arguments') or {}
                    f['arguments'] = json.loads(a) if isinstance(a, str) else a
                    if not isinstance(f['arguments'], dict): raise ValueError('arguments of a tool call must be an object')
                    calls.append({**c, 'function': f})
                q['tool_calls'] = calls
            m.append(q)
        return self.t.render(messages=m, tools=tools or None, reasoning_effort=effort, add_generation_prompt=True, **more)


class Parser:
    """Tokens of one answer -> pieces ('reasoning' | 'content', text) and ('tool', call). Text is cut only between whole characters."""
    T = ':opensource'
    def __init__(self, tok, thinking, tools=None):
        s = tok.special; self.tok = tok; self.mode = 'reasoning' if thinking else 'content'; self.buf = b''; self.calls = []
        self.ids = {s['<think%s>' % self.T]: 'think', s['</think%s>' % self.T]: 'answer', s['<tool_calls%s>' % self.T]: 'calls', s['</tool_calls%s>' % self.T]: 'calls_end', s['<tool_call%s>' % self.T]: 'call', s['</tool_call%s>' % self.T]: 'call_end',
                    s['<arg_key%s>' % self.T]: 'key', s['</arg_key%s>' % self.T]: 'key_end', s['<arg_value%s>' % self.T]: 'value', s['</arg_value%s>' % self.T]: 'value_end'}
        self.types = {}
        for t in tools or []:
            f = t.get('function', t); self.types[f.get('name')] = {k: v.get('type') for k, v in ((f.get('parameters') or {}).get('properties') or {}).items() if isinstance(v, dict)}

    def _flush(self, end=False):
        n = len(self.buf)
        if not end:
            for back in range(1, min(4, n) + 1):               # a character that is not whole yet
                b = self.buf[n - back]
                if b >= 0xC0: n -= back if back < (2 if b < 0xE0 else 3 if b < 0xF0 else 4) else 0; break
                if b < 0x80: break
        s, self.buf = self.buf[:n].decode('utf-8', 'replace'), self.buf[n:]
        return s

    def _value(self, name, key, v):
        kind = self.types.get(name, {}).get(key)
        if kind == 'string': return v
        try: return json.loads(v)
        except ValueError: return v

    def feed(self, i):
        what = self.ids.get(i); out = []
        if what is None:
            self.buf += self.tok.raw(i)
            if self.mode in ('reasoning', 'content'):
                s = self._flush()
                if s: out.append((self.mode, s))
            return out
        if self.mode in ('reasoning', 'content'):
            s = self._flush(True)
            if s: out.append((self.mode, s))
        text = self.buf.decode('utf-8', 'replace'); self.buf = b''
        if what == 'think': self.mode = 'reasoning'
        elif what in ('answer', 'calls_end'): self.mode = 'content'
        elif what == 'calls': self.mode = 'calls'
        elif what == 'call': self.mode = 'name'; self.name = None; self.args = {}; self.key = None
        elif what == 'key':
            if self.mode == 'name': self.name = text.strip()
            self.mode = 'key'
        elif what == 'key_end': self.key = text; self.mode = 'between'
        elif what == 'value': self.mode = 'value'
        elif what == 'value_end':
            if getattr(self, 'key', None) is not None: self.args[self.key] = self._value(self.name, self.key, text)
            self.mode = 'between'
        elif what == 'call_end':
            if self.mode == 'name': self.name = text.strip()
            self.mode = 'calls'
            if getattr(self, 'name', None):
                c = {'index': len(self.calls), 'id': 'call_' + uuid.uuid4().hex[:24], 'type': 'function', 'function': {'name': self.name, 'arguments': json.dumps(self.args, ensure_ascii=False)}}
                self.calls.append(c); out.append(('tool', c))
        return out

    def end(self):
        s = self._flush(True)
        return [(self.mode, s)] if s and self.mode in ('reasoning', 'content') else []
