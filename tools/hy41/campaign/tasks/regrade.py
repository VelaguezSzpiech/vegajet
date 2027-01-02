# SPDX-License-Identifier: AGPL-3.0-only
"""Rebuild frozen task histories and re-grade native IDs before a paired claim."""
import tempfile
from types import FunctionType, SimpleNamespace
from common import BUCKET, bind, canonical, digest, fingerprint, paired, require, observed_grade
from common import text
Parser,ToolError=text.Parser,text.ToolError


TRANSPORT = ('OSError','BrokenPipeError','ConnectionError','ConnectionRefusedError',
             'ConnectionResetError','ConnectionAbortedError')


def rejection(tok,request,actual,end,error,received,*,chat=False):
    """Reconstruct the only terminal failures that can count as model errors."""
    # Raw completions use content mode at the server boundary. The caller
    # replays high reasoning locally with a separate parser after a 200.
    parser = Parser(tok,(bool(request.get('tools')) or chat) and request['reasoning_effort']=='high',
                    request.get('tools'),parallel=request.get('parallel_tool_calls',chat))
    if error=='invalid_tool_output':
        checked(not received,'invalid-tool HTTP error carried a successful response')
        try:
            for token in actual:
                parser.feed(token)
            checked(end in ('stop','length'),'cancelled before any parser error')
            parser.end(end)
        except ToolError:
            checked(not parser.calls,'tool call published before model rejection')
            return
        raise RuntimeError('valid native answer relabelled as invalid tool output')
    if error=='ValueError' and received and not actual and end=='stop':
        return  # Empty answer rejected by the frozen transport.
    raise RuntimeError('unverified response failure ' + str(error))


def checked(ok, reason):
    # paired.trial interprets ValueError as a model failure. A broken receipt
    # instead invalidates the run before the solve count can be used.
    if not ok:
        raise RuntimeError(reason)


class Replay:
    def __init__(self, tokenizer):
        self.renderer = paired.Renderer(tokenizer)
        self.tok = self.renderer.tok
        self.stops = {self.tok.special['<｜hy_'+tag+':opensource｜>'] for tag in ('start','end')}

    def begin(self, *, cold, overlay, deadline):
        checked(self.row['cold'] is cold and self.row['settings']['overlay'] is overlay,
                'wrong replay settings')
        return self

    def complete(self, request, ids, deadline):
        checked(self.events, 'unobserved tool continuation')
        obs, native = self.events.pop(0)
        binary, tag = fingerprint(tuple(ids))
        checked(obs['request_sha256'] == digest(request) and obs['ids_sha256'] == digest(ids)
                and obs['history_sha256'] == digest(request['messages'])
                and obs['history_bytes'] == len(canonical(request['messages']))
                and obs['binary_sha256'] == binary and native['begin']['input'] == tag
                and obs['budget'] == request['max_tokens'], 'replay prompt, budget or history drift')
        actual = [r['id'] for r in native['rows']]
        eos = actual.pop() if actual and actual[-1] in self.stops else None
        checked(obs['eos'] == eos and not self.stops.intersection(actual)
                and ((native['end']['reason'] == 'stop') == (eos is not None)), 'invalid replay EOS')
        error = obs['error']
        expired=error=='TimeoutError' and self.row.get('deadline_class')=='session'
        if error is not None:
            checked(not self.events and not self.row['solved'], 'continuation after failure')
        if error is not None and not expired:
            if error == 'TimeoutError':
                raise TimeoutError
            if error in TRANSPORT:
                raise OSError
            rejection(self.tok,request,actual,native['end']['reason'],error,obs['received'])
            raise ValueError('rejected response')
        checked(obs['received'] is True and native['end']['reason'] in ('stop','length'),
                'no successful response for replay')
        checked(obs['route']==('chat' if request['tools'] else 'raw'),'request endpoint differs from replay')
        parser = Parser(self.tok, request['reasoning_effort']=='high', request['tools'], parallel=False)
        parts = {'content':[], 'reasoning':[]}
        reasons = 0
        for token in actual:
            checked(token not in self.tok.names or token in parser.ids,'unhandled special token')
            reasons += int(parser.mode=='reasoning' and token not in parser.ids)
            for kind, piece in parser.feed(token):
                parts[kind].append(piece)
        for kind, piece in parser.end(native['end']['reason']):
            if kind != 'tool':
                parts[kind].append(piece)
        calls = [item['function'] for item in parser.calls]
        finish = 'tool_calls' if calls else native['end']['reason']
        text = ''.join(parts['content'])
        checked(obs['content_sha256'] == paired.digest(text.encode()) and obs['calls_sha256'] == digest(calls)
                and obs['reasoning_tokens'] == reasons and obs['tool_count'] == len(calls)
                and obs['finish'] == finish, 'answer, reasoning count, calls or finish drift')
        if expired:
            raise TimeoutError
        return dict(content=text, calls=calls, finish=finish, tokens=len(actual), reason_tokens=reasons,
                    reasoning_content=''.join(parts['reasoning']))

    def check(self, row, case, slot, native, scratch,clock=None):
        if row['first_in_process']:
            self.renderer.prefixes.clear()
            self.tok.known.clear()
        self.row = row
        self.events = list(zip(row['observations'], native, strict=True))
        worker_timeout=False
        def regrade(*args,**kw):
            nonlocal worker_timeout
            score,worker_timeout=observed_grade(*args,**kw)
            return score
        trial=bind(paired.trial,grade=regrade)
        if clock is not None:
            stamps=iter(clock)
            def monotonic():
                value=next(stamps,None)
                checked(value is not None,'missing replay deadline capture')
                return value
            trial=FunctionType(trial.__code__,dict(trial.__globals__,time=SimpleNamespace(monotonic=monotonic)),
                               trial.__name__,trial.__defaults__,trial.__closure__)
        scored = trial(case, slot, self, self.renderer, scratch)
        checked(row.get('worker_timeout',False) is worker_timeout,
                'different executable grader timeout during replay')
        if clock is not None:
            checked(next(stamps,None) is None and scored['wall_s']==row['request_s'],
                    'unexpected replay deadline observations')
        require(not self.events and len(scored['turns']) == len(row['turns']), 'unexpected replay length')
        for actual, expected in zip(scored['turns'],row['turns'],strict=True):
            clean = lambda item: {k:v for k,v in item.items() if k not in ('render_ns','tokenizer_cpu_ns')}
            require(canonical(clean(actual)) == canonical(clean(expected)), 'different replay prompt statistics')
        keys = ['reason_tokens','generated','retries','calls','total','passed','solved','status','final']
        if row['wall_s'] >= paired.LIMITS['seconds']:
            scored.update(status='timeout',solved=False,passed=0)
        require(canonical([scored[k] for k in keys]) == canonical([row[k] for k in keys]),
                'frozen executable grader disagrees with reported outcome')

    def collection(self, rows, slots, log, identity,clocks=None):
        from capture import records
        source = iter(records(log,identity['proposal_arm']))
        require(clocks is None or len(clocks)==len(rows),'unmatched replay clocks')
        with tempfile.TemporaryDirectory(dir=BUCKET/'tools') as scratch:
            for index,row in enumerate(rows):
                require(row['first_in_process'] is (index == 0), 'changed task launch boundary')
                _,case,slot = slots[row['ordinal']]
                traces = [next(source,None) for _ in row['observations']]
                require(traces and all(t is not None for t in traces), 'missing observations')
                self.check(row,case,slot,traces,scratch,None if clocks is None else clocks[index])
            require(next(source,None) is None,'unclaimed trailing task')
