"""Transport-independent paired experiment. No model loader, HTTP, or shell client."""
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import random
import sqlite3
import statistics
import sys
import time

from grade import canonical, check_call, grade
from suite import suite

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from hy41_text import Chat, Tokenizer

LIMITS = dict(tokens=16384,seconds=1800,calls=2,retries=0,context=262144)
SYSTEM = 'Solve the requested task. No Markdown. Use only declared tools; never reveal private reasoning.'
PAIRS = {'T01-direct':('high','no_think'), 'T01-route':('high','route'),
         'T02':('strip','preserve'), 'T04':('full','cache'), 'Q08':('stock','overlay')}
PRIMARY = {'T01':'solved_per_hour','T02':'tool_solve_rate','T04':'tokenizer_cpu_ns','Q08':'solve_rate'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def freeze(tokenizer):
    sources = [*sorted(ROOT.glob('*.py')), ROOT.parent/'hy41_text.py', ROOT.parent/'chat_template.jinja']
    return dict(revision='local-sql-v1',python=sys.version,sqlite=sqlite3.sqlite_version,
                jinja=importlib.metadata.version('jinja2'),python_binary=digest(Path(sys.executable).read_bytes()),
                sources={p.name:digest(p.read_bytes()) for p in sources},tokenizer=digest(Path(tokenizer).read_bytes()),
                limits=LIMITS,comparisons=PAIRS,primary=PRIMARY,route='tool -> no_think; else high',
                sessions='fresh private history; no KV reuse; natural EOS; greedy; serial',
                tasks={c.id:dict(task=digest(canonical(asdict(c))),prompt=digest(c.prompt.encode()))
                       for split in ('pilot','confirmation') for c in suite(split)})


def schedule(split, comparison, cold, blocks=3):
    if blocks<3:
        raise ValueError('three screening blocks minimum')
    cases = list(suite(split))
    pair = PAIRS[comparison]
    for block in range(1 if cold else blocks):
        order = list(cases)
        random.Random(f'1229:{split}:{block}').shuffle(order)
        for case in order:
            index = cases.index(case)
            a,b = pair[::(-1 if (index+block)%2 else 1)]
            for leg,arm in enumerate((a,b) if cold else (a,b,a)):
                yield case,dict(split=split,comparison=comparison,cold=cold,block=block,leg=leg,arm=arm,id=case.id)


class Renderer:
    def __init__(self, path):
        self.chat = Chat()
        self.tok = Tokenizer(path)
        self.identity = (digest(Path(path).read_bytes()),digest((ROOT.parent/'chat_template.jinja').read_bytes()))
        self.prefixes = {}

    def render(self, request, cache):
        messages,tools,effort = (request[k] for k in ('messages','tools','reasoning_effort'))
        t = time.process_time_ns()
        text = self.chat.render(messages,tools,effort)
        rendered = time.process_time_ns()-t
        t = time.process_time_ns()
        hit = False
        if cache:
            marker = '<｜hy_end:opensource｜>'
            prefix, sep, tail = text.partition(marker)
            if not sep or sep not in self.tok.special or messages[0]['role']!='system':
                raise ValueError('no stable special-token boundary')
            # Keep JSON member and schema order, including properties ignored by the template.
            key = (self.identity,effort,json.dumps([messages[0],tools],ensure_ascii=False),prefix+sep)
            hit = key in self.prefixes
            if not hit:
                self.prefixes[key] = self.tok.encode(prefix+sep)
            ids = self.prefixes[key]+self.tok.encode(tail)
        else:
            ids = self.tok.encode(text)
        elapsed = time.process_time_ns()-t
        return text,ids,dict(render_ns=rendered,tokenizer_cpu_ns=elapsed,hit=hit,prompt_tokens=len(ids),
                             ids_sha256=digest(canonical(ids)),render_sha256=digest(text.encode()))


def settings(case, arm):
    return dict(reasoning_effort='no_think' if arm=='no_think' or (arm=='route' and case.kind=='tool') else 'high',
                overlay=arm=='overlay',preserve=arm=='preserve',cache=arm=='cache')


def common(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))


def trial(case, slot, client, renderer, scratch):
    """Trusted client must enforce the absolute deadline, attest resets, and never retry."""
    cfg = settings(case,slot['arm'])
    row = dict(slot,kind=case.kind,settings=cfg,solved=False,passed=0,total=len(case.tests) or 1,
               reason_tokens=0,generated=0,retries=0,final=False,calls=0,turns=[],status='invalid')
    history = [dict(role='system',content=SYSTEM),dict(role='user',content=case.prompt)]
    previous = []
    response = None
    if slot['cold']:
        renderer.prefixes.clear()
        renderer.tok.known.clear()
    start = time.monotonic()
    deadline = start+LIMITS['seconds']
    try:
        session = client.begin(cold=slot['cold'],overlay=cfg['overlay'],deadline=deadline)
        for step in range(len(case.steps)+1):
            request = dict(messages=history,tools=case.tools,reasoning_effort=cfg['reasoning_effort'],
                           max_tokens=LIMITS['tokens']-row['generated'],temperature=0,prefix_cache='off',drafts=True)
            text,ids,stats = renderer.render(request,cfg['cache'])
            if len(ids)+request['max_tokens']>LIMITS['context'] or not request['max_tokens']:
                row['status']='length'
                break
            stats.update(request_bytes=len(canonical(request)),prefix_tokens=common(previous,ids),
                         history_bytes=len(canonical(history)))
            previous = ids
            row['turns'].append(stats)
            if time.monotonic()>=deadline:
                raise TimeoutError
            msg = session.complete(deepcopy(request),list(ids),deadline)
            if not isinstance(msg,dict) or set(msg)!={'finish','content','calls','reasoning_content','tokens','reason_tokens'}:
                raise ValueError('invalid normalized response')
            used,reason = msg['tokens'],msg['reason_tokens']
            if (type(used) is not int or type(reason) is not int or not 0<=reason<=used or used<1
                    or type(msg['calls']) is not list or type(msg['reasoning_content']) is not str):
                raise ValueError('invalid usage')
            row['generated']+=used
            row['reason_tokens']+=reason
            stats['finish']=msg['finish'] if msg['finish'] in ('stop','tool_calls','length','error') else 'unknown'
            if len(msg['reasoning_content'].encode())>65536:
                raise ValueError('oversized history')
            if used>request['max_tokens'] or msg['finish']=='length':
                row['status']='length'
                break
            if time.monotonic()>=deadline:
                raise TimeoutError
            if step==len(case.steps):
                if msg['finish']!='stop' or msg['calls'] or type(msg['content']) is not str or not msg['content'].strip():
                    raise ValueError('missing final')
                row['final']=True
                response=msg['content']
                break
            if msg['finish']!='tool_calls' or len(msg['calls'])!=1 or msg['content'] not in ('',None):
                raise ValueError('bad cluster')
            call=msg['calls'][0]
            result=check_call(case,step,call)
            cid=f'local{step}'
            turn=dict(role='assistant',content='',tool_calls=[dict(id=cid,type='function',function=call)])
            if cfg['preserve']:
                turn['reasoning_content']=msg['reasoning_content']
            history.extend([turn,dict(role='tool',tool_call_id=cid,content=result)])
            row['calls']+=1
    except TimeoutError:
        row['status']='timeout'
    except (ValueError,TypeError,RecursionError):
        row['status']='invalid'
    except OSError:
        row['status']='transport'
    end=time.monotonic()
    row['wall_s']=end-start
    if end>=deadline:
        row['status']='timeout'
    elif response is not None:
        row['passed'],row['total']=grade(case,response,scratch)
        row['solved']=row['passed']==row['total']
        row['status']='solved' if row['solved'] else 'wrong'
    return row


def run_pair(client, tokenizer, frozen, pins, out, split, comparison, cold, blocks=3, finalist=None):
    """For a separately authorized trusted adapter. No adapter is installed by this suite."""
    if canonical(frozen)!=canonical(freeze(tokenizer)):
        raise ValueError('suite or dependency drift')
    if split=='confirmation' and finalist!=comparison:
        raise ValueError('name the pilot finalist before confirmation')
    required={'build','pack','engram','draft','runtime','tokenizer','template','settings'}
    if comparison=='Q08':
        required.update(('overlay','compatible_pack'))
    if set(pins)!=required or not all(re.fullmatch('[a-f0-9]{64}',v) for v in pins.values()):
        raise ValueError('incomplete identities')
    if pins['tokenizer']!=frozen['tokenizer'] or pins['template']!=frozen['sources']['chat_template.jinja']:
        raise ValueError('text identity mismatch')
    if comparison=='Q08' and pins['compatible_pack']!=pins['pack']:
        raise ValueError('incompatible overlay')
    out=Path(out)
    out.mkdir(mode=0o700,exist_ok=False)
    renderer=Renderer(tokenizer)
    rows=[]
    with (out/'run.json').open('x') as stream:
        json.dump(dict(frozen=frozen,pins=pins,blocks=blocks,finalist=finalist),stream)
    with (out/'observations.jsonl').open('x') as stream:
        for case,slot in schedule(split,comparison,cold,blocks):
            arm=slot['arm']
            expected={k:pins[k] for k in required-{'compatible_pack','overlay'}}
            expected['overlay']=pins['overlay'] if arm=='overlay' else None
            if client.identity(overlay=arm=='overlay')!=expected:
                raise RuntimeError('unmatched adapter identity')
            row=trial(case,slot,client,renderer,out)
            print(json.dumps(row,allow_nan=False),file=stream,flush=True)
            rows.append(row)
    if canonical(frozen)!=canonical(freeze(tokenizer)):
        raise RuntimeError('source drift during trial')
    result=summarize(rows,split,comparison,cold,blocks)
    with (out/'summary.json').open('x') as stream:
        json.dump(result,stream,allow_nan=False,indent=2)
    return result


def summarize(rows,split,comparison,cold,blocks=3):
    """Equal weight per task, then block, then replicate. Never drop failed work."""
    arms=PAIRS[comparison]
    groups=defaultdict(list)
    expected=list(schedule(split,comparison,cold,blocks))
    if len(rows)!=len(expected):
        raise ValueError('missing or extra observations')
    exact=True
    for row,(case,slot) in zip(rows,expected):
        if any(row[k]!=v for k,v in slot.items()) or row['settings']!=settings(case,slot['arm']) or not 0<row['wall_s']<float('inf'):
            raise ValueError('mismatched pair')
        groups[case.id,slot['block'],slot['arm']].append(row)
    by_task=defaultdict(list)
    timings=defaultdict(list)
    for uid in sorted({k[0] for k in groups}):
        for b in range(1 if cold else blocks):
            sides=[groups[uid,b,a] for a in arms]
            if comparison=='T04':
                all_rows=sides[0]+sides[1]
                exact &= all(r['final'] for r in all_rows) and len({tuple((t['ids_sha256'],t['render_sha256']) for t in r['turns']) for r in all_rows})==1
                if not cold:
                    means=[statistics.mean(sum(t['tokenizer_cpu_ns'] for t in r['turns']) for r in side) for side in sides]
                    if min(means)>0:
                        timings[b].append(means[0]/means[1])
            for a,items in zip(arms,sides):
                by_task[uid,a].append(tuple(statistics.mean(v) for v in zip(*[
                    (int(r['solved']),r['wall_s'],sum(t['tokenizer_cpu_ns'] for t in r['turns'])) for r in items])))
    metrics={key:tuple(map(statistics.mean,zip(*values))) for key,values in by_task.items()}
    result=dict(comparison=comparison,split=split,cold=cold,observations=len(rows),arms={},
                prompt_parity=exact if comparison=='T04' else None,promotion=False)
    for a in arms:
        items=[r for r in rows if r['arm']==a]
        scores=[v for (uid,arm),v in metrics.items() if arm==a]
        solved,wall,cpu=map(sum,zip(*scores))
        result['arms'][a]=dict(solve_rate=solved/len(scores),solved_per_hour=3600*solved/wall,
            raw_solved_per_hour=3600*sum(r['solved'] for r in items)/sum(r['wall_s'] for r in items),
            tokenizer_cpu_ns=cpu/len(scores),statuses=dict(Counter(r['status'] for r in items)),
            reasoning_tokens=sum(r['reason_tokens'] for r in items),finals=sum(r['final'] for r in items),
            retries=sum(r['retries'] for r in items),partial=sum(0<r['passed']<r['total'] for r in items))
    if comparison=='T04' and not cold and exact and sum(map(len,timings.values()))==60*blocks:
        ratios=[statistics.median(timings[b]) for b in range(blocks)]
        rng=random.Random(441)
        boots=sorted(statistics.median(rng.choices(ratios,k=blocks)) for _ in range(10000))
        result['tokenizer_speedup']=dict(block_medians=ratios,median=statistics.median(ratios),
                                        ci95=[boots[249],boots[9749]],screen_only=blocks<5)
    for scope in ('all','tool'):
        ids=sorted(uid for uid,a in metrics if a==arms[0] and (scope=='all' or '-tool-' in uid))
        diffs=[metrics[u,arms[1]][0]-metrics[u,arms[0]][0] for u in ids]
        rng=random.Random(1229)
        boot=sorted(sum(rng.choices(diffs,k=len(ids)))/len(ids) for _ in range(10000))
        result[scope]=dict(n=len(ids),solve_delta=statistics.mean(diffs),ci95=[boot[249],boot[9749]],
                           rates={a:statistics.mean(metrics[u,a][0] for u in ids) for a in arms},
                           solved_per_hour={a:3600*sum(metrics[u,a][0] for u in ids)/sum(metrics[u,a][1] for u in ids) for a in arms})
    return result
