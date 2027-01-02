# SPDX-License-Identifier: AGPL-3.0-only
"""Retain ungraded task failures before propagating them to the live controller."""
from contextlib import contextmanager
from hashlib import sha256
import re
import time
from types import SimpleNamespace

from common import digest, require, sha
from capture import records, trace_slice
from inventory import durable
import measurements


def _receipt(obs,native,bound):
    """Report what was actually observed, even when the response was untrusted."""
    expected=dict(input=obs['input'],prompt=obs['prompt'],budget=obs['budget'],
                  context=bound.client.a.ctx,cache='off',drafts=1,kv=8,source='miss',reused=0,
                  reset=int(bound.client.a.reset),detail=int(bound.client.a.trace==2))
    match=all(native['begin'][k]==v for k,v in expected.items())
    ids=[r['id'] for r in native['rows']]
    eos=ids.pop() if ids and ids[-1] in bound.stops else None
    match &= ((eos is not None)==(native['end']['reason']=='stop') and
              not bound.stops.intersection(ids))
    wire=obs.get('received') is True
    agree=(obs.get('output_ids_sha256')==digest(ids) and obs.get('output_tokens')==len(ids)) if wire else None
    return dict(case=native['case'],matched_request=match,wire_ids_match=agree,
                native_tokens=len(ids),native_ids_sha256=digest(ids),eos=eos,
                event_sha256=native['event_sha256'],diagnostic_sha256=native['diagnostic_sha256'],
                rank_sha256=digest(native['rows']),copy_sha256=native['copy_sha256'],
                end=native['end'],proposals=native['proposal_counts'])


def _native(bound,offset,events):
    """A missing final END cannot remove prior completed turns or invent a final trace."""
    c=bound.client
    result=dict(requests=len(events),commitments=[],complete=False,trace_offset=offset)
    try:
        if not events:
            return result
        try:
            log=trace_slice(c,offset,len(events))
        except Exception as exc:
            result['collection_error']=type(exc).__name__
            with c.log.open('rb') as file:
                file.seek(offset)
                log=file.read().decode('utf-8','replace')
        result['slice_sha256']=sha256(log.encode()).hexdigest()
        # Prefer the entire slice. When a failing request has no final
        # records, retain only the complete independently parsable prefix.
        begin=[m.start() for m in re.finditer(r'^HY41V2 BEGIN ',log,re.M)]
        cuts=[len(log),*reversed(begin[1:len(events)+1])]
        for cutoff in cuts:
            try:
                traces=list(records(log[:cutoff],bound.identity['proposal_arm']))
                require(0<len(traces)<=len(events),'unmatched interrupted requests')
                result.update(verified_bytes=len(log[:cutoff].encode()),commitments=[
                    _receipt(obs,tr,bound) for obs,tr in zip(events[:len(traces)],traces,strict=True)])
                result['complete']=(cutoff==len(log) and len(traces)==len(events) and
                                    'collection_error' not in result and
                                    all(x['matched_request'] for x in result['commitments']))
                break
            except Exception as exc:
                result['parse_error']=type(exc).__name__
    except Exception as exc:
        result['reconciliation_error']=type(exc).__name__
    return result


@contextmanager
def preserve_failure(owner,index,slot,frame,offset,arrival,ready,start,outer):
    """Publish an exclusive terminal record first. Native evidence may still be in flight."""
    state=SimpleNamespace(phase='trial',row=None,proof=None)
    try:
        yield state
    except BaseException as exc:
        c,bound,renderer=owner.client,owner.bound,owner.renderer
        folder=c.a.out
        name=f'terminal-{index}.json'
        if c.report.get('terminal_attempt',{}).get('ordinal')==index and (folder/name).is_file():
            raise
        stop=time.monotonic_ns()
        proof=state.proof
        if proof is None:
            proof=measurements.record(index,renderer,bound,arrival,ready,stop/1e9,start,
                                      [*outer,stop,time.monotonic_ns()])
            proof['interrupted_cpu']=list(renderer.cpu.samples)
            # The trailing stamp is an abort, not a completed grade.
            proof['interrupted_s']=proof.pop('graded_s')
        row=state.row or {}
        events=row.get('observations',bound.events)
        last=bound.undispatched or (events[-1] if events else {})
        summary=dict(ordinal=index,error=type(exc).__name__,reason='interrupted',cold=slot['cold'],
                     failure_phase=last.get('failure_phase',state.phase),credit=0,
                     grade_credit=False,quality_eligible=False,attempted=len(events),
                     completed_calls=sum(e.get('tool_count',0) for e in events if not e['error']),
                     elapsed_s=stop/1e9-(start if slot['cold'] else arrival),fixture=owner.offline)
        c.report['terminal_attempt']=summary
        # Never serialize exception messages, untrusted bodies or tool arguments.
        durable(folder/name,dict(summary=summary,proof=proof,temperature=frame,
                observations=events,undispatched=bound.undispatched,slot_sha256=digest(slot),
                earlier_rows_sha256=sha(folder/'tasks.jsonl'),trace_offset=offset))
        extra=f'terminal-{index}-native.json'
        durable(folder/extra,dict(ordinal=index,terminal_sha256=sha(folder/name),
                quality_eligible=False,native=_native(bound,offset,events)))
        if not owner.offline:
            c.bind(name,extra,'tasks.jsonl','measurements.jsonl')
        raise
