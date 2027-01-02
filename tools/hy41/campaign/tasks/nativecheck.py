#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Replay existing counter receipts. Legacy unbound rows can only test line formats."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
from common import BUCKET, canonical, live, require, sha, write
from capture import records
from evidence import parse_traces
from measure import counters, proposals, trace_slice


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('counter mismatch accepted')


def replay(log, arm):
    native = list(records(log, arm))
    wire = parse_traces(log, False, arm)
    require([row['case'] for row in native] == list(wire), 'archive case mismatch')
    for row in native:
        proof = wire[row['case']]
        for key in ('begin','rows','end','copy_sha256','proposal_counts','event_sha256'):
            require(canonical(row[key]) == canonical(proof[key]), 'counter collectors disagree')
    return native


def legacy(path):
    log = path.read_text()
    require('HY41V2 END' not in log, 'unexpected modern archive')
    reject(lambda:counters(log))
    lines = Counter()
    for line in log.splitlines():
        for label,pat in [('ROWS',proposals.ROWS),('MEASURED SPEC',proposals.SPEC),
                          ('MEASURED DRAFT',proposals.DRAFT),('MEASURED SKIP',proposals.SKIP),
                          ('MEASURED COPY',proposals.COPY)]:
            if line.startswith(label+' entry '):
                require(pat.fullmatch(line),'unexpected legacy counter format')
                lines[label] += 1
    require(lines['ROWS'] == lines['MEASURED SPEC'] == lines['MEASURED SKIP']
            == lines['MEASURED COPY'] > 0 and lines['MEASURED DRAFT'] > 0,
            'missing legacy records')
    return dict(name=path.name,sha256=sha(path),recognized_lines=dict(lines),
                native_trace_present=False,admissible=False)


def faults(log, arm, folder):
    lines = log.splitlines(True)
    rows, spec, skip, copy = (next(x for x in lines if x.startswith(prefix)) for prefix in
             ('ROWS entry','MEASURED SPEC entry','MEASURED SKIP entry','MEASURED COPY entry'))
    alternatives = [log.replace(line,'',1) for line in (rows,spec,skip,copy)]
    alternatives += [log.replace(line,line*2,1) for line in (rows,spec,skip,copy)]
    alternatives += [log.replace('11 new tokens','10 new tokens',1),
                     log.replace('11 tokens in 11 rounds','11 tokens in 12 rounds',1),
                     log.replace('11 0 0 0','10 1 0 0',1),
                     log.replace('computed: 0 0 0','computed: 1 0 0',1),
                     log.replace('0 of 11 rounds','1 of 11 rounds',1),
                     log.replace(copy,'',1)+copy, log.replace(skip,skip.replace(arm,'wrong'),1),
                     log.replace(copy,copy.replace('case ask-','case other-'),1),
                     log[:log.index(copy)]+copy.rstrip(),log+rows]
    for altered in alternatives:
        require(altered != log,'missing archival fault target')
        reject(lambda:list(records(altered,arm)))
        reject(lambda:parse_traces(altered,False,arm))
    # A legitimate END may arrive before the full native trailer.
    with tempfile.TemporaryDirectory(dir=folder) as directory:
        path = Path(directory)/'trailer.log'
        path.write_text('earlier request\n'+log[:log.index(copy)]+copy.rstrip())
        c = SimpleNamespace(log=path, end=time.monotonic()+3,server=SimpleNamespace(poll=lambda:None))
        def finish():
            with path.open('a') as f:
                print(file=f)
        worker = threading.Timer(.08,finish)
        worker.start()
        partial = trace_slice(c,len(b'earlier request\n'),1)
        worker.join(timeout=1)
        require(partial.endswith(copy) and len(replay(partial,arm))==1,'delayed COPY not preserved')
    return 2*len(alternatives)


def speculative():
    # Entirely synthetic, including the trace. Do not invent a missing END for an old log.
    arm = 'fixture@k4@spec8hsjkw@copy@test'
    label = 'synthetic-counter'
    entry = f'entry 0 {arm} case {label}:'
    log = f'HY41V2 BEGIN case={label} input=0000000000000000 prompt=6 context=262144 budget=7 kv=8 '
    log += 'drafts=1 reused=0 source=miss cache=off reset=1 detail=0\n'
    for pos in range(6,13):
        log += f'HY41V2 ROW case={label} at={pos} id=7 r0=3f800000:7 r1=00000000:40320 r2=00000000:80576\n'
    log += (f'HY41V2 END case={label} count=7 reason=length offered=5 taken=4\n'
            f'ROWS {entry} 6 new tokens in 2 passes, 5 drafts offered (0 spoiled on purpose), 4 taken, 0.0 us per token\n'
            f'MEASURED SPEC {entry} 6 tokens in 2 rounds, 0.0 us per token = 0.0 tok/s; '
            'accepted 2.000 of 2.500 drafts a round; rounds with 1/2/3/4 rows: 0 0 1 1; with 0/1/2/3 accepted: 0 0 2 0\n'
            f'MEASURED DRAFT entry 0 case {label}: 1 steps, us min 0, 10% 0, median 0, 90% 0, max 0; '
            '0 steps more than 100 us over the median add 0.0 ms, in 0 of them the host work beside it ended last; '
            'doorbells that found a card\'s queue empty: 0.00 a step\n'
            f'MEASURED DRAFT long step entry 0 case {label} position 6: 0 us, host work beside it until 0, cards seen done at 0 0 0\n'
            f'MEASURED SKIP {entry} draft steps with 1/2/3 slots computed: 0 0 1\n'
            f'MEASURED COPY {entry} 1 of 2 rounds without a draft step, 2 of 2 copied tokens right\n')
    trial, = replay(log,arm)
    counter = trial['proposal_counts']
    require(counter['copy_taken']==counter['copy_offered']==2 and counter['model_taken']==2
            and counter['model_offered']==3 and counter['rounds']==2 and counter['draft_steps']==1,
            'mixed-source accounting')
    changes = [('1 steps','2 steps'),('computed: 0 0 1','computed: 0 0 0'),
               ('computed: 0 0 1','computed: 1 0 0'),('2 of 2 copied','2 of 1 copied'),
               ('2 of 2 copied','3 of 2 copied'),('1 of 2 rounds','0 of 2 rounds'),
               ('1 of 2 rounds','2 of 2 rounds'),('drafts=1','drafts=0'),
               ('0 0 2 0','1 0 1 0'),('0 0 1 1','0 0 2 0'),('MEASURED DRAFT','dropped'),
               ('MEASURED DRAFT long step','dropped'),('position 6:','position wrong:')]
    for old,new in changes:
        bad = log.replace(old,new,1)
        reject(lambda:list(records(bad,arm)))
        reject(lambda:parse_traces(bad,False,arm))
    return len(changes)*2


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--out',type=Path,required=True)
    out = parser.parse_args().out
    require(out.resolve().is_relative_to(live.ROOT.resolve()),'bulk output required')
    arm = (BUCKET/'raw5/build/engines/hy41/arm.txt').read_text().strip()
    archives = []
    for name in ('tiny1','r2633a','r2633b','r3497a','r3497b','n8stock'):
        path = BUCKET/name/'server.log'
        log = path.read_text()
        trials = replay(log,arm)
        require(all(not r['begin']['drafts'] and not r['end']['offered'] for r in trials),
                'different raw archive')
        archives.append(dict(name=name, sha256=sha(path), turns=len(trials),
            counts=sum(bool(t['proposal_counts']) for t in trials)))
    result = dict(status='PASS',scope='historical CPU replay and synthetic tests',
                  modern=archives, legacy=[legacy(live.PROJECT/'long-context-plan/results'/name)
                    for name in ('1048576-overlay.server','262144-stock.server')],
                  archive_mutations_rejected=faults(log,arm,out.parent),
                  synthetic_mutations_rejected=speculative(),new_model_measurements=0,promotion=False)
    write(out,result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
