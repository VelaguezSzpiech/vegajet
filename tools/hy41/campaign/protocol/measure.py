# SPDX-License-Identifier: AGPL-3.0-only
"""Collect complete native records from a bounded log slice after each HTTP batch."""
import re
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import proposals
from compare import require


def trace_slice(c, offset, expected):
    """Wait for trailing SKIP and COPY after END without rereading the entire run."""
    deadline = min(c.end, time.monotonic()+3)
    with c.log.open('rb') as f:
        f.seek(offset)
        data = b''
        while True:
            data += f.read()
            complete = data[:data.rfind(b'\n')+1]
            ends = re.findall(rb'^HY41V2 END .*? count=(\d+) reason=(\S+)',complete,re.M)
            required = sum(int(n)>1 for n,_ in ends)
            if (len(ends)>=expected and complete.count(b'HY41V2 BEGIN ') == len(ends)
                    and complete.count(b'MEASURED COPY entry')>=required
                    and complete.count(b'MEASURED SKIP entry')>=required):
                return complete.decode()
            require(time.monotonic() < deadline and c.server.poll() is None,
                    'incomplete trace, SKIP or COPY counters')
            time.sleep(.025)


def bind_counter(row, counter, arm, *, failed_prefill=False):
    """Bind the speculative slots to this turn, keeping cancelled work uncredited."""
    end = row['end']
    require((counter is not None)==(end['count']>1), 'missing or unexpected proposal counters')
    row['counter'] = counter
    row['copy_sha256'] = counter['sha256'] if counter else None
    row['proposal_counts'] = None
    if counter is not None:
        require(counter['arm']==arm and len(counter['slots'])==3, 'wrong arm or slot bins')
    if failed_prefill and not end['count']:
        require(end['reason']=='cancelled' and not row['rows'] and end['offered']==end['taken']==0,
                'zero-commit evidence must be a prefill cancellation')
        return
    require(end['count'] > 0, 'no first commit in diagnostic trace')
    tm = dict(rounds=end['count']-end['taken']-1,drafts_taken=end['taken'],drafts_offered=end['offered'])
    source = proposals.validate(row,tm,counter,arm)
    if source is not None and end['reason'] != 'cancelled':
        row['proposal_counts'] = dict(source, rounds=counter['rounds'],
            draft_steps=counter.get('steps',0), width_hist=counter['spec'][2:6],
            taken_hist=counter['spec'][6:], receipt_sha256=counter['sha256'])


def counters(log):
    """Include truncated receipts at EOF in the checks even when no COPY follows."""
    seen = proposals.parse(log)
    lines = [line for line in log.splitlines(True) if line.startswith(
        ('ROWS entry','MEASURED SPEC entry','MEASURED DRAFT','MEASURED SKIP','MEASURED COPY'))]
    require(all(line.endswith('\n') for line in lines)
            and len(lines) == 4*len(seen)+sum(1+min(c['steps'],5) for c in seen.values() if 'steps' in c),
            'truncated or extraneous proposal receipt')
    return seen
