#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Challenge the final answer after both authenticated tool calls, with fresh CPU controls."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'tasks'))
from check_collision import crossing
import offline
from common import BUCKET,localhost,strict_json,require,write
from collect import scores
from measurements import check
import natural


def challenge(folder,kind,cold):
    settings=offline.options(folder,'T02',count=1,cold=cold,task_id='pilot-tool-00')
    with crossing(kind,enabled=lambda:localhost.exchange.step==2):
        rows,_,_=offline.execute(settings)
    row,=rows
    proof=strict_json((folder/'measurements.jsonl').read_bytes())
    summary=scores(rows,0,offline=True)
    observed=row['observations']
    admitted=kind!='render'
    authenticated=kind=='verified'
    transport=kind in ('reset','read')
    require(row['status']=='timeout' and not row['solved'] and not row['passed'] and
            not row['final'] and row['calls']==2 and len(row['turns'])==3 and
            len(observed)==len(proof['sessions'])==2+int(admitted) and
            len(proof['renderer'])==3,'missing completed tools or failed answer')
    for before in observed[:2]:
        require(before['received'] and before['finish']=='tool_calls' and before['tool_count']==1
                and before['output_ids_sha256']==before['native_ids_sha256']
                and not before['error'],'unverified preceding tool')
    if admitted:
        final=observed[2]
        require(final['received'] is authenticated and row['discarded']==final['native_tokens'] and
                final['error']==('OSError' if transport else 'TimeoutError'),
                'contradictory final response')
        if authenticated:
            require(final['output_ids_sha256']==final['native_ids_sha256'] and
                    final['finish']=='stop' and not final['tool_count'],'unbound post-normalization timeout')
        if transport:
            require(final['deadline_collision']['phase']==('read' if kind=='read' else 'getresponse'),
                    'masked transport failure')
    else:
        require(row['discarded']==0,'render credited fabricated response')
    label='session' if authenticated else 'unverified-transport' if admitted else 'render'
    require(row['deadline_class']==label and summary['verified_timeouts']==int(authenticated)
            and summary['unverified_timeouts']==int(not authenticated)
            and summary['transport_errors']==int(transport),'wrong quality timeout provenance')
    check(row,proof)
    for split in ('pilot','confirmation'):
        report=dict(split=split,comparison='T02',count=120,regraded=120,missing=[],ordered_inputs=True,
                    statuses={'timeout':1},drift=[],input_collections=[dict(status='COLLECTED')],
                    transport_errors=summary['transport_errors'],unverified_timeouts=summary['unverified_timeouts'],
                    verified_timeouts=summary['verified_timeouts'],
                    natural=dict(complete=True,matched_cold=True,registered=dict(primary='tool'),
                                 solve=dict(tool=dict(delta=.5,ci95=[.2,.9]))))
        natural.verdict(report)
        require(report['eligible_for_confirmation'] is (authenticated and split=='pilot')
                and report['quality_gain'] is (authenticated and split=='confirmation') and not report['promotion'],
                'wrong quality veto')
    return dict(cold=cold,script=kind,verified_terminal=authenticated,submitted=admitted,
                observed_calls=2,authenticated_observations=2+int(authenticated),
                native_observations=len(observed),grade_credit=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--fault',choices=('verified','render','read','token','prompt','finish','real','reset'),required=True)
    p.add_argument('--cold',action='store_true')
    a=p.parse_args()
    require(a.out.resolve().is_relative_to((BUCKET/'tools').resolve()) and not a.out.exists(),
            'new CPU control path required')
    details=challenge(a.out,a.fault,a.cold)
    result=dict(status='PASS',scope='CPU scripted final answer after two tools',
                device_access=False,model_measurements=0,**details)
    write(a.out/'summary.json',result)
    print(json.dumps(result))
