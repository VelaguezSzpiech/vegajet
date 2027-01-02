#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""One raw stock commit against the original TP3 cold control after power-off."""
import json
from pathlib import Path
import sys
import live
from live import require, Case, boundary, sha, read_trace, compare

ROOT=live.ROOT/'cert-1229-1229'
REF=ROOT/'tiny1'
REFERENCE='1e45e27e4a8963c0b1f5f3a8e06e726a65ecef4211483dd3938710ee9d0a5691'
SEAL='8807c1dab3452ad0a9ba4d9a2b08e88d0b4c87a6a06214ac0326f1024dde1f21'
PULSE_SEAL='094e43978b5203946a59e4fa79156d524ff843b8da5c65573bfde8371ad035e5'
CHANNEL_SEAL='b4dd9db2dfb9075ce5146b3f076a6e81e6a1401841c41b9db5d21ca984f29646'
TIMED_SEAL='1b549b9ef1877014a855568728276865d6fba61fcadf7521ca8116de3e54bd0c'
SPLIT_SEAL='75a1b4fbe87a56dbaa7023ac9aecbb6c75ec55194ebe943b6bb817a9f3634f74'
PAIRED_SEAL='c5f976dddd8a95e443c6fa1262bfb56312fc791ccb920f4545691b58191c969c'
CASE=Case('tiny','tiny',boundary(128),budget=1)


def reference():
    file=REF/'server.log'
    require(sha(file)==REFERENCE,'unrecognized cold control')
    with file.open() as f:
        control,=read_trace(f).values()
    require(control['begin']['input']==CASE.identity()['input']
            and [r['id'] for r in control['rows']]==[219],'cold control drift')
    return control


def main():
    parser=live.options(['postboot'])
    parser.add_argument('--live',action='store_true')
    a=parser.parse_args()
    require(a.ctx==262144 and not a.overlay and a.reset and a.trace==1
            and not a.prefix_ram and a.pin==sha(live.PACK/'live.sha256')
            and (a.pin==PAIRED_SEAL or (not a.live and a.pin in (SEAL,PULSE_SEAL,CHANNEL_SEAL,TIMED_SEAL,SPLIT_SEAL)))
            and 240<=a.seconds<=350,'only one sealed post-boot stock diagnostic')
    first=reference()
    a.sources=[Path(__file__).resolve(),REF/'server.log']
    if not a.live:
        print('OFFLINE',json.dumps(CASE.identity(),sort_keys=True),REFERENCE)
        return 0
    client=live.initialize(a)
    client.report.update(expected_turns=1,require_pairs=False,
                         reference_sha256=REFERENCE,preboot_job='50c7f4b85db044d986764a8217e48cf9')
    with client.opened():
        row=client.turn(CASE)
        with client.log.open() as f:
            actual,=read_trace(f).values()
        match=compare(first,actual,raw_off=True)
        client.report['preboot_alignment']=match
        require(match['diagnostic_match'] and row['ids']==[219],
                'pre- and post-boot raw stock disagreement')
    return int(client.report['status']!='OBSERVATION_ONLY')

if __name__=='__main__':
    sys.exit(main())
