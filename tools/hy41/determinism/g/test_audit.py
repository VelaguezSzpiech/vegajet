#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Isolated synthetic records for the offline G audit, removed on exit."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import audit
from test_driver import Client
import driver
from turns import prepare
from canary import sha
from compare import require


def main(project,build):
    seq=prepare(project,build,'all')
    with tempfile.TemporaryDirectory() as d:
        out=Path(d)
        client=Client(out,seq,True,None,build)
        with patch.object(driver,'prepare',return_value=seq),redirect_stdout(StringIO()):
            driver.run_turns(client,project,build)
        report=client.report
        traces=driver.read_g_trace(client.log.read_text())
        raw=client.log.read_text()
        line=next(s for s in raw.splitlines(True) if s.startswith('BITS entry'))
        for changed in [raw+line,raw.replace(line,'',1)+line,
                        raw.replace(line,line.replace('entry 0','entry 1'),1),
                        raw.replace(line,line.replace('case ask-','case other-'),1)]:
            try:
                audit.bits(changed,traces)
            except ValueError:
                continue
            raise ValueError('legacy receipt chronology accepted')
        with client.log.open('a') as log:
            print('HY41 shutdown cpu-fixture requested\nHY41 final {}\naddress check: 1 launches PASS',file=log)
            print('engine ended with 0\npeak HBM, junction, VrMem1 raw [55, 63, 117]',file=log)
        report.update(job='cpu-fixture',server_rc=0,stock=True,trace=2,context=262144,
                      launch=dict(host=sha(build/'hy41_flash')),reset=True,drained=True,
                      server_sha256=sha(client.log),peaks=[55,63,117],status='COLLECTED')
        (out/'live.json').write_text(json.dumps(report))
        result=audit.analyze([out],project,build)
        require(result['all_compared_pairs_match'] and result['all_replicas_match'] and
                result['observed'][0]['restored_rows']==11008,'bad reconciliation')
        client.log.write_text(client.log.read_text().replace('21 best logits','24 best logits',1))
        report['server_sha256']=sha(client.log)
        (out/'live.json').write_text(json.dumps(report))
        try:
            audit.analyze([out],project,build)
        except ValueError as exc:
            require(str(exc)=='legacy rank hash mismatch','wrong corruption check')
        else:
            raise ValueError('legacy count corruption accepted')
    print('PASS synthetic 27-turn G audit, legacy digest, chronology, orphans and corruption rejection')


if __name__=='__main__':
    main(*[Path(p).resolve() for p in sys.argv[1:]])
