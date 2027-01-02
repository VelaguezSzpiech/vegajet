# SPDX-License-Identifier: AGPL-3.0-only
"""Terminate one foreground certification service, then prove broker drain."""
import json
import os
import re
import signal
import subprocess
import time

def strict_json(data):
    """Keep receipts unambiguous at every nesting level, including broker JSON."""
    def unique(items):
        obj={}
        for key,val in items:
            if key in obj:raise ValueError('duplicate evidence key '+key)
            obj[key]=val
        return obj
    def finite(text):
        v=float(text)
        if not -float('inf')<v<float('inf'):raise ValueError('nonfinite evidence value')
        return v
    if isinstance(data,bytes):data=data.decode('utf-8')
    return json.loads(data,object_pairs_hook=unique,parse_float=finite,parse_constant=finite)

def failure(report,stage,reason):
    report['status']='INCOMPLETE'
    report.setdefault('shutdown_errors',[]).append({'stage':stage,'detail':str(reason)})
    report.setdefault('error','unclean certification shutdown')

def belongs(row,job,seconds):
    return (type(row) is dict and row.get('id')==job and row.get('purpose')=='hy41-live'
        and row.get('op')=='run' and row.get('state')=='drained'
        and all(type(row.get(k)) is int and row[k]==v for k,v in
            [('mask',7),('uid',os.getuid()),('max_sec',seconds)])
        and type(row.get('cards')) is list and all(type(n) is int for n in row['cards'])
        and row['cards']==[0,1,2])

def finish(c,pack,writer):
    report=c.report
    job=report.get('job')
    if not isinstance(job,str) or not re.fullmatch('[a-f0-9]{32}',job):job=None
    try:
        log=c.log.read_text(errors='replace')
        launch,=[strict_json(line[len('HY41 live '):]) for line in log.splitlines() if line.startswith('HY41 live ')]
        entry=launch['job']
        if not re.fullmatch('[a-f0-9]{32}',entry) or job and job!=entry:
            raise ValueError('invalid server identity')
        job=entry
    except Exception as e:
        failure(report,'get reservation identity',e)
    # Attempt the job-scoped shutdown even if parsing the final log failed
    # after we had verifiable READY. Do not lose an earlier exception.
    if job is not None:
        try:
            if c.server.poll() is None:
                marker=pack/('shutdown.'+job)
                with marker.open('x') as out:print(c.a.out,file=out)
                c.server.wait(timeout=30)
        except Exception as e:
            failure(report,'graceful shutdown',e)
    try:
        if c.server.poll() is None:
            failure(report,'cancellation','attached wrapper still running')
            try:os.killpg(c.server.pid,signal.SIGINT)
            except ProcessLookupError:pass
    except Exception as e:
        failure(report,'interrupt attached launcher',e)
    try:report['server_rc']=c.server.wait(timeout=100)
    except Exception as e:failure(report,'reap attached launcher',e)
    # Reconciliation must still happen on all preceding failure paths.
    report['drained']=False
    if job is None:
        failure(report,'verify drain','unknown lease')
        return
    deadline=time.monotonic()+60
    for _ in range(60):
        try:
            ledger=strict_json(subprocess.check_output(['gpuq','ledger'],timeout=10))
            matches=[row for row in ledger['jobs'] if row.get('id')==job]
            if len(matches)==1 and matches[0]['state']=='drained':
                row=matches[0]
                report['drained']=belongs(row,job,c.a.seconds)
                try:
                    writer(c.a.out/'job.json',row)
                    report['ledger_row']=row
                except Exception as e:failure(report,'save ledger',e)
                break
        except Exception as e:
            failure(report,'read ledger',e)
            # Retry a transient broker failure. The attempt stays ineligible.
            if len(report['shutdown_errors'])>=5:break
        if time.monotonic()>=deadline:break
        time.sleep(1)
    if not report['drained'] or report.get('job')!=job:
        failure(report,'verify drain','exact owned lease drain unverified')
