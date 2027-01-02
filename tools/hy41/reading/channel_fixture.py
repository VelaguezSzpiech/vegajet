# SPDX-License-Identifier: AGPL-3.0-only
"""In-memory channel fixtures. Never call serve, channel, supervise or telemetry.read."""
import hashlib
import importlib.util
import io
import json
import re
from functools import lru_cache
from pathlib import Path

HERE=Path(__file__).resolve().parent
SPEC=importlib.util.spec_from_file_location("hy41_cpu_fixture_supervisor",HERE.parent/"campaign/server.py")
supervisor=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(supervisor)
OFFSET=1_700_000_000_000_000_000


def clock(first,stamp,last,*,timed=False):
    start=first-2_000_000
    base=dict(client_started_ns=start,client_started_epoch_ns=OFFSET+start,client_started_s=start/1e9)
    ready=dict(**base,ready_ns=stamp,ready_epoch_ns=OFFSET+stamp,ready_seconds=(stamp-start)/1e9,
               health_observed_ns=stamp)
    if timed:
        ready["submitted_ns"]=first-1_000_000
    lease=dict(created=(first+OFFSET)//10**9,changed=(last+OFFSET)//10**9,wait=30)
    return base,ready,lease


def finish(report,last):
    final=last+1_000_000
    report.update(final_ns=final,wall=(final-report['client_started_ns'])/1e9)


@lru_cache(maxsize=1)
def loader_lines():
    """Pinned historical loader output for synthetic CPU controls only."""
    data=Path("/srv/dev-bulk/builds/hy41/cert-1229-1229/dfly6k1/server.log").read_bytes()
    if hashlib.sha256(data).hexdigest()!="4d89d8837bca838644e42aba1f79ef19ad9e7ce606b28849a7ff82e4c4bba9d0":
        raise ValueError("unexpected historical loader fixture")
    (m,)=re.finditer(rb"^HY41 channel [0-9a-f]{32} stderr ([0-9]+) ([0-9a-f]{64})\n",data,re.M)
    stderr=data[m.end():m.end()+int(m[1])]
    if hashlib.sha256(stderr).hexdigest().encode()!=m[2]:
        raise ValueError("historical attachment disagreement")
    body=b"".join(row for row in stderr.splitlines(keepends=True) if row.startswith(b"[vegajet::kfd]"))
    if body.count(b"\n")!=593 or body.count(b"hsaco manifest ok:")!=591:
        raise ValueError("incomplete historical loader rows")
    return body


def split_message(errors,body):
    head=f"HY41NATIVE {len(body)} {hashlib.sha256(body).hexdigest()}\n"
    return "watcher trip 133 local stop 126\n"+errors+head+body.decode("ascii")


def extra_module(log,report,attest):
    """Negative for synthetic fixtures only. Re-sign both envelopes and summaries."""
    if report.get("synthetic_fixture") is not True:
        raise ValueError("synthetic fixture required")
    raw=log.encode()
    (m,)=(m for m in attest.CHANNEL.finditer(raw) if m[2]==b"stderr")
    end=m.end()+int(m[3])
    stderr=raw[m.end():end]
    child=attest.NATIVE.search(stderr)
    if not child or stderr[child.end():]!=loader_lines():
        raise ValueError("unexpected nested diagnostic")
    rows=loader_lines().splitlines(keepends=True)
    original=attest.KFD.fullmatch(rows[1].rstrip())
    extra=rows[1].replace(original[1],attest.DEEP_MODULE[0]).replace(original[2],attest.DEEP_MODULE[1])
    for i in (368,186,4):
        rows.insert(i,extra)
    body=b"".join(rows)
    sha=lambda data:hashlib.sha256(data).hexdigest()
    encoded=stderr[:child.start()]+f"HY41NATIVE {len(body)} {sha(body)}\n".encode()+body
    header=f"HY41 channel {report['job']} stderr {len(encoded)} {sha(encoded)}\n".encode()
    raw=raw[:m.start()]+header+encoded+raw[end:]
    report["child_diagnostics"]=dict(bytes=len(body),sha256=sha(body))
    report["observer_channels"]["stderr"]=dict(bytes=len(encoded),sha256=sha(encoded))
    report["loaded_modules"]=dict(base=attest.BASE_MODULES,per_rank=198,d02=True)
    report["selector"]="D02"
    report["server_sha256"]=report["evidence_sha256"]["server.log"]=sha(raw)
    return raw.decode()


def observer(ident,first,last,frame,peak,ready,attempts,*,timed=False,split=False):
    samples="".join("HY41 hardware "+json.dumps(frame(ts))+"\n"
                    for ts in range(first+1,last,1_000_000_000))
    ticks={ts:[*peak,0] for ts in (*range(first,last,200_000_000),last)}
    ticks[ready[4]]=ready[:4]
    for turn in attempts:
        ticks[turn["temperature"][4]]=turn["temperature"][:4]
    if timed:
        if ready[4]<first+4:
            raise ValueError("fixture requires separate startup and READY samples")
        ticks[first]=[50,55,110,0]
    errors=""
    for i,ts in enumerate(sorted(ticks)):
        errors+=f"HY41PULSE {i} {ts} {ts} "+" ".join(map(str,ticks[ts]))+"\n"
        if timed and i==0:
            errors+=f"HY41CHILD 0 {ts} {ts+1} {ts+2} 12345\n"
    errors+="peak HBM, junction, VrMem1 raw "+str(peak)+"\n"
    if split:
        if not timed:
            raise ValueError("split guard requires launch clock")
        errors=split_message(errors,loader_lines())
    return attach(ident,samples,errors)


def attach(ident,hardware,stderr):
    out=io.BytesIO()
    for channel,text in (("hardware",hardware),("stderr",stderr)):
        before=out.tell()
        raw=text.encode()
        supervisor.attach(ident,channel,io.BytesIO(raw),out)
        expected=(f"HY41 channel {ident} {channel} {len(raw)} "
                  f"{hashlib.sha256(raw).hexdigest()}\n").encode()+raw
        if out.getvalue()[before:]!=expected:
            raise ValueError("observer producer changed wire representation")
    return out.getvalue().decode()
