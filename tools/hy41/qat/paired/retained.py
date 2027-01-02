#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Revalidate a drained stock control, private teacher and stock rollback. CPU only."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import stat
from types import SimpleNamespace

import collector
from teacher import (ARCHIVE,CORPUS,FILES,PROOF,ROLES,
                     case,check_pack,checked,live,release,require,roster,same,sha,strict_json)
from collector import REQUIRED
from install import B
import transcript


def inventory(out):
    require(out.resolve()==out and out.stat().st_uid==os.getuid() and stat.S_IMODE(out.stat().st_mode)==0o700,
            "unsafe receipt directory")
    actual={}
    for path in out.iterdir():
        st=path.lstat()
        require(st.st_uid==os.getuid() and stat.S_ISREG(st.st_mode) and not st.st_mode&0o022 and
                st.st_nlink==1 and st.st_size<=(260<<20),"unsafe evidence file")
        if path.name!="live.json":
            actual[path.name]=sha(path)
    require(set(actual)==set(REQUIRED)|{"job.json","server.log"},"missing or unexpected evidence")
    return actual


def reconstruct(out,r,turn,role,root):
    """Pure archived verification. The live pack is used only as a manifest key prefix."""
    pkg=ARCHIVE/release(role)
    check_pack(pkg,role,r["pack"])
    require("shutdown_errors" not in r and "error" not in r and r["drained"] is True and
            type(r["server_rc"]) is int and r["server_rc"]==0 and r["status"]=="OBSERVATION_ONLY" and
            type(r["native_count"]) is int and r["native_count"]==1 and
            same(r["evidence_sha256"],inventory(out)) and
            r["evidence_sha256"]["server.log"]==r["server_sha256"],"incomplete teacher receipt")
    cmd=r["command"]
    require(type(cmd) is list and len(cmd)==12 and all(type(k) is str for k in cmd),"invalid command")
    seconds,port=int(cmd[2]),int(cmd[6])
    require(180<=seconds<=21600 and 0<port<=65535 and
            cmd==[str(live.PROJECT/"card.sh"),"live",str(seconds),"30","--",str(live.PACK/"serve.sh"),
                  str(port),"262144","--stock","--reset-far-padding","--trace-committed","1"],
            "unapproved teacher command")
    log=checked(out/"server.log",r["server_sha256"]).decode()
    a=SimpleNamespace(out=out,pin=r["pack"],seconds=seconds,ctx=262144,stage="protocol",reset=True,
                      stock=True,overlay=False,trace=1,prefix_ram=False,role=role,name=turn.label,
                      sources=collector.sources(turn.label))
    c=SimpleNamespace(a=a,port=port,report=deepcopy(r),frozen_files=r["receipt_sha256"],
                      frozen_copy=live.proposals.parse(log),frozen_events=r["event_sha256"],trace_count=1,
                      started_ns=r["client_started_ns"],started_epoch_ns=r["client_started_epoch_ns"],
                      _source_sha=live.SOURCE_SHA)
    source=live.attest.manifest(c,live.PROJECT,pkg,live.HERE)
    original={str(live.PACK/Path(k).relative_to(pkg)) if Path(k).is_relative_to(pkg) else k:v
              for k,v in source.items()}
    require(original==r["input_hashes"],"historical pack or collector changed")
    transcript.snapshot(c,log,pkg,live.HERE)
    live.attest.telemetry(c.report,log)
    collector.closed(c,role,turn,log,root)
    require(same(c.report,r) and same(r["evidence_sha256"],inventory(out)),"receipt failed revalidation")
    return r


def retained(out,pin,name,role):
    require(out.parent==B and out.resolve()==out and re.fullmatch("[a-z0-9][a-z0-9_-]{1,63}",out.name),
            "unregistered result root")
    receipt=out/"live.json"
    r=strict_json(checked(receipt,pin))
    reconstruct(out,r,case(name),role,FILES)
    require(sha(receipt)==pin,"receipt changed during verification")
    return r


def match(reports):
    require(len(reports)==3 and tuple(r["role"] for r in reports)==ROLES and
            len({r["job"] for r in reports})==3,"three independent ordered leases required")
    base=reports[0]
    require(len({r["attempts"][0]["response_id"] for r in reports})==3,"reused HTTP identity")
    for left,right in zip(reports,reports[1:]):
        require(left["boot"]==right["boot"] and left["final_ns"]<right["client_started_ns"] and
                left["ledger_row"]["changed"]<=right["ledger_row"]["created"],"invalid rollback order")
    fields=("label","prompt","sha256","input","drafts","cache","budget","ids","eos","usage","finish",
            "text_sha256","native_case","all_rank_digest")
    def selected(r):
        return {k:r["attempts"][0][k] for k in fields}
    for r in reports:
        require(r["case"]==base["case"] and r["request"]==base["request"] and
                r["corpus"]==CORPUS and r["packages"]==PROOF and
                same(r["event_sha256"],base["event_sha256"]) and
                same(selected(r),selected(base)),"target rank bits, output or rollback differ")
    require(reports[0]["attempts"][0]["teacher"] is None and
            reports[2]["attempts"][0]["teacher"] is None and
            reports[1]["attempts"][0]["teacher"]["job"]==reports[1]["job"],"wrong producer")
    return dict(case=base["case"],request=base["request"],control=base["pack"],
                capture=reports[1]["pack"],rollback=reports[2]["pack"],
                turns=[r["job"] for r in reports],event_sha256=base["event_sha256"],
                target=selected(base),teacher=reports[1]["attempts"][0]["teacher"])


def triplet(name,inputs):
    require(len(inputs)==3,"one explicit digest per lease required")
    records=[retained(Path(path),pin,name,role) for role,(path,pin) in zip(ROLES,inputs,strict=True)]
    proof=match(records)
    proof.update(inputs=inputs,packages=PROOF,corpus=CORPUS,status="PENDING_INDEPENDENT_REVIEW")
    return proof


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--case",required=True,choices=tuple(roster()))
    for role in ROLES:
        p.add_argument("--"+role,nargs=2,required=True,metavar=("DIR","LIVE_JSON_SHA256"))
    args=p.parse_args()
    print(json.dumps(triplet(args.case,[getattr(args,role) for role in ROLES]),sort_keys=True,allow_nan=False))
