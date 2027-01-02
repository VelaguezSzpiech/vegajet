# SPDX-License-Identifier: AGPL-3.0-only
"""Bind a stock teacher's native rows to exactly one registered API turn."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import stat
import struct
import sys

from install import HERE,BASE,PILOT,CORPUS,checked,require,roster
from packages import PAIRED,REFERENCE,ROOT,ADAPTER,expected,sha

HY=HERE.parents[1]
sys.path[:0]=[str(HERE.parent),str(HY/"campaign"),str(HY/"reading/final")]
import collect as raw
import live
from transcript import digest_trace,same
from drain import strict_json
import proposals
from cases import Case
import export as dataset

ARCHIVE=ROOT/"packages-a1"
PROOF="231f09b4d480076f16794ec77ec35dde0df4768aec93dc628316da9cf4d2afda"
PACKS=json.loads(checked(ARCHIVE/"proof.json",PROOF))["receipts"]
FILES=Path("/srv/dev-bulk/datasets/torchspec/hy41-q07-1229-1229")
ARM=checked(BASE/"arm.txt","d5b6b2f3808754feca21fb40aa0dc57030a6b501f46aa569d459b614764a8bb6").decode().strip()
REGISTER=dict(base="e036f983a73e4b892e2aea9791804e903fc99fa47e5bef047869091ccce9a137",
              per_rank=197,d02=False)
STOPS=[120025,120000]
ROLES=("control","capture","rollback")
EXPORT="6d6575454f0c1e19259f5b95a471e82d01270c343f74ef7eb807e096d9070f65"
require(Path(dataset.__file__).resolve()==HERE.parent/"export.py" and sha(HERE.parent/"export.py")==EXPORT,
        "unrecognized exporter")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def release(role):
    require(role in ROLES,"unrecognized private role")
    return "control" if role=="rollback" else role


def check_pack(pack,role,pin,*,acquisition=False):
    info=PACKS[release(role)]
    require(pin==info["pack"]==sha(pack/"live.sha256") and pack.resolve()==pack and
            pack.stat().st_uid==os.getuid() and pack.stat().st_mode&0o077==0,"wrong package")
    # Drain creates shutdown.<owned job> beside live.sha256. Never activate
    # the 0500 reference itself. Only a separate 0700 root may be acquired.
    mode=stat.S_IMODE(pack.stat().st_mode)
    if acquisition:
        require(mode==0o700 and os.access(pack,os.R_OK|os.W_OK|os.X_OK,effective_ids=True)
                and not (os.statvfs(pack).f_flag & os.ST_RDONLY) and
                not pack.is_relative_to(ARCHIVE),"teacher stage cannot publish a shutdown marker")
    else:
        require(mode==0o500,"mutable archive")
    wanted,runtime=expected(info["host"])
    require(runtime==info["runtime"] and wanted["build/engines/hy41/hy41_serve.py"]==ADAPTER and
            wanted["build/engines/hy41/guarded.py"]==PAIRED==live.attest.PAIRED_GUARD,"package drift")
    actual={}
    for path in pack.rglob("*"):
        st=path.lstat()
        require(st.st_uid==os.getuid() and not st.st_mode&0o022 and
                (stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode) and st.st_nlink==1),
                "unsafe private package member")
        if stat.S_ISREG(st.st_mode):
            key=str(path.relative_to(pack))
            marker=acquisition and re.fullmatch(r"shutdown\.[a-f0-9]{32}",key)
            require(marker or not st.st_mode&0o222,"mutable teacher member")
            if key!="live.sha256" and not marker:
                actual[key]=sha(path)
        else:
            require(not st.st_mode&0o222,"mutable teacher subdirectory")
    require(actual==wanted,"package inventory differs from 6n and approved private changes")
    return info


def case(name):
    fields=roster()
    require(name in fields,"unregistered or held-out teacher request")
    data=checked(PILOT/name.split("-")[1]/name/"request",fields[name]).split()
    ids=tuple(map(int,data[2:]))
    return Case("q07",name,ids,False,"off",192)


def trajectory(log,turn):
    key="ask-"+turn.label
    traces=live.read_trace(log.splitlines(keepends=True))
    require(list(traces)==[key],"missing, duplicate or unbound teacher generation")
    trace=traces[key]
    made=[r["id"] for r in trace["rows"]]
    require(9<=len(made)<=192 and trace["reader"] is None and not trace["tiles"] and
            not trace["selections"],"short completion or unexpected reader")
    require(trace["begin"]==dict(input=turn.identity()["input"],prompt=len(turn.prompt),context=262144,
            budget=192,kv=8,drafts=0,reused=0,source="miss",cache="off",reset=1,detail=0),
            "teacher contract drift")
    lines=dataset.validate_trace(log,turn.label,list(turn.prompt),made,192,262144,STOPS)
    require(log.count("HY41V2")==len(lines) and all(line+"\n" in log for line in lines),
            "unterminated or additional trace material")
    return key,trace


def data_owner(root,job,role):
    require(re.fullmatch("[a-f0-9]{32}",job),"noncanonical job")
    if release(role)=="control":
        require(not os.path.lexists(root/job),"capture from control or rollback")
        return
    for p in (root.parent,root,root/job):
        st=p.lstat()
        require(p.resolve()==p and st.st_uid==os.getuid() and stat.S_ISDIR(st.st_mode)
                and stat.S_IMODE(st.st_mode)==0o700,"unsafe private teacher directory")
    require({p.name for p in (root/job).iterdir()}=={"rows.hq07"},"partial or extra teacher data")


def checked_rows(path,pin,size):
    def identity(st):
        return st.st_dev,st.st_ino,st.st_mode,st.st_uid,st.st_size,st.st_nlink,st.st_ctime_ns,st.st_mtime_ns
    st=path.lstat()
    require(path.resolve()==path and stat.S_ISREG(st.st_mode) and st.st_nlink==1 and st.st_size==size
            and st.st_uid==os.getuid() and stat.S_IMODE(st.st_mode)==0o400,"unsafe teacher data file")
    with open(path,"rb",opener=lambda n,f:os.open(n,f|os.O_NOFOLLOW|os.O_NONBLOCK)) as src:
        require(identity(st)==identity(os.fstat(src.fileno())),"teacher file replaced")
        data=src.read(size+1)
        require(identity(st)==identity(os.fstat(src.fileno()))==identity(path.lstat()),
                "teacher file changed during verification")
    require(len(data)==size and digest(data)==pin,"changed teacher data")
    return data


def bind_frames(log,turn,trace,job,role,root):
    data_owner(root,job,role)
    if release(role)=="control":
        require("HY41Q07" not in log,"unexpected capture marker")
        return None
    ids=[row["id"] for row in trace["rows"]]
    count=len(turn.prompt)+len(ids)-1
    size=24+count*dataset.FRAME.itemsize
    key="ask-"+turn.label
    line=f"HY41Q07 case={key} job={job} frames={count} bytes={size} sha256="
    entries=list(re.finditer("^"+re.escape(line)+r"([0-9a-f]{64})\n",log,re.M))
    require(len(entries)==log.count("HY41Q07")==1 and log.index("HY41V2 END ")<
            entries[0].start()<log.index("ROWS entry 0 "),"missing, late or unbound teacher commit")
    pin=entries[0][1]
    data=checked_rows(root/job/"rows.hq07",pin,size)
    require(struct.unpack_from("<4s5I",data)==(b"HQ07",1,len(turn.prompt),len(ids),ids[-1],192),
            "teacher header mismatch")
    np=dataset.np
    frames=np.frombuffer(data,dataset.FRAME,offset=24)
    require(len(frames)==count and np.array_equal(frames["pos"],np.arange(count)) and
            frames["token"].tolist()==list(turn.prompt)+ids[:-1],"off-by-one teacher labels")
    for bank in (frames["dense"],frames["kv"]):
        require(np.isfinite(bank).all() and np.any(bank!=0,axis=-1).all(),"invalid or empty teacher plane")
        for i in range(bank.shape[1]):
            for j in range(i):
                require(np.any(bank[:,i]!=bank[:,j],axis=-1).all(),"duplicate teacher layer in one frame")
    data_owner(root,job,role)
    return dict(job=job,rows=count,bytes=size,sha256=pin)


def terminal(log,turn,trace):
    key="ask-"+turn.label
    ids=[row["id"] for row in trace["rows"]]
    n=len(turn.prompt)
    count=(n+len(ids)-1)*3
    finished=f"case {key}: {n} tokens in, out: "+" ".join(map(str,ids))
    require([line for line in log.splitlines() if line.startswith("case ")]==[finished] and
            log.count("BITS entry ")==1,"missing or additional native response")
    field=rf"^BITS entry 0 case {re.escape(key)}: {count} best logits, hash ([a-f0-9]{{16}})\n"
    bits=re.search(field,log,re.M)
    require(bits and log.index("HY41V2 END ")<log.index("MEASURED COPY entry ")<
            log.index("\n"+finished+"\n")<bits.start(),"malformed or late native output")
    if "HY41 shutdown " in log:
        require(bits.end()<=log.index("HY41 shutdown "),"unclosed turn at shutdown")
    return dict(words=count,hash=bits[1])


def evaluate(log,turn,job,role,reply,root):
    key,trace=trajectory(log,turn)
    counters=proposals.parse(log)
    require(list(counters)==[key],"missing or extra teacher counters")
    counter=counters[key]
    row=raw.wire(turn,trace,reply,counter,ARM)
    require(row["timings"]["drafts_offered"]==row["timings"]["drafts_taken"]==0 and
            counter["copy_rounds"]==counter.get("steps",0)==sum(counter["slots"])==0,
            "nonzero speculative work")
    proof=bind_frames(log,turn,trace,job,role,root)
    row.update(native_case=key,teacher=proof,all_rank_digest=terminal(log,turn,trace))
    return row,{key:digest_trace(trace)},counters
