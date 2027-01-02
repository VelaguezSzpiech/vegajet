#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Q07 restricted one-turn collector. The shared campaign owns all lease and safety checks."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import sys
import time

from teacher import (ARCHIVE,BASE,CORPUS,FILES,HERE,PACKS,PAIRED,PILOT,PROOF,REGISTER,ROLES,
                     case,check_pack,digest,evaluate,live,raw,release,require,roster,same,sha,
                     strict_json,trajectory)
from transcript import canonical
from canary import write

REQUIRED=("ready.frame","prequeue.json","plan.json","ready.json","request.json","wire.json","turn.json")
SCOPE="Private Q07 teacher observation. Requires separate control, capture, rollback and independent review."


def sources(name):
    folder=PILOT/name.split("-")[1]/name
    return [HERE/p for p in ("collector.py","teacher.py","packages.py","build.py","install.py","policy.py",
                             "binding.hpp")]+[HERE.parent/"capture.hpp",HERE.parent/"export.py",
               PILOT/"corpus.json",ARCHIVE/"proof.json",BASE/"arm.txt",BASE/"tokenizer.json",BASE/"hy41_text.py",
               *(folder/k for k in ("turn.txt","request","wire")),*raw.sources()]


def metadata(role,name,boot):
    require(re.fullmatch("[a-f0-9]{64}",boot),"invalid boot identity")
    return dict(variant="q07",role=role,case=name,scope=SCOPE,expected_turns=1,require_pairs=False,
                boot=boot,identity=PACKS[release(role)],corpus=CORPUS,request=roster()[name],packages=PROOF)


def check_scope(r,role,turn):
    info=PACKS[release(role)]
    expected=dict(**metadata(role,turn.label,r["boot"]),stage="protocol",pack=info["pack"],
                  context=262144,weight_kind="stock",stock=True,trace=1,reset=True,pairs=[])
    require(same({k:r[k] for k in expected},expected) and "selector" not in r and
            "decode_tag" not in r and r["launch"]["host"]==info["host"] and r["launch"]["job"]==r["job"],
            "unapproved teacher scope")


def credit(r):
    fields=("role","case","attempts","pairs","corpus","request","packages","identity","boot","scope","pack")
    return digest(canonical({k:r[k] for k in fields}).encode())


def closed(c,role,turn,log,root):
    r=c.report
    check_scope(r,role,turn)
    read=lambda tag:strict_json((c.a.out/tag).read_bytes())
    plan=read("plan.json")
    fields=metadata(role,turn.label,r["boot"])
    require(same({k:plan[k] for k in fields},fields) and plan["weight_kind"]=="stock" and
            same(plan["attempts"],[]) and same(plan["pairs"],[]) and plan["status"]=="INCOMPLETE" and
            "selector" not in plan and "decode_tag" not in plan,"teacher plan changed")
    require(r["guard_sha256"]==PAIRED and same(r["loaded_modules"],REGISTER),
            "different supervisor or non-base modules")
    require(c.trace_count==1 and len(r["attempts"])==1 and not r["pairs"],"wrong turn count")
    row=r["attempts"][0]
    require(same(turn.request(),read("request.json")),"detached request")
    obs,events,counters=evaluate(log,turn,r["job"],role,read("wire.json"),root)
    obs.update({k:row[k] for k in ("temperature","start","wall")})
    require(same(obs,row) and same(obs,read("turn.json")),"changed teacher observation")
    require(same(c.frozen_events,events) and same(c.frozen_copy,counters),"changed native evidence")
    require(set(c.frozen_files)==set(REQUIRED) and all((c.a.out/k).resolve()==c.a.out/k and
            sha(c.a.out/k)==v for k,v in c.frozen_files.items()),"changed evidence file")
    r.update(event_sha256=events,proposal_sha256={k:v["sha256"] for k,v in counters.items()},
             teacher_sha256=credit(r))
    return 1


class Campaign:
    def __init__(self,c,turn):
        self.c=c
        self.turn=turn
        self.role=c.a.role
        self.credit=None
        c.final_check=self.final_check
        boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        require(re.fullmatch(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}",boot),"missing boot evidence")
        c.report.update(metadata(self.role,turn.label,digest(boot.encode())))

    def save(self,name,body):
        write(self.c.a.out/name,body)
        self.c.bind(name)

    def run(self):
        c=self.c
        turn=self.turn
        check_scope(c.report,self.role,turn)
        require(not c.report["attempts"] and not self.credit and not c.trace_count and
                c.initial_pin==c.a.pin==sha(live.PACK/"live.sha256")==PACKS[release(self.role)]["pack"],
                "unbound private teacher dispatch")
        self.save("request.json",turn.request())
        frame=c.cool()
        require(c.end-time.monotonic()>len(turn.prompt)/110+turn.budget/30+10,"insufficient lease")
        start=time.monotonic()
        result=c.request("/v1/completions",turn.request())
        wall=time.monotonic()-start
        self.save("wire.json",result)
        # Native sends the API terminal before flushing measurement counters.
        # Require the final complete BITS receipt while still inside the lease.
        until=min(c.end,time.monotonic()+3)
        while True:
            data=c.log.read_bytes()
            if b"\nBITS entry 0 case " in data[:data.rfind(b"\n")+1]:
                break
            require(time.monotonic()<until,"missing complete teacher terminal")
            time.sleep(.01)
        log=data.decode()
        key,trace=trajectory(log,turn)
        c.remember(key,trace)
        obs,events,counters=evaluate(log,turn,c.report["job"],self.role,result,FILES)
        require(same(c.frozen_events,events) and same(c.frozen_copy,counters),"unexpected teacher work")
        obs.update(temperature=frame,start=start,wall=wall)
        self.save("turn.json",obs)
        c.report["attempts"].append(obs)
        c.trace_count+=1
        self.credit=credit(c.report)

    def final_check(self,log):
        require(self.credit and self.credit==credit(self.c.report),"changed post-drain observation")
        return closed(self.c,self.role,self.turn,log,FILES)


def options(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--live",required=True,action="store_true")
    p.add_argument("--role",choices=ROLES,required=True)
    p.add_argument("--name",choices=tuple(roster()),required=True)
    p.add_argument("--pin",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seconds",type=int,required=True)
    p.add_argument("--ctx",type=int,required=True,choices=(262144,))
    p.add_argument("--reset",action="store_true",required=True)
    p.add_argument("--trace",type=int,required=True,choices=(1,))
    p.set_defaults(stage="protocol",overlay=False,prefix_ram=False)
    a=p.parse_args(argv)
    require(a.pin==PACKS[release(a.role)]["pack"] and 180<=a.seconds<=21600,
            "wrong approved package or lease")
    a.sources=sources(a.name)
    return a


def main():
    os.umask(0o077)
    a=options()
    check_pack(live.PACK,a.role,a.pin,acquisition=True)
    turn=case(a.name)
    # Load the pinned text parser on CPU before reserving any devices.
    raw.tokenizer()
    client=live.initialize(a)
    campaign=Campaign(client,turn)
    with client.opened():
        campaign.run()
    return 0 if client.report["status"]=="OBSERVATION_ONLY" else 1


if __name__=="__main__":
    sys.exit(main())
