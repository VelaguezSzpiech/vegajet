#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only synthetic rejection controls. No collected data or review authority."""
from copy import deepcopy
import json
import os
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import collector
from private_copy import prepare
import retained
import teacher as t

OLD=t.ROOT.parent/"afterpaired1a"
PARENT="ddec87c3116c1ce308c5a6988933aa7253b551f91084769964fc9fa3d28c42e1"
LOG="ab53bc1c335c120e7ea1f65e1c1d98fe50db13413777c811e4dc4bc2da8eb708"
CASE="q07-train-jinja2-do-unique"
SYNTHETIC="SYNTHETIC_TEST_ONLY"


def scratch():
    path=Path(os.environ["TMPDIR"]).resolve(strict=True)
    t.require(path.is_relative_to(t.ROOT),"fixture scratch must be inside private build root")
    return tempfile.TemporaryDirectory(prefix="q07-cpu-",dir=path)


def generate(turn,role,root,job,limit=9):
    made=[10+(i%7) for i in range(limit)]
    stopped=limit<192
    if stopped:
        made[-1]=120025
    answer=made[:-1] if stopped else made
    end="stop" if stopped else "length"
    key="ask-"+turn.label
    n=len(turn.prompt)
    steps=len(made)-1
    count=n+steps
    lines=[f"HY41V2 BEGIN case={key} input={turn.identity()['input']} prompt={n} "
           f"context=262144 budget=192 kv=8 drafts=0 reused=0 source=miss cache=off reset=1 detail=0"]
    for i,token in enumerate(made):
        pick=("r0=3f800000:"+str(token)+" r1=3f000000:40320 r2=00000000:80576" if token!=120025 else
              "r0=00000000:11 r1=3f000000:40320 r2=3f800000:120025")
        lines.append(f"HY41V2 ROW case={key} at={n+i} id={token} {pick}")
    lines.append(f"HY41V2 END case={key} count={limit} reason={end} offered=0 taken=0")
    if role=="capture":
        root.mkdir(mode=0o700)
        (root/job).mkdir(mode=0o700)
        data=t.dataset.np.zeros(count,dtype=t.dataset.FRAME)
        data["pos"]=t.dataset.np.arange(count)
        data["token"]=list(turn.prompt)+made[:-1]
        for j in range(6):
            data["dense"][:,j,:]=j+1
            if j<5:
                data["kv"][:,j,:]=10+j
        path=root/job/"rows.hq07"
        with path.open("xb") as f:
            f.write(struct.pack("<4s5I",b"HQ07",1,n,limit,made[-1],192))
            f.write(data)
        path.chmod(0o400)
        lines.append(f"HY41Q07 case={key} job={job} frames={count} bytes={path.stat().st_size} sha256={t.sha(path)}")
    a=t.ARM
    lines.extend([
        f"ROWS entry 0 {a} case {key}: {steps} new tokens in {steps} passes, 0 drafts offered "
        "(0 spoiled on purpose), 0 taken, 1.0 us per token",
        f"MEASURED SPEC entry 0 {a} case {key}: {steps} tokens in {steps} rounds, 1.0 us per token = "
        f"1.0 tok/s; accepted 0.000 of 0.000 drafts a round; rounds with 1/2/3/4 rows: {steps} 0 0 0; "
        f"with 0/1/2/3 accepted: {steps} 0 0 0",
        f"MEASURED SKIP entry 0 {a} case {key}: draft steps with 1/2/3 slots computed: 0 0 0",
        f"MEASURED COPY entry 0 {a} case {key}: 0 of {steps} rounds without a draft step, 0 of 0 copied tokens right",
        f"case {key}: {n} tokens in, out: "+" ".join(map(str,made)),
        f"BITS entry 0 case {key}: {count*3} best logits, hash 0123456789abcdef",
    ])
    usage=dict(prompt_tokens=n,completion_tokens=len(answer),total_tokens=n+len(answer),
               prompt_tokens_details=dict(cached_tokens=0))
    tm=dict(prefix_source="miss",reused_tokens=0,prompt_ms=1,queue_ms=0.,decode_ms=1.,first_token_ms=1.,
            rounds=steps,drafts_offered=0,drafts_taken=0)
    choice=dict(index=0,finish_reason=end,text=t.raw.expected_text(answer,end))
    reply=dict(token_ids=answer,usage=usage,timings=tm,choices=[choice],object="text_completion",
               model="hy4.1-flash",created=1,id="cmpl-"+"0"*32)
    return "\n".join(lines)+"\n",reply


class Teacher(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.turn=t.case(CASE)

    def test_scoped_cli_and_identity(self):
        for role in t.ROLES:
            info=t.PACKS[t.release(role)]
            t.check_pack(t.ARCHIVE/t.release(role),role,info["pack"])
            args=["--live","--name",CASE,"--role",role,"--pin",info["pack"],"--out","/read-only",
                  "--seconds","310","--ctx","262144","--trace","1","--reset"]
            self.assertFalse(collector.options(args).overlay)
            with self.assertRaises(ValueError):
                collector.options(args+["--pin","0"*64])
        with self.assertRaises(ValueError):
            t.case("q07-heldout-packaging-parse")

    def test_drainable_private_stage(self):
        for role in t.ROLES:
            with self.subTest(role=role),scratch() as tmp:
                pin=t.PACKS[t.release(role)]["pack"]
                archive=t.ARCHIVE/t.release(role)
                with self.assertRaisesRegex(ValueError,"shutdown"):
                    t.check_pack(archive,role,pin,acquisition=True)
                folder=prepare(role,pin,Path(tmp)/f"stage-{role}-offline")
                with self.assertRaisesRegex(ValueError,"mutable archive"):
                    t.check_pack(folder,role,pin)
                marker=folder/("shutdown."+"0"*32)
                with marker.open("x") as f:
                    f.write("SYNTHETIC_TEST_ONLY\n")
                self.assertFalse((archive/marker.name).exists())
                t.check_pack(folder,role,pin,acquisition=True)
                with self.assertRaises(FileExistsError):
                    marker.open("x")
                folder.chmod(0o500)
                with self.assertRaisesRegex(ValueError,"shutdown"):
                    t.check_pack(folder,role,pin,acquisition=True)
                folder.chmod(0o700)
                (folder/"server.py").chmod(0o600)
                with self.assertRaisesRegex(ValueError,"mutable teacher member"):
                    t.check_pack(folder,role,pin,acquisition=True)

    def test_wire_and_receipts(self):
        with scratch() as tmp:
            root=Path(tmp)/"source"
            job="1"*32
            for limit in (9,192):
                turn=self.turn
                log,reply=generate(turn,"control",root,job,limit)
                run=lambda log,reply=reply:t.evaluate(log,turn,job,"control",reply,root)
                row,_,_=run(log)
                self.assertEqual(len(row["ids"]),8 if limit==9 else limit)
                for bad in (log+"HY41Q07\n",log+"BITS entry 0\n",log.replace("context=262144","context=65536"),
                            log.replace("kv=8","kv=5"),log.replace("reset=1","reset=0"),
                            log.replace("drafts=0","drafts=1"),log.replace("r0=3f800000:10","r0=7f800000:10",1),
                            log.replace("slots computed: 0","slots computed: 1"),log.replace("out: 10","out: 11"),
                            log.replace("offered=0","offered=1"),log.replace("input=","input=1"),
                            log.replace("cache=off","cache=ram"),log.replace("detail=0","detail=1")):
                    with self.assertRaises(ValueError):
                        run(bad)
                for bad in (dict(reply,token_ids=reply["token_ids"][:-1]),
                            dict(reply,timings=dict(reply["timings"],drafts_offered=1)),
                            dict(reply,choices=[dict(reply["choices"][0],text="different")])):
                    with self.assertRaises(ValueError):
                        run(log,bad)
            short,response=generate(self.turn,"control",root,job,8)
            with self.assertRaises(ValueError):
                run(short,response)

    def test_capture_payload(self):
        with scratch() as tmp:
            job="2"*32
            root=Path(tmp)/"source"
            log,reply=generate(self.turn,"capture",root,job)
            path=root/job/"rows.hq07"
            run=lambda s:t.evaluate(s,self.turn,job,"capture",reply,root)
            row,_,_=run(log)
            marker=next(line for line in log.splitlines(True) if line.startswith("HY41Q07"))
            for bad in (log.replace(marker,""),log+marker,marker+log.replace(marker,""),
                        log.replace(job,"0"*32),log.replace("sha256=","sha256=f"),log.replace("frames=","frames=1")):
                with self.assertRaises(ValueError):
                    run(bad)
            with self.assertRaises(ValueError):
                t.evaluate(log,self.turn,job,"control",reply,root)
            path.chmod(0o600)
            with self.assertRaises(ValueError):
                run(log)
            original=path.read_bytes()
            for at,data in ((0,b"NOT!"),(24,b"\1"),(28,b"\xff"),(32,b"\0\0\xc0\x7f"),
                            (32+6*3072*4,b"\0\x7c"),(32,b"\0"*12288),(32,original[32+12288:32+24576])):
                path.chmod(0o600)
                with path.open("wb") as fd:
                    fd.write(original[:at])
                    fd.write(data)
                    fd.write(original[at+len(data):])
                path.chmod(0o400)
                redigested=log.replace(row["teacher"]["sha256"],t.sha(path))
                with self.subTest(offset=at),self.assertRaises(ValueError):
                    run(redigested)

    def test_stock_rollback(self):
        with scratch() as tmp:
            root=Path(tmp)/"source"
            reports=[]
            for i,role in enumerate(t.ROLES):
                job=str(i)*32
                log,reply=generate(self.turn,role,root,job)
                reply["id"]="cmpl-"+job
                row,events,_=t.evaluate(log,self.turn,job,role,reply,root)
                reports.append(dict(role=role,boot=SYNTHETIC,job=job,client_started_ns=10*i,final_ns=10*i+1,
                    ledger_row=dict(created=i,changed=i+1),attempts=[row],case=CASE,request="test",
                    corpus=t.CORPUS,packages=t.PROOF,event_sha256=events,pack=t.PACKS[t.release(role)]["pack"]))
            retained.match(reports)
            for role,key,value in ((2,"job","0"*32),(2,"client_started_ns",11),(1,"boot","changed"),
                                   (1,"event_sha256",{}),(2,"case","other")):
                changed=deepcopy(reports)
                changed[role][key]=value
                with self.assertRaises(ValueError):
                    retained.match(changed)
            for key in ("eos","ids","all_rank_digest","text_sha256"):
                changed=deepcopy(reports)
                changed[1]["attempts"][0][key]=None
                with self.assertRaises(ValueError):
                    retained.match(changed)

    def test_retained_snapshot_and_rollback_negative(self):
        # Replay the archived startup and pulse channels around synthetic teacher
        # rows. Private scratch only, no request, device or approval is simulated
        # outside this process. No live.json or reviewed ticket is written.
        original=json.loads(t.checked(OLD/"live.json",PARENT))
        startup=t.checked(OLD/"server.log",LOG).decode()
        for role in ("control","capture"):
            with self.subTest(role=role),scratch() as tmp:
                root=Path(tmp)/"source"
                out=Path(tmp)/"offline"
                out.mkdir(mode=0o700)
                pack=t.ARCHIVE/t.release(role)
                info=t.PACKS[t.release(role)]
                r=deepcopy(original)
                r.update(stage="protocol",pack=info["pack"],weight_kind="stock",
                         source_sha256=t.live.SOURCE_SHA,attempts=[],pairs=[],status="INCOMPLETE")
                r["launch"]["host"]=info["host"]
                for k in ("preboot_job","preboot_alignment","reference_sha256"):
                    r.pop(k,None)
                body,wire=generate(self.turn,role,root,r["job"])
                log=(startup[:startup.index("HY41V2 BEGIN")].replace(original["launch"]["host"],info["host"])
                     +body+startup[startup.index("HY41 shutdown "):])
                (out/"server.log").write_text(log)
                for name in ("ready.frame","prequeue.json","job.json"):
                    (out/name).write_bytes((OLD/name).read_bytes())
                ready=json.loads((OLD/"ready.json").read_bytes())
                ready["launch"]["host"]=info["host"]
                collector.write(out/"ready.json",ready)
                a=SimpleNamespace(out=out,pin=info["pack"],stage="protocol",ctx=262144,role=role,
                                  trace=1,reset=True,prefix_ram=False,overlay=False,seconds=310,
                                  sources=collector.sources(CASE))
                c=t.live.Client.__new__(t.live.Client)
                old=original["attempts"][0]
                c.a=a
                c.log=out/"server.log"
                c.initial_pin=a.pin
                c.report=r
                c.trace_count=0
                c.frozen_files={}
                c.frozen_events={}
                c.frozen_copy={}
                c.end=old["start"]+100
                c.cool=lambda:old["temperature"]
                def request(route,payload):
                    self.assertEqual(route,"/v1/completions")
                    self.assertEqual(payload,self.turn.request())
                    return wire
                c.request=request
                current=collector.Campaign(c,self.turn)
                original_source=t.live.attest.manifest(c,t.live.PROJECT,pack,t.live.HERE)
                r["input_hashes"]={
                    str(t.live.PACK/Path(k).relative_to(pack)) if Path(k).is_relative_to(pack) else k:v
                    for k,v in original_source.items()}
                plan=json.loads((OLD/"plan.json").read_bytes())
                for k in ("preboot_job","reference_sha256"):
                    plan.pop(k,None)
                plan.update(collector.metadata(role,CASE,r["boot"]))
                plan.update(weight_kind="stock",**{k:r[k] for k in ("stage","pack","source_sha256","input_hashes")})
                collector.write(out/"plan.json",plan)
                c.bind("ready.frame","prequeue.json","plan.json","ready.json")
                samples=iter([old["start"]]*2+[old["start"]+old["wall"]]*8)
                with patch.object(t.live,"PACK",pack),patch.object(collector,"FILES",root), \
                     patch.object(collector.time,"monotonic",side_effect=lambda:next(samples)):
                    current.run()
                    self.assertEqual(current.final_check(log),1)
                r.update(status="OBSERVATION_ONLY",server_sha256=t.sha(c.log),receipt_sha256=c.frozen_files)
                r["evidence_sha256"]=retained.inventory(out)
                retained.reconstruct(out,r,self.turn,role,root)
                for key,value in (("role","unbound"),("drained",False),("weight_kind","overlay"),
                                  ("server_rc",True),("trace",2),("status","COLLECTED"),("native_count",2),
                                  ("selector","D02"),("teacher_sha256","0"*64),("loaded_modules",{}),
                                  ("guard_sha256","f"*64),("submitted_ns",0),("final_ns",0)):
                    with self.subTest(key=key),self.assertRaises(ValueError):
                        retained.reconstruct(out,dict(r,**{key:value}),self.turn,role,root)
                plan.pop("weight_kind")
                (out/"plan.json").write_text(json.dumps(plan))
                r["receipt_sha256"]["plan.json"]=t.sha(out/"plan.json")
                r["evidence_sha256"]=retained.inventory(out)
                with self.assertRaises((ValueError,KeyError)):
                    retained.reconstruct(out,r,self.turn,role,root)


if __name__=="__main__":
    unittest.main()
