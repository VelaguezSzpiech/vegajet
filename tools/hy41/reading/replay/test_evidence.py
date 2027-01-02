#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only controls. Generated traces never have a valid lease or a live report."""
from copy import deepcopy
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import evidence as ev


def synthetic_trace(log):
    """Reuse real cold rows to exercise the parser in memory, without a clock or a lease."""
    sections=re.findall(r"^HY41V2 BEGIN case=([^ ]+) .*?^HY41V2 END [^\n]+\n",log,re.S|re.M)
    blocks=re.findall(r"^HY41V2 BEGIN .*?^HY41V2 END [^\n]+\n",log,re.S|re.M)
    if len(sections)!=5 or len(blocks)!=5:
        raise ValueError("wrong number of original turns")
    parts=["SYNTHETIC CPU CONTROL"]
    for i,case in enumerate(sections):
        j=i if i<3 else 0
        block=blocks[j].replace(sections[j][4:],case[4:])
        n=1024 if i==2 else 2633
        source=("miss","miss","miss","ram","snapshot")[i]
        cache=("off","ram","off","ram","live")[i]
        kept=0 if i<=2 else 2560
        boundary=0 if i in (0,2) else 2560
        for line in block.splitlines():
            if line.startswith("PREFIX "):
                continue
            if line.startswith("HY41V2 BEGIN "):
                line=re.sub(r"reused=0 source=miss cache=\w+ ",
                            f"reused={kept} source={source} cache={cache} ",line)
            if line.startswith("SERVE "):
                line=(f"SERVE {case[4:]}: {n} tokens, {kept} kept, exact reader checkpoint "
                      f"{boundary}, source {source}")
            if i>=3:
                line=line.replace("way 31, 21 batches","way 31, 1 batches")
            if line.startswith(("HY41V2 ","PROMPT case ","MEASURED SWITCH ","MEASURED PROMPT ","SERVE ")):
                parts.append(line)
        if i==1:
            parts.append(f"PREFIX {case[4:]}: saved 2560 rows after complete request")
    parts.append("HY41 shutdown "+"0"*32+" requested")
    return "\n".join(parts)+"\n"


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.failure,cls.ref=ev.inspect(ev.OLD,ev.PREVIOUS,old=True)
        cls.log=synthetic_trace((ev.OLD/"server.log").read_text())
        cls.records=ev.read_trace(cls.log.splitlines(True))

    def test_historical_precision_loss(self):
        for label in ("off_vs_ram-hit","off_vs_live-hit"):
            p=self.failure["pairs"][label]
            self.assertTrue(p["ids_equal"])
            self.assertFalse(p["exact"])
            self.assertEqual(p["compared_rank_pairs"],36)
            self.assertEqual(p["unequal_rank_pairs"],36)
            self.assertEqual(p["unequal_common_tiles"],126)
            self.assertEqual(p["unequal_common_pools"],924)
            self.assertEqual(p["first_difference"]["left"][0],"419ed4c8")
            self.assertEqual(p["first_difference"]["right"][0],"419e10ee")
            self.assertEqual(p["first_selection_difference"]["index"],43)
        self.assertEqual(self.failure["pairs"]["ram-hit_vs_live-hit"]["unequal_common_tiles"],30)

    def test_five_fully_covered_turns(self):
        ev.checkpoint_receipts(self.log,self.records)
        for i in (0,1,3,4):
            candidate=list(self.records.values())[i]
            self.assertTrue(ev.delta(self.ref[0],candidate)["exact"])
            self.assertEqual(len(candidate["tiles"]),252)
            self.assertEqual(sum(map(len,candidate["selections"].values())),3072)
        with self.assertRaises(ValueError):
            ev.checkpoint_receipts((ev.OLD/"server.log").read_text(),self.records)

    def test_incomplete_or_corrupt_comparison(self):
        for fault in ("reader","reader_rank","missing_tile","missing_pools","commit","rank",
                      "count","selection","cache_tile","offered"):
            with self.subTest(fault=fault):
                a=self.ref[0]
                b=deepcopy(a)
                if fault=="reader": b["reader"]=None
                elif fault=="reader_rank": b["reader"]["r2"]=("00000000",102056)
                elif fault=="missing_tile": del b["tiles"][("reader",12,0)]
                elif fault=="missing_pools": del b["selections"][("verify",2)]
                elif fault=="commit": b["rows"][3]["id"]+=1
                elif fault=="rank": b["rows"][-1]["r1"]=("00000000",68392)
                elif fault=="count": b["end"]["count"]-=1
                elif fault=="selection":
                    g=list(b["selections"][("reader",1)])
                    g[2],g[3]=g[3],g[2]
                    b["selections"][("reader",1)]=g
                elif fault=="cache_tile":
                    key=next(iter(b["tiles"]))
                    b["tiles"][key]=b["tiles"][("verify",9,2)]
                elif fault=="offered": b["end"]["offered"]=2
                self.assertFalse(ev.delta(a,b)["exact"])

    def test_isolated_displacement_faults_at_final_gate(self):
        # This test supplies only native rows to the final comparison.
        # The synthetic control has no lease or success report.
        def compare_only(rows):
            with patch.object(ev,"inspect",side_effect=[({},self.ref),({},rows)]), \
                    patch.object(sys,"argv",["evidence","--candidate","cpu","--receipt","cpu"]), \
                    redirect_stdout(StringIO()) as out:
                ev.main()
            return json.loads(out.getvalue())

        clean=compare_only(list(self.records.values()))
        self.assertTrue(clean["exact_prefix_canary"])
        self.assertFalse(clean["certified"])
        self.assertEqual(len(clean["against_historical_cold"]),4)
        displacement=clean["against_historical_displacement"]
        self.assertTrue(displacement["exact"])
        self.assertEqual(displacement["common_tiles"],126)
        self.assertEqual(displacement["compared_rank_pairs"],36)
        key=list(self.records)[2]
        for fault,old,new,n in (
            ("reader tile",f"TILE case={key} phase=reader at=1023 rank=0 layer=0 data=5b2b8bc93ee991d1",
                           f"TILE case={key} phase=reader at=1023 rank=0 layer=0 data=5b2b8bc93ee991d0",1),
            ("reader and first rank","r1=40cf2f6e:77578","r1=40cf2f6f:77578",2),
            ("later rank",f"ROW case={key} at=1025 id=198 r0=412af9d6:198",
                          f"ROW case={key} at=1025 id=198 r0=412af9d7:198",1),
            ("committed ID",f"ROW case={key} at=1025 id=198 r0=412af9d6:198",
                            f"ROW case={key} at=1025 id=199 r0=412af9d6:199",1),
        ):
            with self.subTest(fault=fault):
                self.assertEqual(self.log.count(old),n)
                log=self.log.replace(old,new)
                records=ev.read_trace(log.splitlines(True))
                ev.checkpoint_receipts(log,records)
                rows=list(records.values())
                for i in (0,1,3,4):
                    self.assertTrue(ev.delta(self.ref[0],rows[i])["exact"])
                self.assertFalse(ev.delta(self.ref[2],rows[2])["exact"])
                with self.assertRaisesRegex(ValueError,"pinned historical displacement"):
                    compare_only(rows)

    def test_native_boundaries_and_publication(self):
        src=self.log.splitlines()
        pub=next(i for i,s in enumerate(src) if s.startswith("PREFIX "))
        end=next(i for i,s in enumerate(src) if s.startswith("HY41V2 END "))
        markers=("HY41V2 BEGIN ","HY41V2 READER ","PROMPT case ","MEASURED SWITCH ",
                 "MEASURED PROMPT ","SERVE ","HY41V2 END ","PREFIX ","HY41 shutdown ")
        def reject(log):
            with self.assertRaises(ValueError):
                ev.checkpoint_receipts(log,self.records)
        for marker in markers:
            line=next(s for s in src if s.startswith(marker))
            with self.subTest(marker=marker):
                reject(self.log.replace(line+"\n","",1))
                reject(self.log.replace(line+"\n",line+"\n"+line+"\n",1))
                reject(self.log.replace(line,"\t"+line,1))
        for target in (0,end-1,pub-1,pub+2,len(src)):
            lines=list(src)
            lines.insert(target,lines.pop(pub))
            with self.subTest(reposition=target):
                reject("\n".join(lines)+"\n")
        for a,b in (("saved 2560","saved 2624"),("2560 kept","2632 kept"),
                    ("1 batches: switch","0 batches: switch"),
                    ("through the prefill, both switches included","in groups of rows"),
                    ("checkpoint 2560","checkpoint 1024"),("source snapshot","source live"),
                    ("21 batches","20 batches"),("kept, exact","kept, inexact"),
                    ("included, ","included, nan "),("first token 17","first token 18")):
            with self.subTest(mutation=a):
                self.assertIn(a,self.log)
                reject(self.log.replace(a,b,1))

    def test_archived_identity(self):
        ev.verify_pack()
        for old,digest in ((True,"0"*64),(False,ev.PREVIOUS)):
            with self.assertRaises(ValueError):
                ev.inspect(ev.OLD,digest,old=old)
        self.assertEqual(ev.live.attest.PAIRED_GUARD,
                         ev.sha(ev.PACKAGE/"build/engines/hy41/guarded.py"))
        for k,v in (("reused_tokens",False),("drafts_offered",0.0)):
            with self.assertRaises(ValueError):
                ev.exact({k:v},**{k:0})

    def test_scoped_replay_state(self):
        # Restrict this fixture to the collector-state constructor. It
        # lacks the launch, job, thermal evidence and retained files.
        original=ev.strict_json((ev.OLD/"live.json").read_bytes())
        fields=("command","stage","context","trace","stock","reset","expected_turns","require_pairs",
                "attempts","event_sha256","receipt_sha256","client_started_ns","client_started_epoch_ns")
        r={k:original[k] for k in fields}
        r.update(pack=ev.CANDIDATE,weight_kind="stock")
        state=ev.collector_state(ev.BASE/"synthetic",r,self.log)
        self.assertTrue(ev.transcript.prefix_scope(state.a,state.report))
        self.assertEqual(state.prefix_sent,5)
        for i,(case,t) in enumerate(self.records.items()):
            attempt=deepcopy(r["attempts"][i])
            self.assertEqual(case,attempt["native_case"])
            attempt["timings"].update(prefix_source=t["begin"]["source"],reused_tokens=t["begin"]["reused"])
            ev.transcript.prefix_record(i,attempt,t)
        for k,bad in (("stock",1),("weight_kind","hybrid-first-plane"),("weight_kind","q08-full"),
                      ("stage","protocol"),("expected_turns",4),("context",1048576),("pack",ev.ORIGINAL),
                      ("attempts",r["attempts"][:-1]),("event_sha256",{})):
            with self.subTest(field=k,value=bad),self.assertRaises(ValueError):
                ev.collector_state(ev.BASE/"synthetic",{**r,k:bad},self.log)
        del r["weight_kind"]
        with self.assertRaises(ValueError):
            ev.collector_state(ev.BASE/"synthetic",r,self.log)

    def test_retained_snapshot_and_replay(self):
        # Reuse the archived clock and diagnostic channels without a real
        # lease or HTTP. Only disposable sidecars go on disk. The server
        # text and marked synthetic report stay in memory, so no complete
        # candidate archive can be mistaken for hardware evidence.
        original=ev.strict_json((ev.OLD/"live.json").read_bytes())
        raw=(ev.OLD/"server.log").read_text()
        blocks=re.findall(r"^HY41V2 BEGIN .*?^HY41V2 END [^\n]+\n",self.log,re.M|re.S)
        counters=re.findall(r"^ROWS entry .*?^MEASURED COPY [^\n]+\n",raw,re.M|re.S)
        self.assertEqual(len(blocks),5)
        self.assertEqual(len(counters),5)
        pub,=re.findall(r"^PREFIX [^\n]+\n",self.log,re.M)
        body="".join(a+(pub if i==1 else "")+b for i,(a,b) in enumerate(zip(blocks,counters,strict=True)))
        log=(raw[:raw.index("HY41V2 BEGIN")].replace(original["launch"]["host"],ev.HOST)
             +body+raw[raw.index("HY41 shutdown "):])
        ev.checkpoint_receipts(log,self.records)
        report=deepcopy(original)
        report.update(synthetic_fixture=True,pack=ev.CANDIDATE,source_sha256=ev.live.SOURCE_SHA,
                      weight_kind="stock",guard_sha256=ev.live.attest.PAIRED_GUARD)
        report["launch"]["host"]=ev.HOST
        report["server_sha256"]=sha256(log.encode()).hexdigest()
        report["event_sha256"]={k:ev.transcript.digest_trace(t) for k,t in self.records.items()}
        state=SimpleNamespace(a=SimpleNamespace())
        manifest=ev.live.attest.manifest(state,ev.live.PROJECT,ev.PACKAGE,ev.live.HERE)
        report["input_hashes"]={
            str(ev.live.PACK/Path(k).relative_to(ev.PACKAGE)) if Path(k).is_relative_to(ev.PACKAGE) else k:v
            for k,v in manifest.items()
        }
        rows=list(self.records.values())
        report["pairs"]=[dict(ev.compare(rows[0],rows[i]),control="off",label=ev.NAMES[i],n=2633,
                              commits_required=True) for i in (1,3,4)]
        bulk=Path(os.environ.get("DEV_BULK","/srv/dev-bulk")).resolve(strict=True)
        scratch=Path(os.environ.get("TMPDIR",str(bulk/"builds/hy41"))).resolve(strict=True)
        self.assertTrue(scratch!=bulk and scratch.is_relative_to(bulk),"TMPDIR must be inside DEV_BULK")
        with tempfile.TemporaryDirectory(prefix="replay-cpu-",dir=scratch) as tmp:
            root=Path(tmp)
            def put(name,obj):
                (root/name).write_text(json.dumps(obj,allow_nan=False))
            for k in ("ready.frame","prequeue.json","job.json"):
                (root/k).write_bytes((ev.OLD/k).read_bytes())
            plan=ev.strict_json((ev.OLD/"plan.json").read_bytes())
            plan.update({k:report[k] for k in ("pack","source_sha256","input_hashes","weight_kind")})
            put("plan.json",plan)
            ready=ev.strict_json((ev.OLD/"ready.json").read_bytes())
            ready["launch"]["host"]=ev.HOST
            put("ready.json",ready)
            for i,s in enumerate(report["attempts"]):
                b=rows[i]["begin"]
                s["timings"].update(prefix_source=b["source"],reused_tokens=b["reused"])
                s["usage"]["prompt_tokens_details"]["cached_tokens"]=b["reused"]
                put(f"turn-{i:03}.json",s)
            report["receipt_sha256"]={k:ev.sha(root/k) for k in report["receipt_sha256"]}
            report["evidence_sha256"]=dict(report["receipt_sha256"])
            report["evidence_sha256"].update({"job.json":ev.sha(root/"job.json"),
                                               "server.log":report["server_sha256"]})
            # Run the actual manifest, snapshot, telemetry and replay
            # chain. No monkeypatch can supply missing collector fields.
            ev.admission(root,report,log)
            self.assertFalse((root/"live.json").exists())
            self.assertFalse((root/"server.log").exists())
            changed=deepcopy(report)
            changed["pairs"][1]["commits_match"]=False
            with self.assertRaisesRegex(ValueError,"paired comparisons changed"):
                ev.admission(root,changed,log)
            changed=deepcopy(report)
            changed["event_sha256"][list(self.records)[2]]="0"*64
            with self.assertRaisesRegex(ValueError,"native trace changed"):
                ev.admission(root,changed,log)
            changed=deepcopy(report)
            changed["input_hashes"][str(ev.live.HERE/"live.py")]="0"*64
            with self.assertRaisesRegex(ValueError,"source or sealed input changed"):
                ev.admission(root,changed,log)
            changed=deepcopy(report)
            changed["launch"]["host"]="0"*64
            with self.assertRaisesRegex(ValueError,"server launch receipt mismatch"):
                ev.admission(root,changed,log)


if __name__=="__main__":
    unittest.main()
