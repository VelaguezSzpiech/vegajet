#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only, teacher-forced HY41 packet controls. No lease or publishable speed."""
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import random
import re
import struct
import unittest

import paired as p
from cases import boundary

BASE=Path("/srv/dev-bulk/builds/hy41/cert-1229-1229")
Z=BASE/"raw/boot1511"
FIXTURE=Z/"width-history-v2.fixture"
CPU=Z/"width-wire-v1/cpu.log"
FIXTURE_DIGEST="b1055067a7250069e4471397baffe21413b3dd5cd1f835da7d3730960f174ca6"
PROMPT=(0,)*256


def histories():
    p.require(p.hashlib.sha256(FIXTURE.read_bytes()).hexdigest()==FIXTURE_DIGEST,"wrong CPU fixture")
    seq={}
    tails={}
    runs=Counter()
    for line in FIXTURE.read_text().splitlines():
        lang,mode,a,n,*k=line.split()
        if mode!="fixed2":
            continue
        a,n=int(a),int(n)
        k=list(map(int,k))
        if tails.get(lang)!=a+n:
            tails[lang]=a+n
            runs[lang]+=1
            case=f"cpu-{lang}-{runs[lang]}"
            seq[case]=[1]
        seq[case].extend(k[6:7+k[10]])
    return {name:tuple(v) for name,v in seq.items()}


def load():
    src=CPU.read_text().splitlines()
    p.require(src[0]=="SYNTHETIC WIDTH CPU CONTROL. NO LEASE. ZERO VERIFICATION TIMES." and
              src[-1]=="END SYNTHETIC WIDTH CPU CONTROL","expected CPU fixture")
    parsed={}
    block=[]
    for line in src[1:-1]:
        block.append(line)
        if line.startswith("HY41WIDTH "):
            _,_,case,mode,route,*_=line.split()
            p.require((case,mode) not in parsed,"duplicate synthetic case")
            parsed[case,mode]=p.decode(block,case,mode,route)
            block=[]
    p.require(not block and len(parsed)==14,"incomplete CPU wire")
    return parsed


class Paired(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=load()
        cls.seq=histories()
        cls.control=cls.rows["cpu-code-1","fixed2"]
        cls.gate=cls.rows["cpu-code-1","fixed2gate"]

    def test_exact_trajectory(self):
        totals=Counter()
        for case,ids in self.seq.items():
            a,b=(self.rows[case,mode] for mode in p.MODES)
            totals.update(p.paired(a,b,PROMPT,ids,262144,True,teacher_forced=True))
        self.assertEqual(totals,Counter(dict(paired_neural_steps=443,full_slots=1329,gated_slots=444,
                                            saturated_multi_slot=1,target_rounds=446,wasted_target_rows=98,
                                            proposals=443,accepted=345)))

    def test_termination_boundary(self):
        case="cpu-tool-5"
        a,b=(self.rows[case,mode] for mode in p.MODES)
        ids=self.seq[case]
        self.assertEqual([i for i,x in enumerate(ids[1:]) if x in (120000,120025)],[123,124,125,126])
        with self.assertRaisesRegex(ValueError,"stop ID"):
            p.paired(a,b,PROMPT,ids,262144,True)
        with self.assertRaisesRegex(ValueError,"untimed CPU fixture"):
            p.trajectory(replace(a,name="ask-000000000000"),PROMPT,ids,262144,True,teacher_forced=True)
        with self.assertRaisesRegex(ValueError,"untimed CPU fixture"):
            p.trajectory(replace(a,verify_ns=(1,0,0,0)),PROMPT,ids,262144,True,teacher_forced=True)

    def test_changed_observed_value(self):
        for case,idx in (("cpu-code-1",0),("cpu-tool-5",1)):
            a,b=(self.rows[case,mode] for mode in p.MODES)
            which=next(i for i,s in enumerate(b.packets) if s.computed>idx)
            pkt=b.packets[which]
            for field in (0,1):
                vals=list(pkt.values)
                token,bits=vals[idx]
                vals[idx]=(token^(field==0),bits^(field==1))
                packets=list(b.packets)
                packets[which]=replace(pkt,values=tuple(vals))
                with self.assertRaises(ValueError):
                    p.paired(a,replace(b,packets=tuple(packets)),PROMPT,self.seq[case],262144,
                             True,teacher_forced=True)

    def test_slot_grammar(self):
        case="cpu-code-1"
        s=f"HY41WIDTH_SLOT 0 {case} 256 1 2 3061 3f78fb4c 4294967294 00000000 4294967294 00000000"
        self.assertEqual(p.packet(s,case,"fixed2gate"),self.gate.packets[0])
        for a,b in (("256 ","0 "),("256 ","0256 "),(" 1 2 "," 3 2 "),(" 1 2 "," 1 1 "),
                    ("3061","120832"),("3f78fb4c","7fc00000"),("3f78fb4c","80000000"),
                    ("3f78fb4c","3f800000"),("4294967294","4294967295"),("00000000","80000000"),
                    ("00000000","00000001"),("SLOT 0","SLOT 1")):
            with self.subTest(field=a,replacement=b),self.assertRaises(ValueError):
                p.packet(s.replace(a,b,1),case,"fixed2gate")
        with self.assertRaises(ValueError):
            p.packet(s,case,"fixed2")
        for value in ("nan","-0.1","1","1e-1","1.","1.0","0.0000","001.000"):
            with self.assertRaises(ValueError):
                p.nano(value)

    def test_trajectory_faults(self):
        w=self.gate
        stats={**w.stats,"q":1}
        for change in (dict(packets=w.packets[1:]),dict(packets=w.packets[::-1]),
                       dict(packets=w.packets+w.packets[-1:]),dict(stats=stats),
                       dict(counts=(1,161,0,0)),dict(commits=(1,293,0,0))):
            with self.assertRaises(ValueError):
                p.paired(self.control,replace(w,**change),PROMPT,self.seq["cpu-code-1"],262144,True)
        for n in (63,2047,262144-len(self.seq["cpu-code-1"])):
            with self.assertRaises(ValueError):
                p.trajectory(w,(1,)*n,self.seq["cpu-code-1"],262144,True)
        with self.assertRaises(ValueError):
            p.trajectory(w,PROMPT,self.seq["cpu-code-1"],262144,False)

    def test_copy_oracle(self):
        rng=random.Random(84001)
        for _ in range(500):
            n=rng.randrange(1,151)
            kind=rng.choice((1,2,4,91))
            ids=tuple(rng.randrange(kind) for _ in range(n))
            raw=struct.pack(f"<{n}I",*ids)
            expected=p.proposals.copy_suffix(ids,1)
            token,length=p.scalar_copy(raw,n)
            self.assertEqual((token,) if token is not None else (),expected)
            self.assertTrue(length==0 or 5<=length<=16)

    def test_copy_and_draft_region_cuts(self):
        # Every legal step hits the same repeated token. A width-one pass
        # is mandatory at the 64 and 2048 transitions.
        for n in (63,2047):
            stats={k:0 for k in p.SCALARS}
            stats.update(q=2,hit=2,len=32)
            w=replace(self.gate,route="stock",packets=(),stats=stats,
                      counts=(1,2,0,0),commits=(1,4,0,0))
            path=p.trajectory(w,(1,)*n,(1,)*6,262144,True)
            self.assertEqual(path.steps,((n,"raw",None,0),(n+1,"copy",1,1),(n+3,"copy",1,1)))
            with self.assertRaises(ValueError):
                p.trajectory(replace(w,route="indexed"),(1,)*n,(1,)*6,262144,True)
            fallback=replace(w,route="indexed",stats={**stats,"fallback":2})
            self.assertEqual(p.trajectory(fallback,(1,)*n,(1,)*6,262144,True),path)
        # When fewer than 7 positions remain the native draft ring refuses
        # further DFly steps. Cache-region cuts leave all commits intact.
        for ctx in (262144,524288,1048576):
            w=replace(self.gate,packets=(),counts=(5,0,0,0),commits=(5,0,0,0))
            ids=(1,)*6
            path=p.trajectory(w,(2,)*(ctx-6),ids,ctx,True)
            self.assertEqual(path.proposed,0)

    def test_native_counter_crosscheck_in_memory(self):
        # Take one historical cold turn. Add only an in-memory width summary
        # with the same rounded split for positive and tampered parser tests.
        # This is deliberately incomplete and carries no valid observer data.
        log=(BASE/"prefix6l1/server.log").read_text()
        raw="HY41V2 BEGIN "+log.split("HY41V2 BEGIN ")[1]
        case,t=next(iter(p.read_trace(raw.splitlines(True)).items()))
        arm=p.proposals.parse(raw)[case]["arm"]
        verify=int(re.search(r"MEASURED SPEC split,.+?verify pass (\d+) ",raw)[1])
        summary=(f"HY41WIDTH 0 {case} fixed2 dfly q=0 hit=0 len=0 append=0 rebuild=0 resume=0 "
                 "fallback=0 chain=0 bytes=0 states=0 edges=0 update_ns=0 query_ns=0 "
                 f"rounds=11,0,0,0 commits=11,0,0,0 verify_us={11*verify}.000,0.000,0.000,0.000")
        log="SYNTHETIC CPU\n"+raw.replace("ROWS entry 0 ",summary+"\nROWS entry 0 ",1)
        prompt=boundary(2633)
        info={case:(prompt,p.fingerprint(prompt)[0],False,12)}
        result=p.native(log,"fixed2","dfly",arm,info)
        self.assertEqual(result[case][1],t)
        for bad in (raw,log+"\n"+summary+"\n",log.replace(summary,summary+"\n"+summary),
                    log.replace("verify_us=","verify_us=9",1),log.replace("rounds=11,","rounds=12,"),
                    log.replace("MEASURED SPEC split","MEASURED SWAP split")):
            with self.assertRaises(ValueError):
                p.native(bad,"fixed2","dfly",arm,info)
        with self.assertRaises(ValueError):
            p.native(log,"fixed2","dfly",arm+"@other",info)
        draft=deepcopy(t)
        draft["begin"]["drafts"]=1
        p.exact_targets(t,draft,draft)
        changed=deepcopy(draft)
        changed["rows"][3]["r2"]=("00000000",90000)
        with self.assertRaises(ValueError):
            p.exact_targets(t,draft,changed)


if __name__=="__main__":
    unittest.main()
