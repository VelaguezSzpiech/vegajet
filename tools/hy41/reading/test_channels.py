#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise actual attach, channels and clock checks in RAM, with no server process."""
from copy import deepcopy
import hashlib
import io
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch

import channel_fixture as f
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"determinism"))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"campaign"))
import attest


class Archive(unittest.TestCase):
    def setUp(self):
        uid="0a"*16
        self.job=uid
        self.r=dict(launch=dict(channels=1, job=uid), job=uid)
        self.native="HY41V2 TILE case=private data="+"f"*11000+"\n"
        self.hw="HY41 hardware {\"monotonic_ns\":300}\n"
        self.err="HY41PULSE 0 450 451 50 60 112 0\nsynthetic µs\n"
        self.end="HY41 final {}\n"
        self.good=self.native+f.attach(uid,self.hw,self.err)+self.end

    def test_roundtrip(self):
        attest.channels(self.r,self.good)
        for key,data in (("hardware",self.hw), ("stderr",self.err)):
            self.assertEqual(self.r["observer_channels"][key],
                             dict(bytes=len(data.encode()),sha256=hashlib.sha256(data.encode()).hexdigest()))

    def test_split_registration_integrity(self):
        body=f.loader_lines()
        errors=self.err+"peak HBM, junction, VrMem1 raw [53, 65, 113]\n"
        def verify(payload,guard=attest.SPLIT_GUARD):
            report=dict(self.r,guard_sha256=guard)
            log=self.native+f.attach(self.job,self.hw,payload)+self.end
            attest.channels(report,log)
            return report
        message=f.split_message(errors,body)
        report=verify(message)
        self.assertEqual(verify(message,attest.PAIRED_GUARD)["loaded_modules"],report["loaded_modules"])
        self.assertEqual(report["loaded_modules"],dict(base=attest.BASE_MODULES,per_rank=197,d02=False))
        self.assertEqual(report["child_diagnostics"],dict(bytes=len(body),sha256=hashlib.sha256(body).hexdigest()))
        with self.assertRaises(ValueError):
            verify(message,attest.TIMED_GUARD)
        for bad in (message.partition("\n")[2],message.replace("stop 126","stop 127"),
                    message.replace("HY41NATIVE","HY41NATIVE 100"),message+message,
                    message.replace("hsaco manifest","hsaco man1fest",1)):
            with self.assertRaises(ValueError):
                verify(bad)
        rows=body.splitlines(keepends=True)
        # Recompute both attachment digests after each corruption. A truncated
        # native writer can still be followed by two successful sealing steps.
        bad_rows=[rows[1:],rows[:-1],rows[:2]+rows[3:],rows[:4]+rows[5:],
                  rows[:4]+rows[3:4]+rows[4:],rows[:3]+[rows[4],rows[3]]+rows[5:],
                  rows[:3]+[rows[3][:-16]+b"\n"]+rows[4:],
                  rows[:3]+[rows[3].replace(b"/p",b"/x",1)]+rows[4:],
                  rows+[b"HY41PULSE 0 450 451 50 60 112 0\n"],
                  rows+[b"watcher trip 133 local stop 126\n"]]
        for i,bad in enumerate(bad_rows):
            with self.subTest(case=i),self.assertRaises(ValueError):
                verify(f.split_message(errors,b"".join(bad)))

    def test_channel_binding(self):
        for log in (self.good.replace(self.job,"f"*32,1),
                    self.good.replace("300","301"),
                    self.good.replace("µs","ns"),
                    self.good.replace("stderr ","hardware "),
                    self.good.replace("hardware ","stderr ",1),
                    self.good.replace(self.end,""),
                    self.good.replace(self.err,self.err+self.err),
                    self.good.replace(self.hw,""),
                    self.good.replace("HY41 channel ","HY41 channel  ",1),
                    self.good.replace(self.native,self.native+self.err),
                    self.good.replace(self.native,self.native+self.hw),
                    self.good.replace("HY41PULSE","HY41V2 TILE"),
                    self.good.replace(self.err,self.err.rstrip()),
                    self.good.replace("HY41 channel ","HY41 channel \nHY41 channel ",1)):
            with self.assertRaises(ValueError):
                attest.channels(deepcopy(self.r),log)
        for unknown in (None,True,0,2):
            altered=deepcopy(self.r)
            altered["launch"]["channels"]=unknown
            with self.assertRaises(ValueError):
                attest.channels(altered,self.good)

    def test_resigned_mixed_streams(self):
        for h,e in ((self.hw+self.err,self.err),(self.hw,self.err+self.hw),
                    (self.hw,self.err+self.native),(self.native,self.err),
                    (self.hw,self.err+"MEASURED COPY case invalid\n")):
            log=self.native+f.attach(self.job,h,e)+self.end
            with self.assertRaises(ValueError):
                attest.channels(deepcopy(self.r),log)

    def test_resigned_native_relocation(self):
        # A rehash cannot turn a native record into a supervisor observation.
        markers=("HY41R03 CUT case=x","GSESSION SAVE case=x","HY41DECODE metric",
                 "address check: 1 launches PASS","engine ended with 0",
                 "HY41 shutdown "+self.job+" requested","HY41 live {}",
                 "HY41 final {}","ready on http://127.0.0.1:8080")
        for marker in markers:
            for pad in (""," \t"):
                altered=f.attach(self.job,self.hw,self.err+pad+marker+"\n")
                with self.assertRaises(ValueError,msg=marker):
                    attest.channels(deepcopy(self.r),self.native+altered+self.end)

    def test_truncated_attachments(self):
        for payload in (b"",b"partial"):
            with self.assertRaises(ValueError):
                f.supervisor.attach(self.job,"hardware",io.BytesIO(payload),io.BytesIO())
        class ShortWriter(io.BytesIO):
            def write(self,data):
                return super().write(data[:-1])
        with self.assertRaises(OSError):
            f.supervisor.attach(self.job,"hardware",io.BytesIO(self.hw.encode()),ShortWriter())

    def test_creation(self):
        # A temporary private stand-in for HOME.parent, no actual live files.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with patch.object(f.supervisor,"HOME",root/"private-pack"):
                with f.supervisor.channel(self.job,"hardware") as samples:
                    self.assertEqual(stat.S_IMODE(os.fstat(samples.fileno()).st_mode),0o600)
                    self.assertEqual(samples.write(self.hw.encode()),len(self.hw))
                    with self.assertRaises(FileExistsError):
                        f.supervisor.channel(self.job,"hardware")
                    attached=io.BytesIO()
                    f.supervisor.attach(self.job,"hardware",samples,attached)
                    self.assertTrue(attached.getvalue().endswith(self.hw.encode()))
                existing=root/f"hardware.{self.job}.log"
                self.assertEqual(existing.read_bytes(),self.hw.encode())
                alias=root/f"stderr.{self.job}.log"
                alias.symlink_to(existing)
                with self.assertRaises(OSError):
                    f.supervisor.channel(self.job,"stderr")
                self.assertEqual(existing.read_bytes(),self.hw.encode())
                for uid,name in (("../invalid","stderr"),(self.job,"stdout"),("0"*31,"hardware")):
                    with self.assertRaises(ValueError):
                        f.supervisor.channel(uid,name)

    def test_clock_bounds(self):
        start,ready,end=1_000_000_000,1_400_000_000,1_900_000_000
        _,clock,lease=f.clock(start,ready,end,timed=True)
        r=dict(self.r,**clock,ledger_row=dict(lease,max_sec=300),ready_monotonic_ns=ready-1,
               collection_interval_ns=[ready+1,end-1])
        frames=[dict(monotonic_ns=t,epoch=(f.OFFSET+t)/1e9) for t in (start,ready,end)]
        attest.clocks(r,frames)
        for key,value in (("collection_interval_ns",[start,end]),("collection_interval_ns",[ready,end+1]),
                          ("ready_monotonic_ns",ready+1),("client_started_ns",start+1),
                          ("client_started_epoch_ns",f.OFFSET-1_000_000_000),
                          ("ready_epoch_ns",f.OFFSET+ready+150_000_000),
                          ("ready_seconds",0.0001),("client_started_s",1.3)):
            with self.assertRaises(ValueError):
                attest.clocks(dict(r,**{key:value}),frames)
        for key,delta in (("created",1),("changed",-1)):
            changed=deepcopy(r)
            changed["ledger_row"][key]+=delta
            with self.assertRaises(ValueError):
                attest.clocks(changed,frames)
        timed=dict(r,guard_sha256=attest.TIMED_GUARD,hardware_interval_ns=[start,end])
        f.finish(timed,end)
        attest.clocks(timed,frames)
        for key,value in (("final_ns",True),("health_observed_ns",ready-2),
                          ("wall",timed["wall"]+0.001),("health_observed_ns",ready+1),
                          ("ledger_row",dict(r["ledger_row"],wait=29))):
            with self.assertRaises(ValueError):
                attest.clocks(dict(timed,**{key:value}),frames)
        for name in ("wall","health_observed_ns","final_ns"):
            bad=deepcopy(timed)
            del bad[name]
            with self.assertRaises(ValueError):
                attest.clocks(bad,frames)
        early=dict(timed,final_ns=end-1,wall=(end-1-timed['client_started_ns'])/1e9)
        with self.assertRaises(ValueError):
            attest.clocks(early,frames)

    def test_supervisor_admission_and_finalization(self):
        state=dict(self.r,guard_sha256=attest.PULSE_GUARD,peaks=[60,70,117],
                   hardware_interval_ns=[1,900],ready_monotonic_ns=300,
                   ready_temperature=[60,70,117,0,300],
                   ready_ns=320,health_observed_ns=315,
                   collection_interval_ns=[350,650],attempts=[])
        head="HY41PULSE 0 100 101 56 66 116 0\n"
        ready="HY41PULSE 1 300 301 60 70 117 0\n"
        last="HY41PULSE 2 700 701 60 70 117 0\n"
        peak="peak HBM, junction, VrMem1 raw [60, 70, 117]\n"
        def verify(body):
            report=deepcopy(state)
            log=self.native+f.attach(self.job,self.hw,body)+self.end
            attest.channels(report,log)
            attest.pulses(report,log)
        verify(head+ready+last+peak)
        for altered in ("57 66 116","56 66 117","60 70 117"):
            warm=head.replace("56 66 116",altered)
            with self.assertRaisesRegex(ValueError,"startup pulse"):
                verify(warm+ready+last+peak)
            with self.assertRaisesRegex(ValueError,"startup pulse"):
                verify(warm+ready+last.replace("60 70 117","56 66 116")+peak)
        with self.assertRaisesRegex(ValueError,"peak before final pulse"):
            verify(head+ready+peak+last)
        with self.assertRaisesRegex(ValueError,"READY ahead"):
            verify(head+ready.replace("300 301","300 316")+last+peak)
        # A cool startup reading may predate the completed file publication.
        # Here the 300 ns pulse is the first cold one. Deadline is the health
        # observation, even though the READY models receipt was written later.
        state["ready_temperature"]=[56,66,116,0,300]
        warm=head.replace("56 66 116","60 70 117")
        cold=ready.replace("60 70 117","56 66 116")
        verify(warm+cold.replace("300 301","300 315")+last+peak)
        for late in (316,320,400):
            with self.assertRaisesRegex(ValueError,"startup pulse"):
                verify(warm+cold.replace("300 301",f"300 {late}")+last+peak)

    def test_isolated_launch_marker(self):
        state=dict(self.r,guard_sha256=attest.TIMED_GUARD,peaks=[60,70,117],
                   hardware_interval_ns=[1,900],ready_monotonic_ns=300,
                   ready_temperature=[60,70,117,0,300],ready_ns=320,health_observed_ns=315,
                   collection_interval_ns=[350,650],attempts=[])
        head="HY41PULSE 0 100 101 56 66 116 0\n"
        child="HY41CHILD 0 100 102 104 12345\n"
        ready="HY41PULSE 1 300 301 60 70 117 0\n"
        last="HY41PULSE 2 700 701 60 70 117 0\n"
        peak="peak HBM, junction, VrMem1 raw [60, 70, 117]\n"
        def verify(body,guard=attest.TIMED_GUARD):
            report=deepcopy(state)
            report["guard_sha256"]=guard
            log=self.native+f.attach(self.job,self.hw,body+peak)+self.end
            attest.channels(report,log)
            attest.pulses(report,log)
            return report
        body=head+child+ready+last
        check=dict(sequence=0,sample_ns=100,before_ns=102,after_ns=104,pid=12345)
        self.assertEqual(verify(body)["child_launch"],check)
        with self.assertRaisesRegex(ValueError,"unexpected launch"):
            verify(body,attest.PULSE_GUARD)
        for text in (head+ready+last,head+child+child+ready+last,child+head+ready+last,
                     head+ready+child+last,head+ready+last+child,
                     body.replace(" 102 104"," 100 104"),body.replace(" 102 104"," 105 104"),
                     body.replace(" 102 104"," 102 301"),body.replace(" 12345"," 1"),
                     body.replace(" 12345"," 009"),body.replace("CHILD 0","CHILD 1"),
                     body.replace("CHILD 0 100","CHILD 0 99"),body.replace("CHILD 0","CHILD 00")):
            with self.subTest(text=text),self.assertRaises(ValueError):
                verify(text)
        # A post-READY snapshot must be committed by the HTTP request,
        # even when the sample itself is within the allowed age window.
        state["attempts"]=[dict(temperature=[56,66,116,0,400],start=500/1e9,wall=50/1e9)]
        checkpoint=head+child+ready+"HY41PULSE 2 400 500 56 66 116 0\n"+last.replace(" 2 "," 3 ")
        verify(checkpoint)
        for committed in (501,540,601):
            with self.subTest(committed=committed),self.assertRaises(ValueError):
                verify(checkpoint.replace("400 500",f"400 {committed}"))


if __name__=="__main__":
    unittest.main(verbosity=2)
