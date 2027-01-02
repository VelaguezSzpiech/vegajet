#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Test-only evidence in private temporary dirs, with synthetic-boundary interlock.

Transport replays two old, uncached raw traces. All lifecycle fields and the
cut variations are synthetic. No queue, server, socket or card is accessed.
"""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import os
import re
from pathlib import Path
import tempfile
import time
import unittest

from test_r03 import BASE, CTX, ROOT, Transport, c, compare_runs, fixture_response, observed, synthetic_cut
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import channel_fixture as channels


def save(path, data):
    path.write_text(json.dumps(data, allow_nan=False) + "\n")


def sample(ns):
    errors = {k: {"ue": 0, "ce": 0} for k in ("umc", "gfx", "sdma", "mmhub")}
    errors["umc"]["de"] = 0
    return dict(monotonic_ns=ns, epoch=1700000000 + ns/1e9,
                cards=[dict(uid=uid, mem_mC=50000, junction_mC=60000, watts=200,
                            errors=errors, sclk=1200, mclk=1000)
                       for uid in ("a000000000000001", "a000000000000002", "a000000000000003")])


def serialize(out, r):
    names = {p.name: c.sha(p) for p in out.iterdir() if p.name != "live.json"}
    r.update(evidence_sha256=names, server_sha256=names["server.log"],
             receipt_sha256={k: v for k,v in names.items() if k not in ("job.json", "server.log")})
    save(out / "live.json", r)
    return c.sha(out / "live.json")


def first_only(tape):
    """Synthetic parser edge at the first striped verification row."""
    pre=tape.index("HY41V2 BEGIN ")
    stop=tape.index("HY41V2 BEGIN ",pre+1)
    text=tape[:stop]+tape[tape.index("address check: 14130",stop):]
    turn,=c.controls("first",CTX)
    text=text.replace("d4817e9e401152a8",turn.identity()["input"])
    text=text.replace("prompt=2633","prompt=2049").replace("2633 tokens","2049 tokens")
    text=text.replace("21 batches","17 batches")
    text=re.sub(r" at=(\d+)",lambda m:f" at={int(m[1])-584}",text)
    selected=[*range(511),512]
    def block(m):
        i=int(m[1])
        return f" offset={i} ids="+",".join(map(str,selected[i:i+32]))
    return re.sub(r" offset=(\d+) ids=[0-9,]+",block,text)


def assemble(out, mode, index, phase="canary"):
    # Reuse known-good native raw trace syntax. Strip old, unrelated admission.
    _, traces = observed.historical(BASE, "r2633b")
    tape = (BASE / "r2633b/server.log").read_text()
    tape = tape[tape.index("ready on http://127.0.0.1:57929,"):]
    if phase=="first":
        tape=first_only(tape)
        traces,_=c.parse(tape,"control",CTX)
    if mode == "cut":
        tape = synthetic_cut(tape)
    ident = f"{index:032x}"
    pin = c.PINS[mode]
    pack = c.archive_pack(mode, pin)
    identity = c.auth_pack(pack, mode, pin)
    arm = (pack / "build/engines/hy41/arm.txt").read_text().strip()
    model = json.loads((pack / "assets.json").read_text())["model"]
    replies = [fixture_response(t, i) for i,t in enumerate(traces.values())]
    stub = Transport(out, mode, tape, replies,phase)
    campaign = c.Campaign(stub, identity, arm)
    stub.log = out / "server.log"
    stub.a.sources = c.sources()
    sources = c.live.attest.manifest(stub, c.live.PROJECT, pack, c.live.HERE)
    sources = {(str(c.live.PACK / Path(k).relative_to(pack)) if Path(k).is_relative_to(pack) else k): v
               for k,v in sources.items()}
    plan = dict(command=[str(c.live.PROJECT/"card.sh"), "live", "300", "30", "--",
                         str(c.live.PACK/"serve.sh"), "57929", str(CTX), "--stock",
                         "--reset-far-padding", "--trace-committed", "2"],
                stage="protocol", context=CTX, stock=True, weight_kind="stock", reset=True, trace=2, pack=pin,
                input_hashes=sources, source_sha256=c.live.SOURCE_SHA, synthetic_fixture=True)
    for key in ("r03_boot", "variant", "mode", "phase", "identity", "scope",
                "expected_turns", "require_pairs"):
        plan[key]=deepcopy(stub.report[key])
    save(out / "plan.json", plan)
    save(out / "prequeue.json", dict(mode="managed",grants_ownership=False,requested=[0,1,2],queue_clear_cards=[0,1,2],
                                     blocked_by=[],jobs=[],result="preflight_passed"))
    ledger = dict(id=ident, uid=os.getuid(), cards=[0,1,2], mask=7, op="run", state="drained",
                  max_sec=300, purpose="hy41-live")
    save(out / "job.json", ledger)
    first = time.monotonic_ns()
    (out / "ready.frame").write_text(f"50 55 113 0 {first-3_000_000}\n")
    launch = dict(initial=sample(first), job=ident, host=identity["host"],
                  command=["/usr/bin/python3", "-IB", str(c.live.PACK/"vegajet-run"), "serve",
                           "hy41", "--model", model, "--port", "57929", "--ctx", str(CTX),
                           "--stock", "--trace-committed", "2", "--reset-far-padding"])
    stamp = time.monotonic_ns()
    save(out / "ready.json", dict(launch=launch,
         health=dict(model="hy4.1-flash", temperature=[50,60,111,0,stamp], context=CTX,
                     active_slots=1, waiting=0, status="ok", weights="stock"),
         models=dict(data=[dict(id="hy4.1-flash", context_length=CTX, max_model_len=CTX)])))
    stub.report.update(**plan, job=ident, server_rc=0, drained=True, ledger_row=ledger,
                       launch=launch, ready_monotonic_ns=stamp, ready_temperature=[50,60,111,0,stamp],
                       status="OBSERVATION_ONLY" if len(traces)==1 else "COLLECTED", native_count=len(traces),
                       guard_sha256=c.sha(pack/"build/engines/hy41/guarded.py"))
    with redirect_stdout(io.StringIO()):
        campaign.run()
    last = time.monotonic_ns()
    stub.report["collection_interval_ns"] = [stamp,last]
    markers = "".join("HY41 hardware " + json.dumps(sample(ts)) + "\n"
                      for ts in range(first+1,last,1_000_000_000))
    if stub.report["guard_sha256"] == c.live.attest.PULSE_GUARD:
        ticks = {ts: [65,76,116,0] for ts in (*range(first, last, 200_000_000), last)}
        ticks[stamp] = stub.report["ready_temperature"][:4]
        for turn in stub.report["attempts"]:
            ticks[turn["temperature"][4]] = turn["temperature"][:4]
        markers += "".join(f"HY41PULSE {i} {ts} {ts} " + " ".join(map(str,ticks[ts])) + "\n"
                           for i,ts in enumerate(sorted(ticks)))
    raw = stub.log.read_text().replace("address check: 14130", f"HY41 shutdown {ident} requested\naddress check: 14130")
    if b"HY41 channel " in (pack/"server.py").read_bytes():
        launch["channels"] = 1
        base,clock,lease = channels.clock(first, stamp, last,timed=True)
        ledger.update(lease)
        save(out / "job.json", ledger)
        plan.update(base)
        save(out / "plan.json", plan)
        ready = json.loads((out / "ready.json").read_bytes())
        ready.update(clock=clock,launch=launch)
        save(out / "ready.json", ready)
        stub.report.update(clock)
        channels.finish(stub.report,last)
        stub.report.update(ledger_row=ledger,launch=launch)
        peak = "peak HBM, junction, VrMem1 raw [65, 76, 116]\n"
        assert raw.endswith(peak)
        raw = raw[:-len(peak)] + channels.observer(ident,first,last,sample,[65,76,116],
                      stub.report["ready_temperature"],stub.report["attempts"],
                      timed=stub.report["guard_sha256"] in c.live.attest.TIMED_GUARDS,
                      split=stub.report["guard_sha256"] in c.live.attest.SPLIT_GUARDS)
        markers = ""
    log = "HY41 live " + json.dumps(launch) + "\n" + markers + raw + "HY41 final " + json.dumps(sample(last)) + "\n"
    stub.log.write_text(log)
    c.live.attest.telemetry(stub.report, log)
    return serialize(out, stub.report)


class Archive(unittest.TestCase):
    def test_native_terminal_archives(self):
        # Bound actual terminal records across tiled-reader heads (2048)
        # and recomputed one-row heads. No claimed cut in these originals.
        pins={
            "r2633a":"c03d72e894abbec8c5245f2cef9d56dbd1c09f4f3e2736826fead43e0cfb2e95",
            "r2633b":"c63afe8dffea8892b1973c9c2dd868a08ccdc76de68132fd13c96bf4cf6e0bb3",
            "n6korder":"0736a7c3a70cfdc6f33f16ffef5fbcf6a9aaf63793ef4adc93127a083a7159cc",
            "n6jorder":"774c2a4bbc2d5e59de2bf2aa510bdee4c2da732809d4401ccac736a42108085b",
            "serialfour1a":"52ffd8855c61ee0bf1ca72d74743cf186f34f12aa1fe2330492b619dba4a6ad6",
        }
        cases=near=0
        for name,pin in pins.items():
            path=BASE/name/"server.log"
            self.assertEqual(c.sha(path),pin)
            log=path.read_text()
            traces=c.live.read_trace(log.splitlines(True))
            compare_runs.native_output(log,traces)
            cases+=len(traces)
            near+=sum(t["begin"]["prompt"]==2048 for t in traces.values())
            with self.assertRaisesRegex(ValueError,"native rank digest drift"):
                compare_runs.native_output(log.replace("best logits, hash ","best logits, hash f",1),traces)
        self.assertEqual((cases,near),(22,2))

    def fixture(self, mode, index,phase="canary"):
        scratch=Path(os.environ.get("TMPDIR",str(BASE))).resolve(strict=True)
        self.assertTrue(scratch!=Path("/srv/dev-bulk") and scratch.is_relative_to("/srv/dev-bulk"))
        d = tempfile.TemporaryDirectory(prefix=".synthetic-r03-", dir=scratch)
        self.addCleanup(d.cleanup)
        out = Path(d.name)
        return out, assemble(out, mode, index,phase)

    def test_first_2049(self):
        trials=[]
        for i,mode in enumerate(("control","cut","control"),1):
            out,pin=self.fixture(mode,i,"first")
            trial=compare_runs.check_run(out,pin,synthetic=True)
            summary=compare_runs.single(trial)
            self.assertEqual(summary["status"],"OBSERVATION_ONLY")
            self.assertEqual(summary["phase"],"first")
            cell,=summary["cells"]
            self.assertEqual((cell["prompt"],cell["commits"],cell["omitted"]),
                             (2049,12,35 if mode=="cut" else 0))
            self.assertEqual((cell["tiles"],cell["selections"]),(252,6))
            trials.append(trial)
        self.assertEqual(compare_runs.combine(trials)["status"],"EXACT_DIAGNOSTIC")
        for field in ("native_count","expected_turns"):
            altered=deepcopy(trials[-1][0])
            altered[field]=True
            with self.assertRaises(ValueError):
                compare_runs.check_run(out,serialize(out,altered),synthetic=True)

    def test_archived_aba(self):
        runs = []
        for i, mode in enumerate(("control", "cut", "control"), 1):
            out, receipt = self.fixture(mode, i)
            with self.assertRaisesRegex(ValueError, "synthetic evidence boundary"):
                compare_runs.check_run(out, receipt)
            runs.append(compare_runs.check_run(out, receipt, synthetic=True))
            summary=compare_runs.single(runs[-1])
            self.assertEqual(summary["status"],"OBSERVATION_ONLY")
            self.assertIs(summary["synthetic_fixture"],True)
            self.assertEqual([(t["cut"],t["tiles"],t["selections"],t["commits"]) for t in summary["cells"]],
                             [(mode=="cut",252,6,12)]*2)
        result = compare_runs.combine(runs)
        self.assertEqual(result["status"], "EXACT_DIAGNOSTIC")
        self.assertEqual([(row["cut"], len(row["comparisons"])) for row in result["cells"]],
                         [([False, True, False], 3)] * 2)
        self.assertIs(result["synthetic_fixture"], True)
        with self.assertRaisesRegex(ValueError, "chronological"):
            compare_runs.combine(list(reversed(runs)))
        overlapping=deepcopy(runs)
        overlapping[1][0]["client_started_ns"]=overlapping[0][0]["final_ns"]
        with self.assertRaisesRegex(ValueError,"chronological"):
            compare_runs.combine(overlapping)
        for field, value in (("r03_boot","0"*64), ("synthetic_fixture",False),
                             ("hardware_interval_ns",runs[0][0]["hardware_interval_ns"])):
            false = deepcopy(runs)
            false[1][0][field] = value
            with self.assertRaises(ValueError):
                compare_runs.combine(false)
        stamp = runs[2][0]["ready_monotonic_ns"]
        for value in (None, [stamp,stamp+1]):
            bad = deepcopy(runs[2][0])
            if value is None:
                del bad["collection_interval_ns"]
            else:
                bad["collection_interval_ns"] = value
            forged = serialize(out,bad)
            with self.assertRaises(ValueError):
                compare_runs.check_run(out,forged,synthetic=True)

    def test_strict_numbers(self):
        for value in ("1e9999", "-1e9999", "NaN", "Infinity", "-Infinity"):
            with self.assertRaisesRegex(ValueError, "nonfinite evidence"):
                compare_runs.decode('{"v":' + value + '}')

    def test_resealed_unregistered_d02(self):
        for i,mode in enumerate(("control","cut"),10):
            out,pin=self.fixture(mode,i)
            r,_=compare_runs.check_run(out,pin,synthetic=True)
            original=deepcopy(r)
            log=out/"server.log"
            for selector in ("D02","D01_D02",None,""):
                with self.assertRaisesRegex(ValueError,"R03 base-only selector"):
                    compare_runs.check_run(out,serialize(out,dict(r,selector=selector)),synthetic=True)
            log.write_text(channels.extra_module(log.read_text(),r,c.live.attest))
            with self.assertRaisesRegex(ValueError,"R03 base-only selector"):
                compare_runs.check_run(out,serialize(out,r),synthetic=True)
            del r["selector"]
            with self.assertRaisesRegex(ValueError,"R03 base-only registration"):
                compare_runs.check_run(out,serialize(out,r),synthetic=True)
            r["loaded_modules"]=original["loaded_modules"]
            with self.assertRaises(ValueError):
                compare_runs.check_run(out,serialize(out,r),synthetic=True)

    def test_redigested_faults(self):
        out, receipt = self.fixture("cut", 4)
        r, _ = compare_runs.check_run(out, receipt, synthetic=True)
        path=out/"plan.json"
        plan=json.loads(path.read_text())
        missing=deepcopy(r)
        del missing["weight_kind"]
        for bad in (missing,dict(r,weight_kind="hybrid-first-plane"),dict(r,weight_kind=None)):
            with self.assertRaisesRegex(ValueError,"R03 plan mismatch weight_kind"):
                compare_runs.check_run(out,serialize(out,bad),synthetic=True)
        for key,value in (("r03_boot","0"*64),("variant","r02"),("phase","history"),
                          ("weight_kind","q08-full"),
                          ("mode","control"),("identity",{}),("scope","certified"),
                          ("expected_turns",True),("require_pairs",1)):
            save(path,dict(plan,**{key:value}))
            forged=serialize(out,deepcopy(r))
            with self.assertRaisesRegex(ValueError,"R03 plan mismatch "+key):
                compare_runs.check_run(out,forged,synthetic=True)
        save(path,plan)
        serialize(out,deepcopy(r))
        stamp=r["ready_monotonic_ns"]
        for update in (dict(wall=0.0),dict(final_ns=stamp),dict(server_rc=False),
                       dict(shutdown_errors=[]),dict(error=""),dict(native_count=2.0),
                       dict(final_ns=stamp,wall=(stamp-r["client_started_ns"])/1e9),
                       dict(health_observed_ns=stamp-1),dict(child_launch={}),
                       dict(child_diagnostics={}),dict(observer_channels={}),
                       dict(loaded_modules=dict(r["loaded_modules"],per_rank=196)),
                       dict(loaded_modules=dict(r["loaded_modules"],d02=0)),
                       dict(child_launch=dict(r["child_launch"],pid=99999))):
            forged=serialize(out,dict(deepcopy(r),**update))
            with self.assertRaises(ValueError,msg=update):
                compare_runs.check_run(out,forged,synthetic=True)
        serialize(out,deepcopy(r))
        for name, old, new in [
            ("server.log", '"sclk": 1200', '"sclk": 0'),
            ("server.log", '"sclk": 1200', '"sclk": 0, "sclk": 1200'),
            ("server.log", "HY41 hardware {", 'HY41 hardware {"cards": [], '),
            ("server.log", "HY41 final {", 'HY41 final {"cards": [], '),
            ("server.log", "HY41PULSE 0 ", "HY41PULSE 1 "),
            ("server.log", "HY41CHILD 0 ", "HY41CHILD 1 "),
            ("server.log", " 50 60 111 0\n", " 50 60 112 0\n"),
            ("server.log", '"ue": 0', '"ue": 1'),
            ("server.log", "MEASURED COPY", "DELETED"),
            ("server.log", "2633 tokens in, out: 17", "2633 tokens in, out: 16"),
            ("server.log", "36 best logits", "35 best logits"),
            ("server.log", "eb31d64eaac45e94", "eb31d64eaac45e95"),
            ("server.log", "BITS entry 0", "HY41Q07\nBITS entry 0"),
            ("ready.frame", "50 55 113 0", "50 55 117 0"),
            ("ready.frame", str(r["client_started_ns"]-1_000_000), str(r["client_started_ns"]+1)),
            ("ready.frame", str(r["client_started_ns"]-1_000_000), str(r["client_started_ns"]-750_000_001)),
            ("prequeue.json", '"jobs": []', '"jobs": [9]'),
            ("prequeue.json", '"mode": "managed"', '"mode": "other"'),
            ("prequeue.json", '"requested": [0, 1, 2]', '"requested": [false, 1, 2]'),
            ("prequeue.json", '"queue_clear_cards": [0, 1, 2]', '"queue_clear_cards": [0, true, 2]'),
            ("job.json", '"state": "drained"', '"state": "running"'),
            ("job.json", '"wait": 30', '"wait": 29'),
            ("ready.json", '"waiting": 0', '"waiting": 1'),
            ("ready.json", '"waiting": 0', '"waiting": false'),
            ("ready.json", '"max_model_len": 262144', '"max_model_len": 262143'),
            ("ready.json", '"health_observed_ns": ', '"health_observed_ns": 1, "other": '),
            ("ready.json", '"submitted_ns": ', '"submitted_ns": 1, "other": '),
            ("ready.json", '"waiting": 0', '"waiting": 1, "waiting": 0'),
            ("plan.json", '"reset": true', '"reset": false'),
            ("plan.json", '"synthetic_fixture": true', '"synthetic_fixture": false'),
            ("wire-000.json", '"text": "', '"text": "detached'),
            ("turn-001.json", '"reused_tokens": 0', '"reused_tokens": 1')]:
            path = out / name
            before = path.read_text()
            self.assertIn(old, before, name)
            path.write_text(before.replace(old,new,1))
            forged = serialize(out,deepcopy(r))
            with self.assertRaises(ValueError,msg=(name,old)):
                compare_runs.check_run(out, forged, synthetic=True)
            path.write_text(before)
            serialize(out, deepcopy(r))
        compare_runs.check_run(out, receipt, synthetic=True)


if __name__ == "__main__":
    unittest.main()
