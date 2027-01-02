#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only R03 fault injection. No sockets, child processes, queues or devices."""
import copy
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collect as c
import compare_runs
import observed
from r03_trace import parse, descriptors

ROOT = c.package.ROOT
BASE = ROOT.parents[1]
CTX = 262144


def synthetic_cut(tape):
    """Transform copies of old control logs in memory for parser fault tests only."""
    active = None
    lines = []
    for line in tape.splitlines(keepends=True):
        if line.startswith("HY41V2 READER "):
            active = re.search("case=([^ ]+)", line)[1]
            n = int(re.search(" at=([0-9]+)", line)[1])
            keep, skip = descriptors(n, CTX)
            line = (f"HY41R03 CUT case={active} prompt={n} rank_launches={keep} omitted={skip} "
                    "group_down=0 hidden_up=0\n")
        elif line.startswith("PROMPT case ") and "the prefill itself" in line:
            continue
        elif active and line.startswith("HY41V2 ROW "):
            best = max(struct.unpack(">f", bytes.fromhex(h))[0] for h in
                       re.findall(r"r[012]=([a-f0-9]{8}):", line))
        elif line.startswith("MEASURED PROMPT "):
            line = line.split(", value ")[0] + f", value {best:.4f}\n"
            active = None
        lines.append(line)
    return "".join(lines)


def fixture_response(trace, i):
    ids = [row["id"] for row in trace["rows"]]
    n = trace["begin"]["prompt"]
    return dict(model="hy4.1-flash", object="text_completion", created=0, id=f"cmpl-{i:032x}",
                choices=[dict(index=0, text=c.expected_text(ids,"length"), finish_reason="length")], token_ids=ids,
                usage=dict(prompt_tokens=n, completion_tokens=len(ids), total_tokens=n+len(ids),
                           prompt_tokens_details=dict(cached_tokens=0)),
                timings=dict(prefix_source="miss", reused_tokens=0, prompt_ms=2500, decode_ms=121.5,
                             first_token_ms=2510, rounds=11, queue_ms=.5, drafts_offered=0, drafts_taken=0))


class Transport:
    """The real Client evidence methods run against an isolated, memory-fed log."""
    remember = c.live.Client.remember
    bind = c.live.Client.bind

    def __init__(self, path, mode, tape, responses, phase="canary"):
        self.a = SimpleNamespace(phase=phase, ctx=CTX, mode=mode, out=path)
        self.report = dict(attempts=[], pairs=[])
        self.trace_count = 0
        self.end = time.monotonic() + 300
        self.frozen_events, self.frozen_files, self.frozen_copy = {}, {}, {}
        self.log = path / "synthetic-only.log"
        self.tape = [m.start() for m in re.finditer("^HY41V2 BEGIN ", tape, re.M)]
        self.parts = (tape,) if len(self.tape)==1 else (tape[:self.tape[1]], tape[self.tape[1]:])
        self.responses = responses

    def cool(self):
        return [50, 60, 110, 0, time.monotonic_ns()]

    def request(self, path, payload):
        if path != "/v1/completions" or payload != c.controls(self.a.phase, CTX)[self.trace_count].request():
            raise AssertionError("request changed")
        with self.log.open("a") as output:
            output.write(self.parts[self.trace_count])
        return self.responses[self.trace_count]


class Faults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.trace = observed.historical(BASE, "r2633b")
        cls.original = (BASE / "r2633b/server.log").read_text()
        cls.cut = synthetic_cut(cls.original)
        cls.arm = (c.package.REFERENCE / "arm.txt").read_text().strip()
        cls.cases = c.controls("canary", CTX)
        cls.key = next(iter(cls.trace))
        cls.counter = c.proposals.parse(cls.original)[cls.key]

    def run_fixture(self, mode="cut", tape=None):
        scratch=Path(os.environ.get("TMPDIR",str(ROOT))).resolve(strict=True)
        self.assertTrue(scratch!=Path("/srv/dev-bulk") and scratch.is_relative_to("/srv/dev-bulk"))
        d = tempfile.TemporaryDirectory(dir=scratch, prefix="synthetic-only-")
        self.addCleanup(d.cleanup)
        responses = [fixture_response(t, i) for i, t in enumerate(self.trace.values())]
        tape = tape or (self.cut if mode == "cut" else self.original)
        t = Transport(Path(d.name), mode, tape, responses)
        campaign = c.Campaign(t, {"scope": "synthetic"}, self.arm)
        with redirect_stdout(io.StringIO()):
            campaign.run()
        return t

    def test_signed_observation(self):
        result = observed.evaluate(BASE)
        self.assertEqual(result["all"], dict(cases=9, tokens_equal=9, values=27,
                         values_equal=0, rank_ids_equal=27))
        self.assertEqual(result["reset_on"]["values_equal"], 0)

    def test_guarded_runtime(self):
        for mode, pin in c.PINS.items():
            pk = c.archive_pack(mode, pin)
            identity = c.auth_pack(pk, mode, pin)
            self.assertEqual(identity["host"], c.package.PULSE_HOST)
            self.assertEqual(identity["guard"], c.live.attest.PAIRED_GUARD)
            previous = c.HISTORICAL_SPLIT[mode]
            old_split = c.auth_pack(c.archive_pack(mode, previous), mode, previous)
            self.assertEqual(old_split["guard"], c.live.attest.SPLIT_GUARD)
            previous = c.HISTORICAL_TIMED[mode]
            old_timed = c.auth_pack(c.archive_pack(mode, previous), mode, previous)
            self.assertEqual(old_timed["guard"], c.live.attest.TIMED_GUARD)
            old_channel = c.CHANNELS[mode]
            old_identity = c.auth_pack(c.archive_pack(mode,old_channel), mode, old_channel)
            self.assertEqual(old_identity["guard"], c.live.attest.PULSE_GUARD)
            old = c.LEGACY[mode]
            self.assertEqual(c.auth_pack(c.archive_pack(mode,old), mode, old)["host"], c.package.HOST)
            with self.assertRaises(ValueError):
                c.auth_pack(pk, "cut" if mode == "control" else "control", pin)
            with self.assertRaises(ValueError):
                c.auth_pack(pk, mode, "0"*64)

    def test_adapter_envelope(self):
        # Exercise the actual staged adapter through argv/env construction.
        # Stop in front of Popen and use inert descriptor numbers, no OS pipe.
        for mode, pin in c.PINS.items():
            pk = c.archive_pack(mode, pin)
            c.auth_pack(pk, mode, pin)
            h = str(pk/"build/engines/hy41")
            raw = (Path(h)/"hy41_serve.py").read_text()
            fragment = raw[raw.index("    def start(self):"):raw.index("        self.p = subprocess.Popen")]
            self.assertNotIn("subprocess", fragment)
            a = SimpleNamespace(mod=h, engine=h+"/hy41_flash", stock=True, prefix_ram=False,
                                more="", no_drafts=False, ctx=CTX)
            env = dict(HY41_TRACE_COMMITTED="2", HY41_RESET_FAR_PADDING="1")
            def source(name, *args):
                if str(name) == h + "/arm.txt":
                    return io.StringIO(self.arm)
                return open(name, *args)
            scope = dict(a=a, H=h, W="work", X="model", CACHE="q5", open=source,
                         os=SimpleNamespace(pipe=lambda: (3, 4), environ=env, getenv=env.get))
            exec("class Inspect:\n" + fragment + "        return cmd, env\n", scope)
            launch = scope["Inspect"]().start
            for ctx in (262144, 524288, 1048576):
                a.ctx = ctx
                cmd, actual = launch()
                self.assertEqual(actual["HY41_R03_CUT"], c.package.MODES[mode].strip())
                for k, expected in (("--cache", "q8" if ctx == CTX else "q5"), ("--arm", self.arm),
                                    ("--prompt-way", "31"), ("--prompt-rows", "128"),
                                    ("--context", str(ctx)), ("--spec-conf", "0.80")):
                    self.assertEqual(cmd[cmd.index(k)+1], expected)
            for k, value in [("mod", "other"), ("engine", "other"), ("stock", False),
                             ("prefix_ram", True), ("ctx", 8192), ("more", "--ctx")]:
                old = getattr(a,k)
                setattr(a,k,value)
                with self.assertRaises(SystemExit):
                    launch()
                setattr(a,k,old)
            for k in ("HY41_R03_CUT", "HY41_OVERLAY_BASE", "HY41_TRACE_COMMITTED",
                      "HY41_RESET_FAR_PADDING"):
                old = env.get(k)
                env[k] = "0"
                with self.assertRaises(SystemExit):
                    launch()
                if old is None:
                    del env[k]
                else:
                    env[k] = old

    def test_ab(self):
        def sample(mode, key, tape):
            transport = self.run_fixture(mode, tape)
            tick = time.monotonic_ns()
            report = dict(transport.report, context=CTX, job=key, synthetic_fixture=True,
                          hardware_interval_ns=[tick,tick+1],client_started_ns=tick-1,final_ns=tick+2)
            return report, parse(tape, mode, CTX)[0]
        a = sample("control", "synthetic A", self.original)
        b = sample("cut", "synthetic B", self.cut)
        a2 = sample("control", "synthetic A2", self.original)
        exact = compare_runs.combine([a,b,a2])
        self.assertEqual(exact["status"], "EXACT_DIAGNOSTIC")
        self.assertEqual(exact["cells"][0]["cut"], [False, True, False])
        self.assertEqual(len(exact["cells"][0]["comparisons"]), 3)
        broken = sample("cut", "synthetic mutated", self.cut.replace("419ed4c8","419ed4c9"))
        self.assertEqual(compare_runs.combine([a,broken])["status"], "HOLD_DRIFT")
        for runs in [[a,a2],[a,b,a],[a2],[a2,b,b]]:
            with self.assertRaises(ValueError):
                compare_runs.combine(runs)
        with self.assertRaises(ValueError):
            compare_runs.check_run(BASE/"n8stock", "0"*64)

    def test_options(self):
        argv = ["--live", "--mode", "control", "--phase", "canary", "--pin", c.PINS["control"],
                "--out", str(BASE / "never-created"), "--ctx", str(CTX), "--seconds", "300", "--reset",
                "--trace", "2"]
        a = c.options(argv)
        self.assertEqual((a.stage, a.variant, a.overlay, a.prefix_ram), ("protocol", "r03", False, False))
        self.assertTrue(all(x.is_file() for x in a.sources))
        with self.assertRaises(ValueError):
            c.options([("cut" if x == "control" else x) for x in argv])
        with self.assertRaises(ValueError):
            c.options([("980k" if x == "canary" else x) for x in argv])
        for cmd in [argv[:-2], argv[:-1]+["1"], argv+["--overlay"], argv+["--prefix-ram"],
                    argv+["--g-replay"], [x for x in argv if x not in ("--live", "--reset")]]:
            with self.assertRaises(SystemExit), redirect_stderr():
                c.options(cmd)

    def test_staged_lengths(self):
        for ctx in (262144, 524288, 1048576):
            case, = c.controls("last", ctx)
            self.assertEqual((len(case.prompt), case.budget), (ctx-1, 1))
            self.assertEqual(len(c.controls("reserve", ctx)[0].prompt), ctx-4096)
        self.assertEqual([x.drafts for x in c.controls("fallback", CTX)], [False, True, False])

    def test_saved_controls(self):
        for name in ("r2633b", "r3497b"):
            _, traces = observed.historical(BASE, name)
            recovered, meta = parse((BASE/name/"server.log").read_text(), "control", CTX)
            self.assertEqual(traces, recovered)
            self.assertTrue(all(not v["shortened"] for v in meta.values()))

    def test_cut_has_no_reconstructed_reader(self):
        result, meta = parse(self.cut, "cut", CTX)
        for name, trace in result.items():
            self.assertEqual(trace, dict(self.trace[name], reader=None))
            self.assertEqual((len(trace["tiles"]), len(trace["selections"])), (252, 6))
            self.assertTrue(meta[name]["shortened"])
            self.assertEqual(meta[name]["omitted"], 35)

    def test_invalid_activation(self):
        for tape, mode, ctx in [(self.cut, "control", CTX), (self.original, "cut", CTX),
                                (self.cut, "cut", 1048576), (self.cut, "other", CTX)]:
            with self.assertRaises(ValueError):
                parse(tape, mode, ctx)

    def test_wrong_draft_path(self):
        ordinary = self.original.replace(" drafts=0 ", " drafts=1 ")
        parse(ordinary, "cut", CTX)
        with self.assertRaises(ValueError):
            parse(self.cut.replace(" drafts=0 ", " drafts=1 "), "cut", CTX)

    def test_malformed_or_detached_marker(self):
        line = next(x for x in self.cut.splitlines(True) if x.startswith("HY41R03"))
        for replacement in ["", line * 2, "prefix "+line, line.rstrip()+" bad=1\n",
                            line.replace("group_down=0", "group_down=1"),
                            line.replace(self.key, "ask-000000000000"),
                            line.replace("omitted=35", "omitted=36"),
                            line.replace("rank_launches=1795", "rank_launches=1747")]:
            with self.assertRaises(ValueError):
                parse(self.cut.replace(line, replacement, 1), "cut", CTX)
        with self.assertRaises(ValueError):
            parse(self.cut + line, "cut", CTX)

    def test_event_corruption(self):
        for field in ("TILE", "SELECT", "ROW", "END", "BEGIN"):
            needle = next(line for line in self.cut.splitlines(True) if line.startswith("HY41V2 "+field+" "))
            for patch in ("", needle*2, needle.replace("case=", "bad=")):
                with self.assertRaises(ValueError):
                    parse(self.cut.replace(needle, patch, 1), "cut", CTX)
        for k, v in [("detail=1", "detail=0"), ("reset=1", "reset=0"), ("kv=8", "kv=5"),
                     ("source=miss", "source=ram"), ("way 31", "way 32"), ("phase=reader", "phase=verify"),
                     ("rank=0", "rank=1"), ("layer=0", "layer=1"), ("offset=0", "offset=32"),
                     ("r0=419ed4c8", "r0=7fc00000"), ("first token 17", "first token 16"),
                     ("value 19.8539", "value 19.8527"), ("count=12", "count=11"),
                     ("switch back 360.0", "switch back 0.0")]:
            self.assertIn(k, self.cut)
            with self.assertRaises(ValueError, msg=k):
                parse(self.cut.replace(k, v, 1), "cut", CTX)

    def test_duplicate_or_wrong_reader_selection(self):
        m = re.search(r"^HY41V2 SELECT .*?ids=([0-9]+),([0-9]+),", self.cut, re.M)
        for pair in [(m[2], m[2]), (m[2], m[1]), ("999999", m[2])]:
            changed = self.cut[:m.start(1)] + ",".join(pair) + self.cut[m.end(2):]
            with self.assertRaises(ValueError):
                parse(changed, "cut", CTX)

    def test_response_damage(self):
        trace = self.trace[self.key]
        for field, altered in [("ids", True), ("ids", 0), ("finish", "stop"), ("text","detached"), ("usage", 12.0),
                               ("cache", False), ("rounds", 11.0), ("first", float("inf"))]:
            reply = fixture_response(trace, 1)
            if field == "ids":
                reply["token_ids"][0] = altered
            elif field == "text":
                reply["choices"][0]["text"] = altered
            elif field == "finish":
                reply["choices"][0]["finish_reason"] = altered
            elif field == "usage":
                reply["usage"]["completion_tokens"] = altered
            else:
                reply["timings"][{"cache": "reused_tokens", "rounds": "rounds",
                                  "first": "first_token_ms"}[field]] = altered
            with self.assertRaises(ValueError, msg=field):
                c.wire(self.cases[0], trace, reply, self.counter, self.arm)

    def test_terminal_eos(self):
        trace = copy.deepcopy(self.trace[self.key])
        reply = fixture_response(trace, 1)
        reply["token_ids"].pop()
        reply["choices"][0]["finish_reason"] = "stop"
        reply["choices"][0]["text"] = c.expected_text(reply["token_ids"], "stop")
        reply["usage"].update(completion_tokens=11, total_tokens=2644)
        trace["end"]["reason"] = "stop"
        trace["rows"][-1]["id"] = 120025
        self.assertEqual(c.wire(self.cases[0], trace, reply, self.counter, self.arm)["eos"], 120025)
        trace["rows"][-1]["id"] = 2
        with self.assertRaises(ValueError):
            c.wire(self.cases[0], trace, reply, self.counter, self.arm)

    def test_in_memory_callback(self):
        for mode in ("control", "cut"):
            t = self.run_fixture(mode)
            self.assertEqual(t.final_check(t.log.read_text()), 2)
            self.assertEqual(len(t.frozen_files), 4)
            self.assertTrue(t.report["pairs"][0]["diagnostic_match"])
            self.assertFalse(any(k in t.report for k in ("job", "server_rc", "status")))

    def test_late_substitution(self):
        t = self.run_fixture()
        for k, v in [("419ed4c8", "419ed4c9"), ("reading 5096.0", "reading 5095.9"),
                     ("of 11 rounds", "of 12 rounds"), ("HY41V2 END ", "HY41V2 END old=1 ")]:
            self.assertIn(k, self.cut)
            with self.assertRaises(ValueError):
                t.final_check(self.cut.replace(k, v, 1))
        with self.assertRaises(ValueError):
            t.final_check(self.cut + self.cut)
        f = t.a.out / "wire-000.json"
        f.write_text(f.read_text()+" ")
        with self.assertRaises(ValueError):
            t.final_check(self.cut)

    def test_changed_pairs(self):
        t = self.run_fixture()
        t.report["pairs"][0]["diagnostic_match"] = False
        with self.assertRaises(ValueError):
            t.final_check(self.cut)

    def test_first_difference(self):
        tape = self.cut.replace("419ed4c8", "419ed4c9", 1)
        t = self.run_fixture(tape=tape)
        verdict, = t.report["pairs"]
        self.assertFalse(verdict["commits_match"])
        self.assertTrue(verdict["ids_equal"])
        self.assertEqual(verdict["first_difference"]["rank"], 0)
        self.assertEqual(verdict["first_difference"]["position"], 2633)
        m = re.search(r"phase=reader .*? data=([0-9a-f]{16})", self.cut)
        tape = self.cut[:m.start(1)] + "0"*16 + self.cut[m.end(1):]
        t = self.run_fixture(tape=tape)
        verdict, = t.report["pairs"]
        self.assertTrue(verdict["commits_match"])
        self.assertFalse(verdict["diagnostic_match"])
        self.assertEqual(verdict["first_tile_difference"]["phase"], "reader")


def redirect_stderr():
    import contextlib
    return contextlib.redirect_stderr(io.StringIO())


if __name__ == "__main__":
    unittest.main(verbosity=2)
