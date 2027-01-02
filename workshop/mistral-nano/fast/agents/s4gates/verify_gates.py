#!/usr/bin/env python3
"""Independent offline verification of B/swarm4/analyze.py and integrity.py fixes.

Strictly offline (VJ_ALLOW_GPU=0), read-only against B/swarm4, P, and R.
All synthetic sandboxes are created under s4gates/tmp/.
No writes in B/swarm4. No performance claims.
"""
import ast
import hashlib
import json
import os
import pathlib
import re
import shutil
import statistics
import struct
import subprocess
import sys

assert os.environ.get("VJ_ALLOW_GPU", "0") == "0", "VJ_ALLOW_GPU must be 0"

HERE = pathlib.Path(__file__).absolute().parent
TMP = HERE / "tmp"
TMP.mkdir(parents=True, exist_ok=True)
S4 = pathlib.Path("/srv/dev-bulk/builds/m5n/fast/swarm4")
REL = pathlib.Path("/srv/dev-bulk/builds/m5n/release/work")
TOOLS = pathlib.Path("/srv/dev/projects/m5n-fast/tools/m5n")

sys.path.insert(0, str(TOOLS))
from nano import Tekken, TOKENIZER, answer_parts

TOK = Tekken(TOKENIZER)


def sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_static_and_hashes():
    print("=== 1. STATIC & HASH CHECKS ===")
    files = ["analyze.py", "integrity.py", "before-audit.py", "quality.py", "score.py", "replay.py", "live.plan"]
    hashes = {name: sha256(S4 / name) for name in files}
    for name, h in hashes.items():
        print(f"SHA256 {name}: {h}")
        if name.endswith(".py"):
            ast.parse((S4 / name).read_text(), filename=name)

    score_src = (S4 / "score.py").read_text()
    assert "subprocess.call(['bash','submit-wave'])" in score_src, "expected locked score.py submit-wave"
    assert "'S4_COMPLETE ' not in Path('live.log').read_text()" in score_src
    assert "len(q['ids'])==256" in score_src
    assert "merged=[dict(x)for x in sorted(runs[0]" in score_src
    print("PASS: locked score.py unchanged properties confirmed (submit-wave, substring S4_COMPLETE, len==256, runs[0]-only metadata)")

    qual_src = (S4 / "quality.py").read_text()
    assert "allow_nan=False" not in qual_src
    print("INFO: quality.py still omits allow_nan=False")

    ana_src = (S4 / "analyze.py").read_text()
    int_src = (S4 / "integrity.py").read_text()
    assert "data['vr']<126" in ana_src and "hw['vr']<122" in int_src
    print("INFO: analyze.py line 91 still has redundant data['vr']<126, tightened by integrity.check_health hw['vr']<122")
    assert "concise_'+cohort" in ana_src
    assert "for p in (8160,249984):" in ana_src
    print("INFO: analyze.py includes concise_8160-C8 and concise_8160-C10 in ok (mandatory eligible gate)")
    print("INFO: analyze.py ok['parity'] does not label covered keys for q8/turbo")
    return hashes


def check_live_snapshot():
    print("\n=== 2. READ-ONLY LIVE.LOG SNAPSHOT CHECK ===")
    txt = (S4 / "live.log").read_text()
    arm_n = len(re.findall(r"^S4_ARM ", txt, re.M))
    done_n = len(re.findall(r"^S4_DONE ", txt, re.M))
    complete = re.findall(r"^S4_COMPLETE.*", txt, re.M)
    pauses = list(map(float, re.findall(r"^thermal pause_ms=([0-9.]+)", txt, re.M)))
    print(f"Snapshot: S4_ARM={arm_n} S4_DONE={done_n} S4_COMPLETE={complete} pause_lines={len(pauses)} nonzero_pauses={sum(p!=0 for p in pauses)}")

    turns = []
    t = None
    cool = []
    for l in txt.splitlines():
        if l.startswith("S4_COOL "):
            _, v0, v, ms = l.split()
            cool.append([int(v0), int(v), float(ms)])
        elif l.startswith("S4_ARM "):
            _, idx, trial, a, op, label, prefix, c, k, n, scale = l.split()
            t = dict(i=int(idx), trial=trial, arm=a, op=op, label=label, prefix=int(prefix),
                     c=int(c), k=int(k), n=int(n), scale=float(scale), cool=cool[-1], responses=[])
            ans, wall = {}, {}
        elif l.startswith("S4_STEP "):
            _, m, num, flags, ms, dense = l.split()
            t.update(step=float(ms), dense=int(dense))
        elif l.startswith("ANSWER "):
            _, i, first, full = l.split()
            ans[int(i)] = (float(first), float(full))
        elif l.startswith("WALL "):
            _, i, ms, ver, launch, append = l.split()
            wall[int(i)] = list(map(float, [ms, ver, launch, append]))
        elif l.startswith("VJ_M5N_RESULT "):
            row = json.loads(l.split(" ", 1)[1])
            i = int(row["id"])
            first, full = ans[i]
            ms, ver, launch, append = wall[i]
            ids = row["ids"]
            rounds = sum(row["steps_by_rows"])
            h, v = answer_parts(TOK, ids)
            visible = TOK.decode(v)
            row.update(first=first, full=full, wall=ms, rounds=rounds, hidden=len(h), visible=len(v),
                       tokens=len(ids), tp_round=(len(ids) - 1) / rounds, verify=ver / rounds,
                       draft=(launch + append) / rounds, host=(ms - ver - launch - append) / rounds,
                       tps=1000 * (len(ids) - 1) / ms, device=1000 * (len(ids) - 1) / row["decode_ms"],
                       vtps=1000 * (len(v) - int(ids[0] not in [TOK.special["[THINK]"], TOK.eos])) / ms,
                       effective=1000 * len(v) / full, text=visible)
            t["responses"].append(row)
        elif l.startswith("S4_DONE "):
            _, idx, ms, pause, vr = l.split()
            t.update(duration=float(ms), pause=float(pause), vr=int(vr))
            t["responses"].sort(key=lambda q: q["id"])
            turns.append(t)
            t = None

    sys.path.insert(0, str(S4))
    try:
        import integrity
        integrity.validate(turns, True)
        print(f"PASS: integrity.validate(partial=True) succeeded on {len(turns)} completed turns")
    finally:
        sys.path.remove(str(S4))

    short_native = [
        (x["i"], x["arm"], x["c"], q["id"], len(q["ids"]), q["ended"])
        for x in turns if x["op"] == "native" for q in x["responses"]
        if len(q["ids"]) != 256 or q["ended"] != "length"
    ]
    print(f"Short native rows (rejects locked score.py len==256): {short_native}")
    assert any(row[1] == "max" and row[4] < 256 and row[5] == "eos" for row in short_native)

    recall_rows = [q for x in turns if x["op"] == "recall" for q in x["responses"]]
    recall_fail = [q for q in recall_rows if not q.get("facts_exact")]
    print(f"Recall rows={len(recall_rows)}, facts_exact_fail={len(recall_fail)}")
    assert len(recall_fail) == 0

    ids_map = {
        (x["arm"], x["op"], x["label"], x["c"], x["k"], x["prefix"], x["scale"]): [q["ids"] for q in x["responses"]]
        for x in turns if x["op"] in ("recall", "direct", "answer")
    }
    for sc in (0.0, 0.85):
        c8k2 = ids_map.get(("max", "recall", "facts", 8, 2, 249984, sc))
        c10k0 = ids_map.get(("max", "recall", "facts", 10, 0, 249984, sc))
        c10k2 = ids_map.get(("max", "recall", "facts", 10, 2, 249984, sc))
        if c8k2 and c10k0 and c10k2:
            assert c8k2 == c10k0[:8] and c10k2 == c10k0
            print(f"PASS: max recall scale={sc}: C8k2==C10k0[:8] and C10k2==C10k0")

    resp_turns = sum(bool(x["responses"]) for x in turns)
    print(f"resp_turns={resp_turns}, thermal_pause_lines={len(pauses)}")


def build_sandbox(name: str):
    """Create a complete synthetic 173-turn swarm4 sandbox under TMP/name."""
    sbx = TMP / name
    if sbx.exists():
        shutil.rmtree(sbx)
    sbx.mkdir(parents=True)

    # Copy exact analyze.py and integrity.py; only redirect r= in integrity.py to REL (read-only).
    shutil.copy2(S4 / "analyze.py", sbx / "analyze.py")
    int_text = (S4 / "integrity.py").read_text()
    int_text = int_text.replace(
        "r=w.parent.parent/'release/work'",
        f"r=Path('{REL}')",
    )
    (sbx / "integrity.py").write_text(int_text)

    # Stub quality.py (avoids 670MB memmaps; deterministic teacher dicts matching limits).
    (sbx / "quality.py").write_text(
        """import json
from pathlib import Path
W = Path(__file__).absolute().parent
def analyze(partial=False):
    return json.loads((W/'mock_quality.json').read_text())
"""
    )

    # Symlink read-only inputs and plan
    (sbx / "live.plan").symlink_to(S4 / "live.plan")
    (sbx / "inputs").symlink_to(S4 / "inputs")
    (sbx / "batch").symlink_to(S4 / "batch")

    # Read native prompt sizes from real fixture (read-only)
    sizes = []
    with (REL / "production/fixture/private.bin").open("rb") as f:
        for _ in range(10):
            sz = struct.unpack("<I", f.read(4))[0]
            sizes.append(sz)
            f.seek(sz * 4, 1)

    tok_a = TOK.encode("Hello world. ")[0]
    tok_think = TOK.special["[THINK]"]
    tok_end = TOK.special["[/THINK]"]
    tok_eos = TOK.eos
    recall_ids = [tok_think, tok_end] + TOK.encode("conductor 70dc 74dc") + [tok_eos]
    assert len(recall_ids) <= 844

    # Default quality JSON: all arms pass teacher and width reproduction
    mock_q = {
        "base": {"hits": 638, "kl": 0.0008, "peak": 0.02, "max_abs": 5.0, "reproduces": True},
        "turbo0": {"hits": 634, "kl": 0.0017, "peak": 0.05, "max_abs": 6.0, "reproduces": True},
        "q8": {"hits": 638, "kl": 0.0008, "peak": 0.02, "max_abs": 5.0, "widths": {"20": [True, 638, 0.0008, 0.02, 5.0], "30": [True, 638, 0.0008, 0.02, 5.0]}},
        "turbo": {"hits": 634, "kl": 0.0017, "peak": 0.05, "max_abs": 6.0, "widths": {"20": [True, 634, 0.0017, 0.05, 6.0], "30": [True, 634, 0.0017, 0.05, 6.0]}},
        "max": {"hits": 630, "kl": 0.0080, "peak": 0.09, "max_abs": 7.0, "widths": {"20": [True, 630, 0.0080, 0.09, 7.0], "30": [True, 630, 0.0080, 0.09, 7.0]}},
    }

    # Parse live.plan into turn specs
    plan_turns = []
    prefix = 249984
    trial = arm = None
    for line in (S4 / "live.plan").read_text().splitlines():
        if line.startswith("short"):
            prefix = 8160
            continue
        if line.startswith("variant"):
            _, trial, arm = line.split()
            continue
        _, op, label, c, k, n, sc = line.split()
        plan_turns.append((trial, arm, op, label, prefix, int(c), int(k), int(n), float(sc)))
    assert len(plan_turns) == 173

    def make_env(mutator=None):
        q = json.loads(json.dumps(mock_q))
        # JSON integer keys for widths need python dict serialization when loaded by quality.py
        (sbx / "quality.py").write_text(
            """import json
from pathlib import Path
W = Path(__file__).absolute().parent
def analyze(partial=False):
    d = json.loads((W/'mock_quality.json').read_text())
    for k, v in d.items():
        if 'widths' in v:
            v['widths'] = {int(wk): wv for wk, wv in v['widths'].items()}
    return d
"""
        )

        # Build valid RAS files (18 entries each)
        ras_lines = ["1798512122.0"]
        for bus in ("0c", "45", "48"):
            for x in ("gfx", "hdp", "mmhub", "pcie_bif", "sdma", "umc"):
                d = {"ue": 0, "ce": 0}
                if x == "umc":
                    d["de"] = 0
                ras_lines.append(f"{bus} {x}_err_count {d}")
        pre_ras = "\n".join(ras_lines) + "\n"
        post_ras = "\n".join(["1798512600.0"] + ras_lines[1:]) + "\n"

        # Health files
        health_rows = [[1000.0 + i * 0.5, [28.0, 28.0, 27.5], {"0c": [75.0, 65.0], "45": [74.0, 62.0], "48": [76.0, 66.0]}] for i in range(100)]
        vr_rows = [[1000.0 + i * 0.5, 115] for i in range(100)]
        grant = {"id": "test", "uid": 1000, "mask": 7, "state": "reserved", "cards": [0, 1, 2], "power_cap": 175, "mclk_mhz": 1140}
        post_queue = {"mode": "managed", "jobs": [], "queue_clear_cards": [0, 1, 2]}
        release_line = "cards released in 12 ms: 3 queues, 5 blocks, 0 errors"

        ctx = dict(
            q=q, pre_ras=pre_ras, post_ras=post_ras, health_rows=health_rows, vr_rows=vr_rows,
            grant=grant, post_queue=post_queue, release_line=release_line,
            direct_ms={}, native_ms={}, direct_short=set(), native_short=set(),
            answer_cfg={}, mutate_ids={}, drop_turn=None, cool_vr=114, done_vr=115,
            pause_override=None, pre_queue_missing=True,
        )
        if mutator:
            mutator(ctx)

        # Build live.log
        lines = []
        arms_seen = set()
        for idx, (trial, arm, op, label, prefix, c, k, n, sc) in enumerate(plan_turns):
            if ctx["drop_turn"] and ctx["drop_turn"](idx, trial, arm, op, label, prefix, c, k, n, sc):
                continue
            arms_seen.add((trial, arm))
            lines.append(f"S4_COOL {ctx['cool_vr']} {ctx['cool_vr']} 10.000")
            lines.append(f"S4_ARM {idx} {trial} {arm} {op} {label} {prefix} {c} {k} {n} {sc:.4f}")
            if op == "step" or op == "tags":
                lines.append(f"S4_STEP {k} {n} {1 if op=='tags' else 0} 10.000000 100000")
            elif op in ("native", "direct", "answer", "recall"):
                for i in range(c):
                    prompt_tokens = sizes[i] if op == "native" else prefix + (S4 / "inputs" / f"{label}.{i}.ids").stat().st_size // 4
                    is_cand = arm in ("q8", "turbo", "max")
                    if op == "direct":
                        if (arm, prefix, c, label) in ctx["direct_short"] and i == 0:
                            ids = [tok_think, tok_a, tok_end] + [tok_a] * 253
                        else:
                            ids = [tok_a] * 256
                        ended = "length"
                        ms = ctx["direct_ms"].get((arm, prefix, c, label), 2200.0 if is_cand else 2500.0)
                        first, full = 100.0, ms + 50.0
                    elif op == "native":
                        if (arm, c) in ctx["native_short"] and i == 5:
                            ids = [tok_think] * 74 + [tok_end] + [tok_a] * 70 + [tok_eos]
                            ended = "eos"
                        else:
                            ids = [tok_think] * 256
                            ended = "length"
                        ms = ctx["native_ms"].get((arm, c), 2300.0 if is_cand else 2600.0)
                        first, full = (0.0 if ids[-1] != tok_eos else 1000.0), ms + 50.0
                    elif op == "recall":
                        ids = list(recall_ids)
                        ended = "eos"
                        ms = 400.0
                        first, full = 350.0, 450.0
                    elif op == "answer":
                        cfg = ctx["answer_cfg"].get((arm, prefix, c, sc, i))
                        if cfg is not None:
                            ids, ended, ms, first, full = cfg
                        else:
                            if sc == 0.0:
                                ids = [tok_think] * 40 + [tok_end] + [tok_a] * 60 + [tok_eos]
                                ms, first, full = 1200.0, 500.0, 1250.0
                            else:
                                ids = [tok_think] * 20 + [tok_end] + [tok_a] * 60 + [tok_eos]
                                ms, first, full = 900.0, 300.0, 950.0
                            ended = "eos"
                    mkey = (arm, op, label, prefix, c, k, sc, i)
                    if mkey in ctx["mutate_ids"]:
                        ids = list(ids)
                        ids[ctx["mutate_ids"][mkey][0]] = ctx["mutate_ids"][mkey][1]
                    rounds = max(1, len(ids) - 1)
                    accepted = 0
                    dec = ms - 20.0
                    ver = dec * 0.7
                    launch = dec * 0.2
                    append = dec * 0.1
                    lines.append(f"ANSWER {i} {first:.3f} {full:.3f}")
                    lines.append(f"WALL {i} {ms:.3f} {ver:.3f} {launch:.3f} {append:.3f}")
                    row = dict(
                        id=i, lane=i, lanes=10, chunk=32, spec=("mtp" if k else "off"),
                        prompt_tokens=prompt_tokens, cached_tokens=prefix, ids=ids,
                        ended=ended, steps_by_rows=[rounds], accepted=accepted,
                        decode_ms=dec, prefill_ms=30.0,
                    )
                    lines.append("VJ_M5N_RESULT " + json.dumps(row))
                pv = ctx["pause_override"] if ctx["pause_override"] is not None else 0.0
                lines.append(f"thermal pause_ms={pv:.1f} peak_j=75.0")
            lines.append(f"S4_DONE {idx} 1000.000 0.000 {ctx['done_vr']}")
        lines.append("S4_COMPLETE 79 173")
        lines.append(ctx["release_line"])

        (sbx / "live.log").write_text("\n".join(lines) + "\n")
        (sbx / "mock_quality.json").write_text(json.dumps(ctx["q"]))
        (sbx / "pre.ras").write_text(ctx["pre_ras"])
        (sbx / "post.ras").write_text(ctx["post_ras"])
        (sbx / "health.jsonl").write_text("\n".join(json.dumps(r) for r in ctx["health_rows"]) + "\n")
        (sbx / "health.jsonl.vr").write_text("\n".join(f"{t} {v}" for t, v in ctx["vr_rows"]) + "\n")
        (sbx / "server.out").write_text(f"GRANT {ctx['grant']}\n")
        (sbx / "post.queue").write_text(json.dumps(ctx["post_queue"]))

    def run(mutator=None):
        make_env(mutator)
        proc = subprocess.run(
            [sys.executable, "-IB", str(sbx / "analyze.py")],
            capture_output=True, text=True, env={**os.environ, "VJ_ALLOW_GPU": "0"},
        )
        promo = json.loads((sbx / "promotion.json").read_text()) if proc.returncode == 0 and (sbx / "promotion.json").exists() else None
        parity = json.loads((sbx / "parity.json").read_text()) if proc.returncode == 0 and (sbx / "parity.json").exists() else None
        health = json.loads((sbx / "health.json").read_text()) if proc.returncode == 0 and (sbx / "health.json").exists() else None
        times = json.loads((sbx / "times.json").read_text()) if proc.returncode == 0 and (sbx / "times.json").exists() else None
        return proc, promo, parity, health, times

    return run


def run_synthetic_tests():
    print("\n=== 3. SYNTHETIC TESTS OF REAL analyze.py + integrity.py ===")
    run = build_sandbox("sbx")

    # Baseline: all pass
    proc, promo, parity, health, times = run()
    assert proc.returncode == 0, proc.stderr
    assert all(promo[a]["eligible"] for a in promo), {a: promo[a]["checks"] for a in promo}
    assert health["ok"] is True
    print("PASS [baseline]: all 5 arms eligible=True on clean synthetic 173-turn run")

    # Test 1 (P1 OPEN): 8K concise blocks promotion despite 8K being supplemental
    def m_8k_concise_fail(ctx):
        for i in range(8):
            ctx["answer_cfg"][("q8", 8160, 8, 0.85, i)] = (
                [TOK.special["[THINK]"]] * 50 + [TOK.special["[/THINK]"]] + [TOK.encode("x")[0]] * 60 + [TOK.eos],
                "eos", 1500.0, 600.0, 1550.0,
            )
    proc, promo, *_ = run(m_8k_concise_fail)
    assert proc.returncode == 0, proc.stderr
    assert promo["q8"]["checks"]["concise_8160-C8"] is False
    assert promo["q8"]["checks"]["concise_249984-C8"] is True
    assert promo["q8"]["checks"]["concise_249984-C10"] is True
    assert promo["q8"]["eligible"] is False
    print("CONFIRMED P1 [8K concise gates promotion]: q8 concise_8160-C8=False flips eligible=False even though both 250K cohorts pass")

    # Test 2 (P1 OPEN): concise masks eos->length regression and 8/10 capped rows
    def m_concise_caps_masked(ctx):
        th, en, eo = TOK.special["[THINK]"], TOK.special["[/THINK]"], TOK.eos
        a = TOK.encode("a")[0]
        # Row 0: regresses eos -> length (capped)
        ctx["answer_cfg"][("max", 249984, 10, 0.0, 0)] = ([th] * 40 + [en] + [a] * 60 + [eo], "eos", 1000.0, 400.0, 1050.0)
        ctx["answer_cfg"][("max", 249984, 10, 0.85, 0)] = ([th] * 732, "length", 4000.0, 0.0, 4050.0)
        # Row 1: improves length -> eos (balances num1==num0)
        ctx["answer_cfg"][("max", 249984, 10, 0.0, 1)] = ([th] * 732, "length", 5000.0, 0.0, 5050.0)
        ctx["answer_cfg"][("max", 249984, 10, 0.85, 1)] = ([th] * 10 + [en] + [a] * 60 + [eo], "eos", 600.0, 200.0, 650.0)
        # Rows 2..8: BOTH scales capped/empty (7 more capped pairs -> 9/10 rows capped)
        for i in range(2, 9):
            ctx["answer_cfg"][("max", 249984, 10, 0.0, i)] = ([th] * 732, "length", 5000.0, 0.0, 5050.0)
            ctx["answer_cfg"][("max", 249984, 10, 0.85, i)] = ([th] * 732, "length", 4800.0, 0.0, 4850.0)
        # Row 9: single surviving uncapped pair improves
        ctx["answer_cfg"][("max", 249984, 10, 0.0, 9)] = ([th] * 100 + [en] + [a] * 60 + [eo], "eos", 2000.0, 900.0, 2050.0)
        ctx["answer_cfg"][("max", 249984, 10, 0.85, 9)] = ([th] * 20 + [en] + [a] * 60 + [eo], "eos", 800.0, 300.0, 850.0)
    proc, promo, _, _, times = run(m_concise_caps_masked)
    assert proc.returncode == 0, proc.stderr
    cinfo = promo["max"]["concise"]["249984-C10"]
    assert cinfo["pairs"] == 1 and cinfo["complete_0"] == 2 and cinfo["complete_85"] == 2
    assert promo["max"]["checks"]["concise_249984-C10"] is True
    assert promo["max"]["eligible"] is True
    print(f"CONFIRMED P1 [concise caps/regression masked]: 9/10 rows in caps (row0 eos->length), pairs={cinfo['pairs']}, yet concise_249984-C10=True and eligible=True")

    # Test 3 (P1/scope check): parity label overclaims for q8/turbo
    proc, promo, parity, *_ = run()
    assert proc.returncode == 0, proc.stderr
    assert promo["q8"]["checks"]["parity"] is True and promo["turbo"]["checks"]["parity"] is True
    assert set(parity.keys()) == {"errors", "other", "exact", "checked", "recall"}
    assert parity["checked"]["q8"] == 5120 and parity["checked"]["turbo"] == 5120
    print(f"CONFIRMED P1 [parity overclaim label]: q8/turbo emit checks['parity']=True with only {parity['checked']['q8']} tokens (direct prose C10 at 250K+8K) and parity.json omits covered keys")

    # Test 4 (RESOLVED): base short direct fails base AND q8 via ok['reference']
    def m_base_short_direct(ctx):
        ctx["direct_short"].add(("base", 249984, 8, "prose"))
    proc, promo, *_ = run(m_base_short_direct)
    assert proc.returncode == 0, proc.stderr
    assert promo["base"]["checks"]["visible"] is False and promo["base"]["eligible"] is False
    assert promo["q8"]["checks"]["reference"] is False and promo["q8"]["eligible"] is False
    print("RESOLVED [s4score P1#4]: base short direct sets base.visible=False, base.eligible=False, q8.reference=False, q8.eligible=False")

    # Test 5 (RESOLVED): missing width 30 fails closed
    def m_missing_width(ctx):
        del ctx["q"]["max"]["widths"]["30"]
    proc, promo, *_ = run(m_missing_width)
    assert proc.returncode != 0 and "AssertionError" in proc.stderr
    print("RESOLVED [s4score P1#5]: missing width 30 raises AssertionError (fails closed)")

    # Test 6 (RESOLVED): ZeroDivisionError avoided when vtps==0
    def m_zero_vtps(ctx):
        ctx["direct_short"].add(("q8", 249984, 8, "code"))
    proc, promo, *_ = run(m_zero_vtps)
    assert proc.returncode == 0, proc.stderr
    assert promo["q8"]["249984-C8"]["candidate"]["harmonic"] is None
    assert promo["q8"]["checks"]["speed_249984-C8"] is False
    assert promo["q8"]["eligible"] is False
    print("RESOLVED [s4score P1#6]: zero visible rate returns harmonic=None and speed_249984-C8=False (no crash)")

    # Test 7 (RESOLVED): vr=122 fails health; vr=121 passes health
    def m_vr122(ctx):
        ctx["vr_rows"][10][1] = 122
    proc, promo, _, health, _ = run(m_vr122)
    assert proc.returncode == 0 and health["ok"] is False and promo["max"]["eligible"] is False
    def m_vr121(ctx):
        ctx["vr_rows"][10][1] = 121
    proc, promo, _, health, _ = run(m_vr121)
    assert proc.returncode == 0 and health["ok"] is True
    print("RESOLVED [s4score P1#7]: vr=122 -> health.ok=False (eligible=False); vr=121 -> health.ok=True")

    # Test 8 (RESOLVED): Max raw parity drop or 1-token mismatch fails closed
    def m_drop_max_raw_ans(ctx):
        ctx["drop_turn"] = lambda idx, trial, arm, op, label, p, c, k, n, sc: (
            arm == "max" and op == "answer" and sc == 0.85 and k == 0 and p == 249984 and c == 10
        )
    proc, *_ = run(m_drop_max_raw_ans)
    assert proc.returncode != 0 and "AssertionError" in proc.stderr
    def m_mutate_max_ans(ctx):
        ctx["mutate_ids"][("max", "answer", "think_mix", 249984, 10, 2, 0.85, 3)] = (5, TOK.encode("z")[0])
    proc, promo, parity, *_ = run(m_mutate_max_ans)
    assert proc.returncode == 0 and promo["max"]["checks"]["parity"] is False and promo["max"]["eligible"] is False
    print("RESOLVED [Max self-parity]: dropped k=0 turn raises AssertionError; 1-token mismatch on answer .85 sets parity=False, eligible=False")

    # Test 9 (RESOLVED): 8K speed supplemental, 250K C8/C10 mandatory; harmonic allows 1 slower workload
    def m_8k_slower(ctx):
        ctx["direct_ms"][("q8", 8160, 8, "prose")] = 9000.0
    proc, promo, *_ = run(m_8k_slower)
    assert proc.returncode == 0 and promo["q8"]["eligible"] is True
    def m_250k_c8_slower(ctx):
        for lbl in ("prose", "code", "edit"):
            ctx["direct_ms"][("q8", 249984, 8, lbl)] = 3000.0
    proc, promo, *_ = run(m_250k_c8_slower)
    assert proc.returncode == 0 and promo["q8"]["checks"]["speed_249984-C8"] is False and promo["q8"]["eligible"] is False
    def m_one_workload_slower(ctx):
        ctx["direct_ms"][("turbo", 249984, 8, "prose")] = 1900.0
        ctx["direct_ms"][("turbo", 249984, 8, "code")] = 1900.0
        ctx["direct_ms"][("turbo", 249984, 8, "edit")] = 2600.0  # slower than turbo0 2500
    proc, promo, *_ = run(m_one_workload_slower)
    assert proc.returncode == 0 and promo["turbo"]["checks"]["speed_249984-C8"] is True
    print("CONFIRMED [speed gating]: 8K slower -> eligible=True; 250K C8 slower -> False; single workload slower still passes harmonic mean")

    # Test 10 (RESOLVED): short native Max allowed, short native Q8 rejected
    def m_max_short_native(ctx):
        ctx["native_short"].update({("max", 8), ("max", 10)})
    proc, promo, *_ = run(m_max_short_native)
    assert proc.returncode == 0 and promo["max"]["eligible"] is True
    def m_q8_short_native(ctx):
        ctx["native_short"].add(("q8", 8))
    proc, promo, *_ = run(m_q8_short_native)
    assert proc.returncode == 0 and promo["q8"]["checks"]["native_249984-C8"] is False and promo["q8"]["eligible"] is False
    print("RESOLVED [short native]: max short native (len=146 eos) stays eligible=True; q8 short native sets native_249984-C8=False")

    # Test 11 (P2 gaps confirmed in check_health): blocks=0, post.ras older than pre.ras, 0-temp sensors, huge gap
    def m_health_gaps(ctx):
        ctx["release_line"] = "cards released in 12 ms: 3 queues, 0 blocks, 0 errors"
        ctx["post_ras"] = ctx["pre_ras"].replace("1798512122.0", "1798510000.0")
        ctx["vr_rows"] = [[1000.0 + i * 0.5, 0] for i in range(100)]
    proc, promo, _, health, _ = run(m_health_gaps)
    assert proc.returncode == 0 and health["ok"] is True
    print("INFO [P2 check_health gaps]: blocks=0, post.ras timestamp < pre.ras, and vr=0 still yield health.ok=True")

    print("\nALL_VERIFICATION_CHECKS_COMPLETED")


if __name__ == "__main__":
    check_static_and_hashes()
    check_live_snapshot()
    run_synthetic_tests()
