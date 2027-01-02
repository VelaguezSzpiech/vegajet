#!/usr/bin/env python3
"""Strictly offline final verification of s4links 2 P0 + 3 P1 fixes and launcher/alias contracts."""
import contextlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

P = Path("/srv/dev/projects/m5n-fast")
B = Path("/srv/dev-bulk/builds/m5n/fast")
R = Path("/srv/dev-bulk/builds/m5n/release")
TMP = Path("/srv/dev-bulk/builds/m5n/fast/agents/s4clientfinal/tmp")
TMP.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(P / "tools/m5n"))
import nano
import nano_delegate as client


def make_tok():
    tok = Mock(bos=1, eos=2, special={
        "[SYSTEM_PROMPT]": 10, "[/SYSTEM_PROMPT]": 11,
        "[MODEL_SETTINGS]": 12, "[/MODEL_SETTINGS]": 13,
        "[INST]": 14, "[/INST]": 15,
        "[THINK]": 16, "[/THINK]": 17,
    })
    tok.encode = lambda text: [99]
    tok.decode = lambda ids: "decoded"
    return tok


def make_handler(serve_args, model_path):
    engine = Mock(room=250880 if "swarm" in serve_args or "--profile" in serve_args and serve_args[serve_args.index("--profile") + 1] in ("q8", "turbo", *nano.STAGED_PROFILES) else 1048576,
                  archive=None, lock=threading.Lock(), wait={})
    engine.fast = any(p in serve_args for p in nano.FAST_PROFILES)
    engine.p.wait.return_value = engine.p.poll.return_value = 0
    engine.run.return_value = {"id": 1, "ids": [99, 2], "prefill_ms": 1.0, "decode_ms": 1.0,
                               "drafted": 1, "accepted": 1, "cached_tokens": 0}
    captured = []

    class Capture:
        def __init__(self, address, handler):
            captured.append(handler)
            raise KeyboardInterrupt

    argv = ["nano.py", "serve", "--model", str(model_path), *serve_args]
    with patch.object(sys, "argv", argv), \
            patch.object(nano, "Engine", return_value=engine), \
            patch.object(nano, "Tekken", return_value=make_tok()), \
            patch.object(nano.http.server, "ThreadingHTTPServer", Capture), \
            patch.object(nano.signal, "signal"), \
            contextlib.redirect_stdout(io.StringIO()):
        nano.main()
    h = object.__new__(captured[0])
    h.headers = {"Host": "127.0.0.1:8137"}
    h.send = Mock()
    return h, engine


def do_get(h, path="/v1/models"):
    h.path = path
    h.do_GET()
    return h.send.call_args.args


def do_post(h, payload):
    body = json.dumps(payload).encode()
    h.path = "/v1/chat/completions"
    h.rfile = io.BytesIO(body)
    h.headers["Content-Length"] = str(len(body))
    h.do_POST()
    return h.send.call_args.args


def parse_nano_fast_argv(launcher_name, extra_args=(), env_extra=None):
    """Execute only the argument/case logic from P/tools/m5n/nano-fast offline (no gpuq/socket/sha256)."""
    src = (P / "tools/m5n/nano-fast").read_text()
    # Extract through the case/options/scale check, stop before sha256sum.
    head = src.split("sha256sum --quiet -c SHA256SUMS")[0]
    head = head.replace("cd /srv/dev-bulk/builds/m5n/fast/production", "true")
    # Print resolved fields as JSON
    stub = head + """
if [[ $weights == heretic ]]; then
    [[ $prefix == 0 ]] || { echo 'A checkpoint from the original weights cannot be used with Heretic.' >&2; exit 2; }
    model=/srv/ai/models/mistral/nemochonk-nano-95b-heretic-q8-mxfp4/NemoChonk-Nano-95B-A7B-Heretic-Q8_0.gguf
fi
printf '%s\\n' "$profile" "$bank" "$prefix" "$scale" "$lanes" "$depth" "$model" "$weights"
"""
    script = TMP / f"parse_{launcher_name}.sh"
    script.write_text(stub)
    script.chmod(0o700)
    env = {"PATH": os.environ["PATH"], **(env_extra or {})}
    # Invoke with bash -c 'exec -a NAME bash SCRIPT ...'
    return subprocess.run(
        ["bash", "-c", 'exec -a "$1" bash "$2" "${@:3}"', "_", launcher_name, str(script), *extra_args],
        env=env, capture_output=True, text=True, check=False,
    )


def main():
    failures = []

    def check(name, cond, detail=""):
        status = "PASS" if cond else "FAIL"
        print(f"[{status}] {name}" + (f" :: {detail}" if detail else ""))
        if not cond:
            failures.append((name, detail))

    # 1. P0-1: All launcher names/aliases in nano-fast -> exact nano.py serve argv
    print("=== 1. P0-1: nano-fast launcher names, aliases, and nano.py --lanes validation ===")
    expected_launchers = {
        "nano-fast": ("fast", "q8", "0", "4", "7"),
        "nano-fast-concise": ("fast", "q8", "0.85", "4", "7"),
        "nano-fast-turbo": ("fast-turbo", "turbo", "0", "4", "7"),
        "nano-fast-turbo-concise": ("fast-turbo", "turbo", "0.85", "4", "7"),
        "nano-fast-turbo-max": ("fast-turbo-max", "turbo-max", "0", "4", "7"),
        "nano-fast-turbo-max-concise": ("fast-turbo-max", "turbo-max", "0.85", "4", "7"),
        "nano-swarm-stage": ("swarm-stage", "swarm-q8", "0", "10", "2"),
        "nano-swarm-stage-concise": ("swarm-stage", "swarm-q8", "0.85", "10", "2"),
        "nano-swarm-stage-turbo": ("swarm-stage-turbo", "swarm-turbo", "0", "10", "2"),
        "nano-swarm-stage-turbo-concise": ("swarm-stage-turbo", "swarm-turbo", "0.85", "10", "2"),
        "nano-swarm-turbo-max": ("swarm-turbo-max", "swarm-turbo-max", "0", "10", "2"),
        "nano-swarm-turbo-max-concise": ("swarm-turbo-max", "swarm-turbo-max", "0.85", "10", "2"),
        "nano-swarm-stage-turbo-max": ("swarm-turbo-max", "swarm-turbo-max", "0", "10", "2"),
        "nano-swarm-stage-turbo-max-concise": ("swarm-turbo-max", "swarm-turbo-max", "0.85", "10", "2"),
        "nano-swarm-concise": ("swarm-stage", "swarm-q8", "0.85", "10", "2"),
        "nano-swarm-turbo-concise": ("swarm-stage-turbo", "swarm-turbo", "0.85", "10", "2"),
    }
    # Note: socket check inside nano-fast head calls connect_ex(('127.0.0.1',8137)); skip it in stub?
    # Keep it only? No! We are strictly offline and must NOT call live services.
    # Strip the socket connect_ex block explicitly before running parse_nano_fast_argv.
    src_nf = (P / "tools/m5n/nano-fast").read_text()
    assert "with socket.socket() as s:" in src_nf
    def parse_nf_nosock(launcher_name, extra_args=(), env_extra=None):
        head = src_nf.split("sha256sum --quiet -c SHA256SUMS")[0]
        head = head.replace("cd /srv/dev-bulk/builds/m5n/fast/production", "true")
        head = head.replace("cd /srv/dev-bulk/builds/m5n/fast/swarm4/staged", "true")
        head = re.sub(r"with socket\.socket\(\).*?Check nano-delegate --status\.'\)", "pass", head, flags=re.S)
        # Note: exec -a only overrides argv[0] for binary, not bash script $0; replace name=${0##*/}
        head = head.replace("name=${0##*/}", f"name={launcher_name}")
        stub = head + """
if [[ $weights == heretic ]]; then
    [[ $prefix == 0 ]] || { echo 'A checkpoint from the original weights cannot be used with Heretic.' >&2; exit 2; }
    model=/srv/ai/models/mistral/nemochonk-nano-95b-heretic-q8-mxfp4/NemoChonk-Nano-95B-A7B-Heretic-Q8_0.gguf
fi
printf '%s\\n' "$profile" "$bank" "$prefix" "$scale" "$lanes" "$depth" "$model" "$weights"
"""
        env = {"PATH": os.environ["PATH"], **(env_extra or {})}
        return subprocess.run(["bash", "-euo", "pipefail", "-c", stub, "_", *extra_args],
                              env=env, capture_output=True, text=True, check=False)

    for lname, (prof, bank, scale, lanes, depth) in expected_launchers.items():
        r = parse_nf_nosock(lname)
        lines = r.stdout.strip().splitlines()
        check(f"nano-fast[{lname}] parse", r.returncode == 0 and lines[:6] == [prof, bank, "0", scale, lanes, depth],
              f"rc={r.returncode} lines={lines[:6]} err={r.stderr.strip()}")
        # Feed exact nano-fast serve argv into nano.main()
        if r.returncode == 0:
            argv = [
                "nano.py", "serve",
                "--profile", lines[0], "--concise-scale", lines[3],
                "--swarm", "--lanes", lines[4], "--independent", "--retain-two", "--share-prefix",
                "--metrics", "--wide-verify", "--draft-map", "/dev/null",
                "--depth", lines[5], "--model", lines[6], "--engine", f"/nonexistent/{lines[1]}/vj_m5n_engine",
            ]
            with patch.object(nano, "serve", lambda a: a), patch.object(sys, "argv", argv):
                parsed = nano.main()
            check(f"nano.py CLI accepts [{lname}]",
                  parsed.profile == prof and parsed.lanes == int(lanes) and parsed.depth == int(depth)
                  and parsed.concise_scale == float(scale),
                  f"parsed=({parsed.profile}, lanes={parsed.lanes}, depth={parsed.depth}, scale={parsed.concise_scale})")

    # Verify nano-fast rejects golden names without -concise
    for forbidden in ("nano-swarm", "nano-swarm-turbo"):
        r = parse_nf_nosock(forbidden)
        check(f"nano-fast rejects [{forbidden}]", r.returncode == 2, f"rc={r.returncode}")

    # Verify nano-fast rejects --heretic + --preload and --preload on staged
    check("nano-fast rejects staged --preload", parse_nf_nosock("nano-swarm-stage", ("--preload", "8192")).returncode == 2)
    check("nano-fast rejects fast --heretic --preload", parse_nf_nosock("nano-fast", ("--heretic", "--preload", "8192")).returncode == 2)
    check("nano-fast rejects fast --preload --heretic", parse_nf_nosock("nano-fast", ("--preload", "8192", "--heretic")).returncode == 2)
    check("nano-fast accepts fast --preload 1047552", parse_nf_nosock("nano-fast", ("--preload", "1047552")).returncode == 0)
    check("nano-fast accepts staged --heretic", parse_nf_nosock("nano-swarm-stage", ("--heretic",)).returncode == 0)
    check("nano-fast NANO_CONCISE_SCALE=0 overrides concise alias",
          parse_nf_nosock("nano-swarm-concise", env_extra={"NANO_CONCISE_SCALE": "0"}).stdout.splitlines()[3] == "0")
    for bad_scale in ("nan", "inf", "-0.1", "1.1", "1e-100"):
        check(f"nano-fast rejects NANO_CONCISE_SCALE={bad_scale}",
              parse_nf_nosock("nano-swarm-concise", env_extra={"NANO_CONCISE_SCALE": bad_scale}).returncode != 0)

    # Verify nano.py rejects wrong --lanes for every profile
    def nano_cli_exits(argv):
        with patch.object(nano, "serve", lambda a: a), patch.object(sys, "argv", argv), \
                contextlib.redirect_stderr(io.StringIO()):
            try:
                nano.main()
                return False
            except SystemExit as exc:
                return exc.code == 2

    for prof in nano.STAGED_PROFILES:
        base = ["nano.py", "serve", "--profile", prof, "--swarm", "--independent", "--retain-two", "--share-prefix", "--wide-verify"]
        check(f"nano.py rejects default lanes (4) on {prof}", nano_cli_exits(base))
        check(f"nano.py rejects --lanes 8 on {prof}", nano_cli_exits(base + ["--lanes", "8"]))
        check(f"nano.py rejects --lanes 9 on {prof}", nano_cli_exits(base + ["--lanes", "9"]))
        check(f"nano.py accepts --lanes 10 without --concise-scale on {prof}", not nano_cli_exits(base + ["--lanes", "10"]))
        check(f"nano.py rejects --lanes 10 without --independent on {prof}",
              nano_cli_exits(["nano.py", "serve", "--profile", prof, "--swarm", "--retain-two", "--share-prefix", "--wide-verify", "--lanes", "10"]))
    for prof in nano.FAST_PROFILES:
        base = ["nano.py", "serve", "--profile", prof, "--swarm", "--independent", "--retain-two", "--share-prefix", "--wide-verify"]
        check(f"nano.py rejects --lanes 10 on {prof}", nano_cli_exits(base + ["--lanes", "10"]))
    for prof in ("q8", "turbo"):
        check(f"nano.py rejects --lanes 10 without --swarm/--independent on {prof}",
              nano_cli_exits(["nano.py", "serve", "--profile", prof, "--lanes", "10"]))
        check(f"nano.py rejects --concise-scale 0 on {prof}",
              nano_cli_exits(["nano.py", "serve", "--profile", prof, "--swarm", "--independent", "--concise-scale", "0"]))

    # Verify golden nano-swarm / nano-swarm-turbo exact argv
    print("=== 2. Golden nano-swarm / nano-swarm-turbo argv parity ===")
    for prof in ("q8", "turbo"):
        g_argv = ["nano.py", "serve", "--profile", prof, "--swarm", "--independent",
                  "--retain-two", "--share-prefix", "--metrics", "--wide-verify",
                  "--draft-map", "/dev/null", "--depth", "2", "--engine", "/dev/null"]
        with patch.object(nano, "serve", lambda a: a), patch.object(sys, "argv", g_argv):
            parsed = nano.main()
        check(f"P/nano.py accepts golden {prof} argv (lanes->10)", parsed.profile == prof and parsed.lanes == 10 and parsed.concise_scale is None)

    # Verify P/nano.py serve() with symlinked MODEL and Heretic and implicit alternates
    print("=== 3. P0-2: Canonical GGUF weight labeling and implicit alternate rejection ===")
    model_dir = Path(nano.MODEL)
    orig_gguf = model_dir / "NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf"
    heretic_gguf = Path(nano.HERETIC)
    check("MODEL dir is symlink", model_dir.is_symlink(), f"-> {model_dir.resolve()}")
    check("weights_label(orig symlink dir/file) == original", nano.weights_label(orig_gguf) == "original")
    check("weights_label(orig resolved) == original", nano.weights_label(orig_gguf.resolve()) == "original")
    check("weights_label(heretic) == heretic", nano.weights_label(heretic_gguf) == "heretic")
    check("weights_label(heretic resolved) == heretic", nano.weights_label(heretic_gguf.resolve()) == "heretic")
    check("weights_label(MODEL/alt.gguf) == custom", nano.weights_label(model_dir / "alt.gguf") == "custom")
    check("weights_label(MODEL.resolve()/alt.gguf) == custom", nano.weights_label(model_dir.resolve() / "alt.gguf") == "custom")
    check("weights_label(HERETIC dir/alt.gguf) == custom", nano.weights_label(heretic_gguf.parent / "alt.gguf") == "custom")

    with tempfile.TemporaryDirectory(dir=TMP) as td:
        tdp = Path(td)
        sym_orig = tdp / "link_orig.gguf"
        sym_orig.symlink_to(orig_gguf)
        sym_her = tdp / "link_her.gguf"
        sym_her.symlink_to(heretic_gguf)
        fake_gguf = tdp / "fake.gguf"
        fake_gguf.write_bytes(b"")
        check("weights_label(symlink->orig) == original", nano.weights_label(sym_orig) == "original")
        check("weights_label(symlink->heretic) == heretic", nano.weights_label(sym_her) == "heretic")
        check("weights_label(fake.gguf) == custom", nano.weights_label(fake_gguf) == "custom")

        # Empty dir and multi-gguf dir must fail in serve()
        empty_dir = tdp / "empty"
        empty_dir.mkdir()
        multi_dir = tdp / "multi"
        multi_dir.mkdir()
        (multi_dir / "a.gguf").write_bytes(b"")
        (multi_dir / "b.gguf").write_bytes(b"")
        for label, dpath in (("empty dir", empty_dir), ("multi-gguf dir", multi_dir)):
            try:
                make_handler(["--profile", "q8", "--swarm", "--independent"], dpath)
                check(f"serve() rejects {label}", False, "did not raise")
            except ValueError:
                check(f"serve() rejects {label}", True)

        # Full serve() /v1/models check for original MODEL dir (symlink), heretic, custom
        h_orig, e_orig = make_handler(["--profile", "swarm-stage", "--concise-scale", "0", "--swarm", "--independent",
                                       "--retain-two", "--share-prefix", "--wide-verify", "--lanes", "10"], model_dir)
        st, body = do_get(h_orig)
        check("serve(MODEL symlink) /v1/models weights==original",
              st == 200 and body["data"][0]["weights"] == "original", f"got {body}")
        h_her, e_her = make_handler(["--profile", "swarm-stage", "--concise-scale", "0", "--swarm", "--independent",
                                     "--retain-two", "--share-prefix", "--wide-verify", "--lanes", "10"], heretic_gguf)
        st, body = do_get(h_her)
        check("serve(HERETIC) /v1/models weights==heretic",
              st == 200 and body["data"][0]["weights"] == "heretic", f"got {body}")
        h_cust, e_cust = make_handler(["--profile", "swarm-stage", "--concise-scale", "0", "--swarm", "--independent",
                                       "--retain-two", "--share-prefix", "--wide-verify", "--lanes", "10"], fake_gguf)
        st, body = do_get(h_cust)
        check("serve(custom) /v1/models weights==custom",
              st == 200 and body["data"][0]["weights"] == "custom", f"got {body}")

        # 4. P1-2: Unflagged direct HTTP POST cannot hit Heretic or custom server
        print("=== 4. P1-2: Direct HTTP POST weight gating ===")
        msg = [{"role": "user", "content": "hi"}]
        st, body = do_post(h_her, {"messages": msg})
        check("POST heretic without nano_weights -> 400", st == 400 and not e_her.run.called, f"st={st} body={body}")
        st, body = do_post(h_her, {"messages": msg, "nano_weights": "original"})
        check("POST heretic with nano_weights=original -> 400", st == 400 and not e_her.run.called, f"st={st} body={body}")
        st, body = do_post(h_her, {"messages": msg, "nano_weights": "heretic"})
        check("POST heretic with nano_weights=heretic -> 200", st == 200 and e_her.run.call_count == 1, f"st={st}")
        st, body = do_post(h_cust, {"messages": msg})
        check("POST custom without nano_weights -> 400", st == 400 and not e_cust.run.called, f"st={st} body={body}")
        st, body = do_post(h_orig, {"messages": msg})
        check("POST original without nano_weights -> 200", st == 200 and e_orig.run.call_count == 1, f"st={st}")
        st, body = do_post(h_orig, {"messages": msg, "nano_weights": "heretic"})
        check("POST original with nano_weights=heretic -> 400", st == 400 and e_orig.run.call_count == 1, f"st={st} body={body}")
        st, body = do_post(h_orig, {"messages": msg, "nano_profile": "swarm-concise"})
        check("POST swarm-stage with nano_profile=swarm-concise -> 200, scale=0.85",
              st == 200 and body.get("concise_scale") == 0.85, f"st={st} body={body}")

        # Golden client path against P/nano.py q8 server
        h_q8, e_q8 = make_handler(["--profile", "q8", "--swarm", "--independent", "--retain-two", "--share-prefix",
                                   "--wide-verify", "--depth", "2"], model_dir)
        st, models_q8 = do_get(h_q8)
        check("golden q8 /v1/models weights==original & no concise",
              st == 200 and models_q8["data"][0]["weights"] == "original" and "concise" not in models_q8["data"][0]
              and models_q8["data"][0]["lanes"] == 10 and models_q8["data"][0]["context_length"] == 250880,
              f"got {models_q8}")
        st, body = do_post(h_q8, {"model": "mistral-5-nano", "nano_profile": "q8", "messages": msg})
        check("golden q8 POST without nano_weights -> 200", st == 200 and e_q8.run.call_count == 1, f"st={st}")
        st, body = do_post(h_q8, {"model": "mistral-5-nano", "nano_profile": "swarm-concise", "messages": msg})
        check("golden q8 POST with swarm-concise -> 400", st == 400 and e_q8.run.call_count == 1, f"st={st}")

        # Verify nano_delegate.py works against golden q8 WITHOUT weights field and WITH weights=original
        for tag, srv in (
            ("golden q8 no weights", {"id": client.MODEL, "profile": "q8", "lanes": 10, "independent": True, "context_length": 250880}),
            ("P q8 weights=original", models_q8["data"][0]),
        ):
            def fake_req(path, payload=None, _srv=srv):
                if path == "/v1/models":
                    return {"data": [_srv]}
                return {"model": client.MODEL, "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                        "usage": {"completion_tokens": 1}, "timings": {"prefill_ms": 1}}
            with patch.object(client, "request", fake_req), contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                rc = client.main(["--status"])
                rc_run = client.main(["hello"])
            check(f"nano_delegate golden path ({tag})", rc == 0 and rc_run == 0, f"status={rc} run={rc_run}")

    # 5. P1-1: nano_delegate.py missing-weights case
    print("=== 5. P1-1: nano_delegate.py missing-weights and custom-weights handling ===")
    cases = [
        (["--status", "--profile", "fast", "--heretic"], {"id": client.MODEL, "profile": "fast", "lanes": 4, "independent": True, "context_limits": nano.FAST_LIMITS.copy()}, 1),
        (["--profile", "fast", "--heretic", "x"], {"id": client.MODEL, "profile": "fast", "lanes": 4, "independent": True, "context_limits": nano.FAST_LIMITS.copy()}, 2),
        (["--status", "--profile", "swarm-stage", "--heretic"], {"id": client.MODEL, "profile": "swarm-stage", "lanes": 10, "independent": True, "context_length": 250880}, 1),
        (["--profile", "swarm-stage", "--heretic", "x"], {"id": client.MODEL, "profile": "swarm-stage", "lanes": 10, "independent": True, "context_length": 250880}, 2),
        (["--status", "--heretic"], {"id": client.MODEL, "profile": "q8", "lanes": 10, "independent": True, "context_length": 250880}, 1),
        (["--status", "--profile", "fast"], {"id": client.MODEL, "profile": "fast", "lanes": 4, "independent": True, "context_limits": nano.FAST_LIMITS.copy()}, 0),
        (["--status", "--profile", "fast"], {"id": client.MODEL, "profile": "fast", "lanes": 4, "independent": True, "context_limits": nano.FAST_LIMITS.copy(), "weights": "custom"}, 1),
        (["--status", "--profile", "fast", "--heretic"], {"id": client.MODEL, "profile": "fast", "lanes": 4, "independent": True, "context_limits": nano.FAST_LIMITS.copy(), "weights": "custom"}, 1),
        (["--status", "--profile", "fast"], {"id": client.MODEL, "profile": "fast", "lanes": 4, "independent": True, "context_limits": nano.FAST_LIMITS.copy(), "weights": None}, 1),
    ]
    for argv, srv, want_rc in cases:
        out, err = io.StringIO(), io.StringIO()
        with patch.object(client, "request", return_value={"data": [srv]}), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = client.main(argv)
        check(f"nano_delegate {argv} weights={srv.get('weights', '<omitted>')}", rc == want_rc,
              f"rc={rc} want={want_rc} err={err.getvalue().strip()}")

    # 6. P1-3: Engine.__init__ runs check_backend unconditionally for FAST_PROFILES and STAGED_PROFILES
    print("=== 6. P1-3: Engine.__init__ unconditional check_backend() without --concise-scale ===")
    def run_engine_init(profile, lanes, ready_obj, concise_scale=None):
        a = Mock(engine="/bin/false", model=str(orig_gguf), cache_mb=6144, tok=Mock(eos=2),
                 share_prefix=True, retain_two=True, draft_map=None, wide_verify=True,
                 profile=profile, independent=True, archive=None, prefix_cache=False,
                 save_prefix=False, swarm=True, depth=2, lanes=lanes, concise_scale=concise_scale)
        proc = Mock()
        proc.stdout = iter(["VJ_M5N_READY " + json.dumps(ready_obj) + "\n"])
        proc.wait.return_value = 0
        with patch.object(nano.subprocess, "Popen", return_value=proc), \
                patch.object(nano.threading, "Thread"):
            return nano.Engine(a), proc

    for prof in nano.FAST_PROFILES + nano.STAGED_PROFILES:
        fast = prof in nano.FAST_PROFILES
        lanes = 4 if fast else 10
        good_ready = {
            "fast_arena": int(fast), "wire_prefix": 1, "tail_ok": 1,
            "lanes": lanes, "positions": 1048576 if fast else 250880,
            "cache_pages": 1, "cache_checkpoints": 1,
            "concise_sha256": nano.ADAPTER_SHA,
            "int8_rows": int("turbo" in prof),
            "tail_permille": 100 if prof.endswith("-max") else 0,
        }
        eng, proc = run_engine_init(prof, lanes, good_ready, concise_scale=None)
        check(f"Engine({prof}, concise_scale=None) accepts valid ready", eng.room == good_ready["positions"] and not proc.terminate.called)
        for bad_key, bad_val in [
            ("fast_arena", int(not fast)),
            ("lanes", 8),
            ("positions", 8192),
            ("concise_sha256", "0" * 64),
            ("int8_rows", int(not good_ready["int8_rows"])),
            ("tail_permille", 50),
        ]:
            bad_ready = {**good_ready, bad_key: bad_val}
            try:
                run_engine_init(prof, lanes, bad_ready, concise_scale=None)
                check(f"Engine({prof}, concise_scale=None) rejects bad {bad_key}", False, "did not raise")
            except RuntimeError:
                check(f"Engine({prof}, concise_scale=None) rejects bad {bad_key}", True)

    # Golden q8/turbo legacy ready (no fast_arena/concise_sha256/int8_rows/tail_permille)
    for prof in ("q8", "turbo"):
        legacy_ready = {"wire_prefix": 1, "tail_ok": 1, "lanes": 10, "positions": 250880,
                        "cache_pages": 1, "cache_checkpoints": 1}
        eng, proc = run_engine_init(prof, 10, legacy_ready, concise_scale=None)
        check(f"Engine({prof}, legacy ready) succeeds", eng.room == 250880 and not proc.terminate.called)

    # 7. Cross-file profile/alias/digest parity check
    print("=== 7. Cross-file profile/alias/SHA parity & staging status ===")
    pi_nano = (P / "tools/m5n/pi-nano").read_text()
    pi_swarm = (P / "tools/m5n/pi-swarm").read_text()
    swarm_ts = (P / "tools/m5n/nano-swarm.ts").read_text()
    budget_js = (P / "tools/m5n/nano-budget.js").read_text()
    m_pi_nano = set(re.search(r"case \$requested in\s+([a-z0-9|-]+)\)", pi_nano).group(1).split("|"))
    m_pi_swarm = set(re.search(r"case \$selected in\s+([a-z0-9|-]+)\)", pi_swarm).group(1).split("|"))
    m_delegate = set(client.PROFILES)
    m_ts_names = set(re.findall(r'"([a-z0-9-]+)"', re.search(r"const names = \[(.*?)\];", swarm_ts, re.S).group(1)))
    check("pi-nano == pi-swarm == nano_delegate.PROFILES", m_pi_nano == m_pi_swarm == m_delegate,
          f"diff={(m_pi_nano ^ m_delegate) | (m_pi_swarm ^ m_delegate)}")
    check("nano-swarm.ts names == {q8,turbo} | PROFILES", m_ts_names == ({"q8", "turbo"} | m_delegate),
          f"diff={m_ts_names ^ ({'q8', 'turbo'} | m_delegate)}")
    for name, text in (("nano.py", (P / "tools/m5n/nano.py").read_text()),
                       ("nano_delegate.py", (P / "tools/m5n/nano_delegate.py").read_text()),
                       ("pi-nano", pi_nano),
                       ("m5n_concise.hpp", (P / "tools/m5n/m5n_concise.hpp").read_text())):
        check(f"{name} has adapter fingerprint 96f2893034c59200", "96f2893034c59200" in text)
    check("nano-budget.js lists all FAST and STAGED profiles",
          all(p in budget_js for p in nano.FAST_PROFILES + nano.STAGED_PROFILES))

    # Check staged vs installed status
    prod_dirs = sorted(p.name for p in (B / "production").iterdir())
    check("B/production staged-only (no swarm-* or turbo-max dirs yet)",
          not any(d in prod_dirs for d in ("turbo-max", "swarm-q8", "swarm-turbo", "swarm-turbo-max")),
          f"entries={prod_dirs}")
    check("golden nano-swarm symlink unchanged",
          os.path.realpath("$HOME/.local/bin/nano-swarm") == "/srv/dev-bulk/builds/m5n/release/src/tools/m5n/nano-swarm")
    check("golden nano-swarm-turbo symlink unchanged",
          os.path.realpath("$HOME/.local/bin/nano-swarm-turbo") == "/srv/dev-bulk/builds/m5n/release/src/tools/m5n/nano-swarm")

    # 8. Check golden/production nano-delegate & nano.py were NOT edited by P changes
    check("nano-fast --help/live bin still points to production/nano-fast",
          os.path.realpath("$HOME/.local/bin/nano-fast") == "/srv/dev-bulk/builds/m5n/fast/production/nano-fast")
    check("nano-delegate symlink still points to builds/m5n/nano-delegate",
          os.path.realpath("$HOME/.local/bin/nano-delegate") == "/srv/dev-bulk/builds/m5n/nano-delegate")

    # Check subtle edge case: nano_delegate.py --status with missing "weights" vs nano.py check_backend bool vs int
    print(f"\nSUMMARY: {len(failures)} failure(s)")
    if failures:
        for n, d in failures:
            print(f"  FAILED: {n} :: {d}")
        sys.exit(1)


if __name__ == "__main__":
    main()
