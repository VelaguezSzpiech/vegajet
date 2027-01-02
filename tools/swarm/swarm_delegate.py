#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Unified local swarm delegate across HY4.1 (:8100), Nano (:8137), Qwen4 (:8090), or Router (:8150)."""
import argparse
import http.client
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from launch_profiles import qwen4_matches

def bin_path(name):
    return shutil.which(name) or str(Path(os.environ.get("VEGAJET_BIN") or (Path.home() / ".local" / "bin")) / name)
ROUTER_PORT = int(os.environ.get("SWARM_ROUTER_PORT", "8150"))


def probe(port, path="/health"):
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1.5)
        conn.request("GET", path)
        r = conn.getresponse()
        body = r.read(65536)
        conn.close()
        return r.status == 200, json.loads(body) if body else {}
    except Exception:
        return False, {}


def detect_model():
    # Sticky-first on the 3 VRAM-resident tiers; ds41-iq1m is explicit/escalation tier.
    for name, port, path in (("hy41", 8100, "/health"), ("nano", 8137, "/v1/models"), ("qwen4", 8090, "/health")):
        ok, _ = probe(port, path)
        if ok:
            return name
    return None


def main(argv=None):
    p = argparse.ArgumentParser(prog="swarm-delegate", description=__doc__, allow_abbrev=False)
    p.add_argument("--model", choices=("auto", "hy41", "nano", "qwen4", "ds41", "ds41-iq1m"), default="auto")
    p.add_argument("--stateless-worker",action="store_true",help=argparse.SUPPRESS)
    p.add_argument("--router", action="store_true", help="send directly to unified wave router on 127.0.0.1:8150")
    p.add_argument("--status", action="store_true", help="show status of all local models and router")
    args, rest = p.parse_known_args(argv)

    if args.status and args.model == "auto" and not args.router:
        status = {}
        for name, port, path in (
            ("router", ROUTER_PORT, "/health"),
            ("hy41", 8100, "/health"),
            ("nano", 8137, "/v1/models"),
            ("qwen4", 8090, "/health"),
            ("ds41-iq1m", 8110, "/health"),
        ):
            ok, info = probe(port, path)
            status[name] = {"up": ok, "port": port, "info": info if ok else None}
        print(json.dumps(status, indent=2))
        return 0 if any(v["up"] for v in status.values()) else 1

    profile = os.environ.get("SWARM_PROFILE","")
    if profile:
        pinned = profile.split("-",1)[0]
        if args.model not in ("auto",pinned):
            p.error("model and profile disagree")
        args.model = pinned
    target = args.model if args.model != "auto" else detect_model()
    if target == "ds41-iq1m":
        target = "ds41"
    if not target:
        print("swarm-delegate: no local model server is up on :8100 (HY4.1), :8137 (Nano), :8090 (Qwen4), or :8110 (DS4.1 IQ1_M).", file=sys.stderr)
        return 2

    if target=="nano" and not args.status and "--turbo" not in rest and not any(x.split("=")[0]=="--profile" for x in rest):
        ok, info = probe(8137,"/v1/models")
        current = (info.get("data") or [{}])[0].get("profile") if ok else None
        if args.stateless_worker and current in ("fast","fast-turbo") and "--lane" in rest:
            index=rest.index("--lane")+1
            rest[index]=str((int(rest[index])-1)%4+1)
        if current in ("fast","fast-turbo") and profile!="nano-swarm":
            rest = ["--profile",current,*rest]
        elif profile=="nano-fast":
            rest = ["--profile","fast",*rest]
        elif current=="turbo":
            rest = ["--turbo",*rest]
    if profile.startswith("qwen4-"):
        ok, info = probe(int(os.environ.get("QWEN4_PORT", 8090)), "/v1/models")
        if not ok or not qwen4_matches(profile, info):
            p.error("requested Qwen4 profile is unavailable")
    if args.stateless_worker and any(x.split("=")[0]=="--session" for x in rest):
        p.error("stateless workers cannot use sessions")
    if args.router and not probe(ROUTER_PORT)[0]:
        print("swarm-delegate: router offline",file=sys.stderr)
        return 2
    if args.router:
        os.environ["SWARM_USE_ROUTER"] = "1"

    exe = {
        "hy41": bin_path("hy41-delegate"),
        "nano": bin_path("nano-delegate"),
        "qwen4": bin_path("qwen4-delegate"),
        "ds41": bin_path("ds41-delegate"),
    }[target]
    cmd = [exe, *(["--status"] if args.status else []), *rest]
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
