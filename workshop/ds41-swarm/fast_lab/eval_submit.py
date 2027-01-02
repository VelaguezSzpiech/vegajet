#!/usr/bin/env python3
"""CLI client for evald.py (Piece #3 of the 100x Fast Loop)."""
import argparse
import json
import os
import socket
import sys
from pathlib import Path

FAST_LAB = Path(os.environ.get("VJ_FAST_LAB", str(Path(__file__).resolve().parent)))
DEFAULT_SOCK = str(FAST_LAB / "evald.sock")


def send_req(sock_path: str, req: dict) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as c:
        c.connect(sock_path)
        c.sendall((json.dumps(req) + "\n").encode("utf-8"))
        buf = b""
        while not buf.endswith(b"\n"):
            ch = c.recv(65536)
            if not ch:
                break
            buf += ch
        return json.loads(buf.decode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", default=DEFAULT_SOCK)
    ap.add_argument("--cmd", default="eval", choices=["eval", "ping", "shutdown"])
    ap.add_argument("--hip", default=None)
    ap.add_argument("--hsaco", default=None)
    ap.add_argument("--max-vgpr", type=int, default=40)
    ap.add_argument("--kernarg-map", default=None)
    ap.add_argument("--bench-bin", default=None)
    ap.add_argument("--bench-arg", action="append", default=[])
    ap.add_argument("--hipcc-flag", action="append", default=[])
    ap.add_argument("--pmc", action="store_true")
    ap.add_argument("--card", default="auto")
    ap.add_argument("--gate-only", action="store_true")
    args = ap.parse_args()

    req = {"cmd": args.cmd}
    if args.cmd == "eval":
        req.update(
            {
                "hip": args.hip,
                "hsaco": args.hsaco,
                "max_vgpr": args.max_vgpr,
                "kernarg_map": args.kernarg_map,
                "bench_bin": args.bench_bin,
                "bench_args": args.bench_arg,
                "hipcc_flags": args.hipcc_flag,
                "pmc": args.pmc,
                "card": args.card,
                "gate_only": args.gate_only,
            }
        )
    resp = send_req(args.socket, req)
    print(json.dumps(resp, indent=2))
    sys.exit(0 if resp.get("ok") else 1)


if __name__ == "__main__":
    main()
