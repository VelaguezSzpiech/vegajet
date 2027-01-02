#!/usr/bin/env python3
"""Client for `vegajet bench --serve-socket PATH` (lease-scoped hot-.hsaco socket server).

Supports ping, shutdown, a single eval, and --ab BASE_DIR CAND_DIR:
  base -> cand -> base interleaved, bit-exact output_sha256 parity across all 3 arms,
  and cand must beat BOTH base flanks by > 1% tok/s. Prints one clean summary JSON document.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from typing import Any, Dict, Tuple


def _connect(path: str, timeout: float) -> socket.socket:
    deadline = time.monotonic() + max(timeout, 0.0)
    last_err: OSError | None = None
    while True:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(max(timeout, 0.1))
        try:
            s.connect(path)
            return s
        except OSError as exc:
            last_err = exc
            s.close()
            if time.monotonic() >= deadline:
                raise SystemExit(f"vj_hot_client: cannot connect to {path}: {last_err}")
            time.sleep(0.05)


def request(path: str, obj: Dict[str, Any], connect_timeout: float = 5.0,
            io_timeout: float = 0.0) -> Dict[str, Any]:
    """Send one JSON line request, return the parsed JSON line response."""
    payload = json.dumps(obj, separators=(",", ":")) + "\n"
    with _connect(path, connect_timeout) as s:
        if io_timeout > 0:
            s.settimeout(io_timeout)
        else:
            s.settimeout(None)
        s.sendall(payload.encode("utf-8"))
        buf = bytearray()
        while b"\n" not in buf:
            chunk = s.recv(65536)
            if not chunk:
                break
            buf.extend(chunk)
    line = bytes(buf).split(b"\n", 1)[0]
    if not line:
        raise SystemExit("vj_hot_client: empty response from server")
    try:
        out = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"vj_hot_client: invalid JSON response: {exc}: {line[:200]!r}")
    if not isinstance(out, dict):
        raise SystemExit("vj_hot_client: response is not a JSON object")
    return out


def eval_request(hsaco_dir: str, prompt: str, n: int, sweep: int,
                 raw_prompt: bool, mri: bool,
                 swap_one: Tuple[str, str] | None = None) -> Dict[str, Any]:
    req: Dict[str, Any] = {
        "cmd": "eval",
        "hsaco_dir": hsaco_dir,
        "prompt": prompt,
        "n": n,
        "sweep": sweep,
        "raw_prompt": raw_prompt,
        "mri": mri,
    }
    if swap_one:
        req["swap_one"] = {"module": swap_one[0], "path": swap_one[1]}
    return req


def tok_s_of(resp: Dict[str, Any]) -> float:
    for key in ("tok_s", "tok_per_s", "tokens_per_s", "tok/s"):
        if key in resp:
            return float(resp[key])
    raise SystemExit(f"vj_hot_client: response has no tok/s field: {resp}")


def run_eval(args: argparse.Namespace, hsaco_dir: str,
             swap_one: Tuple[str, str] | None = None) -> Dict[str, Any]:
    return request(args.socket, eval_request(hsaco_dir, args.prompt, args.n, args.sweep,
                                             args.raw_prompt, args.mri, swap_one),
                   args.connect_timeout, args.io_timeout)


def cmd_ab(args: argparse.Namespace) -> int:
    base_dir, cand_dir = args.ab
    arms: list[Tuple[str, Dict[str, Any]]] = []
    for label, directory in (("base_1", base_dir), ("cand", cand_dir), ("base_2", base_dir)):
        resp = run_eval(args, directory)
        arms.append((label, resp))
        if not resp.get("ok", False):
            summary = {
                "ok": False,
                "mode": "ab",
                "error": resp.get("error", f"{label} eval failed"),
                "failed_arm": label,
                "base_hsaco_dir": base_dir,
                "cand_hsaco_dir": cand_dir,
                "arms": [{"arm": k, "response": v} for k, v in arms],
            }
            print(json.dumps(summary, indent=2, sort_keys=True))
            return 1

    by_name = dict(arms)
    hashes = {name: str(resp.get("output_sha256", "")) for name, resp in arms}
    parity_ok = len(set(hashes.values())) == 1 and all(hashes.values())
    tps = {name: tok_s_of(resp) for name, resp in arms}
    base1, base2, cand = tps["base_1"], tps["base_2"], tps["cand"]
    beats_base1 = cand > base1 * 1.01
    beats_base2 = cand > base2 * 1.01
    gain1 = ((cand / base1) - 1.0) * 100.0 if base1 > 0 else float("-inf")
    gain2 = ((cand / base2) - 1.0) * 100.0 if base2 > 0 else float("-inf")
    min_base = min(base1, base2)
    gain_min = ((cand / min_base) - 1.0) * 100.0 if min_base > 0 else float("-inf")
    passed = bool(parity_ok and beats_base1 and beats_base2)

    arm_rows = []
    for name, resp in arms:
        arm_rows.append({
            "arm": name,
            "ok": bool(resp.get("ok", False)),
            "tok_s": tps[name],
            "decode_ms": resp.get("decode_ms"),
            "prefill_ms": resp.get("prefill_ms"),
            "wall_ms": resp.get("wall_ms"),
            "prompt_tokens": resp.get("prompt_tokens"),
            "completion_tokens": resp.get("completion_tokens"),
            "output_bytes": resp.get("output_bytes"),
            "output_sha256": resp.get("output_sha256"),
            "swapped": resp.get("swapped", []),
            "max_tmem_c": resp.get("max_tmem_c"),
        })

    summary = {
        "ok": passed,
        "mode": "ab",
        "base_hsaco_dir": base_dir,
        "cand_hsaco_dir": cand_dir,
        "prompt": args.prompt,
        "n": args.n,
        "sweep": args.sweep,
        "arms": arm_rows,
        "parity": parity_ok,
        "parity_ok": parity_ok,
        "output_sha256": hashes["base_1"] if parity_ok else hashes,
        "base1_tok_s": base1,
        "base2_tok_s": base2,
        "cand_tok_s": cand,
        "base_mean_tok_s": (base1 + base2) / 2.0,
        "cand_vs_base1_pct": gain1,
        "cand_vs_base2_pct": gain2,
        "cand_vs_min_base_pct": gain_min,
        "beats_base1": beats_base1,
        "beats_base2": beats_base2,
        "beats_both_by_1pct": passed,
        "passed": passed,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if passed else 1


def _check_invariants(resp: Dict[str, Any], args: argparse.Namespace,
                      expect_swapped: bool = False) -> list[str]:
    errs: list[str] = []
    if expect_swapped and not resp.get("swapped"):
        errs.append("SILENT_NOOP: swap_one returned empty 'swapped' list")
    if args.expected_sha256:
        got = str(resp.get("output_sha256", ""))
        if got != args.expected_sha256:
            errs.append(f"PARITY_MISMATCH: got {got} != expected {args.expected_sha256}")
    if args.expected_launches > 0:
        found = resp.get("launches")
        if found is None:
            for ln in resp.get("mri_lines") or []:
                for tok in str(ln).replace("=", " ").split():
                    if tok.isdigit() and ("launches=" in str(ln) or "launches" in str(ln)):
                        pass
            import re
            for ln in resp.get("mri_lines") or []:
                m = re.search(r"launches=(\d+)|matched\s+\d+/(\d+)\s+launches", str(ln))
                if m:
                    found = int(m.group(1) or m.group(2))
                    break
        if found is not None and int(found) != args.expected_launches:
            errs.append(f"LAUNCH_COUNT_DRIFT: got {found} != expected {args.expected_launches}")
    if args.sol_floor_ms > 0.0:
        comp = float(resp.get("completion_tokens") or 0)
        dms = float(resp.get("decode_ms") or 0)
        if comp > 0 and dms > 0 and (dms / comp) < args.sol_floor_ms:
            errs.append(
                f"SOL_PLAUSIBILITY_ALARM: {dms/comp:.3f} ms/tok < floor {args.sol_floor_ms:.3f} ms/tok"
            )
    return errs


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Client for vegajet bench --serve-socket (ping/shutdown/eval/--ab).")
    ap.add_argument("--socket", default=os.environ.get("VJ_SOCKET_PATH", ""),
                    help="Unix socket path (default: $VJ_SOCKET_PATH)")
    ap.add_argument("--connect-timeout", type=float, default=5.0,
                    help="seconds to wait for the socket to appear (default 5)")
    ap.add_argument("--io-timeout", type=float, default=0.0,
                    help="per-request recv timeout seconds (0 = wait until response)")
    ap.add_argument("--ab", nargs=2, metavar=("BASE_HSACO_DIR", "CAND_HSACO_DIR"),
                    help="interleaved base -> cand -> base A/B, parity + cand > both flanks by >1%%")
    ap.add_argument("--hsaco-dir", default="",
                    help="eval: code-object directory to hot-swap to (empty = current)")
    ap.add_argument("--swap-one", nargs=2, metavar=("MODULE", "HSACO_PATH"),
                    help="eval: single-file 8KB .hsaco hot-swap (~0.2 ms) without copying hsaco dir")
    ap.add_argument("--expected-sha256", default="",
                    help="fail closed if output_sha256 does not match")
    ap.add_argument("--expected-launches", type=int, default=0,
                    help="fail closed if reported launch count drifts from expected")
    ap.add_argument("--sol-floor-ms", type=float, default=0.0,
                    help="flag SOL_PLAUSIBILITY_ALARM if measured ms/tok < physical floor")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("-n", "--n", type=int, default=64, help="max tokens to generate")
    ap.add_argument("--sweep", type=int, default=1, help="generate() iterations per eval")
    ap.add_argument("--raw-prompt", action="store_true", help="tokenize prompt verbatim")
    ap.add_argument("--mri", action="store_true", help="request optional MRI diagnostic lines")
    ap.add_argument("mode", nargs="?", choices=("ping", "shutdown", "eval"),
                    help="single command (ignored with --ab)")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if not args.socket:
        ap.error("--socket PATH (or VJ_SOCKET_PATH) is required")
    if args.ab:
        return cmd_ab(args)
    if not args.mode:
        ap.error("choose a mode: ping | shutdown | eval, or use --ab BASE CAND")
    if args.mode == "ping":
        resp = request(args.socket, {"cmd": "ping"}, args.connect_timeout, args.io_timeout)
    elif args.mode == "shutdown":
        resp = request(args.socket, {"cmd": "shutdown"}, args.connect_timeout, args.io_timeout)
    else:
        so = tuple(args.swap_one) if args.swap_one else None
        resp = run_eval(args, args.hsaco_dir, so)
        inv_errs = _check_invariants(resp, args, expect_swapped=bool(so))
        if inv_errs:
            resp["invariant_errors"] = inv_errs
            resp["ok"] = False
    print(json.dumps(resp, indent=2, sort_keys=True))
    return 0 if resp.get("ok", False) else 1


if __name__ == "__main__":
    sys.exit(main())
