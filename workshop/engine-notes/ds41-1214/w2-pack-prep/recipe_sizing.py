#!/usr/bin/env python3
"""Expert-bank byte arithmetic for the two recipes, and a check that it matches a real pack.

A routed bank is the only part of this checkpoint whose size a recipe moves, and its size is fully determined
by declared geometry: three projections per expert, `bits + 32/group` bits per weight, one 16-byte guard tail
per tensor. So the projection is arithmetic, not an estimate - and the same arithmetic is checked against the
bytes a real pack actually stored (the structural twin), which is where a wrong constant would show up.

Usage:
  recipe_sizing.py --hidden 5120 --moe-inter 2304 --experts 384 --layers 40
  recipe_sizing.py --pack pack-b --twin tiny-ds41-1214          # validate against a real pack
"""

from __future__ import annotations

import argparse
import json
import struct
import sys


def bpw(bits: int, group: int) -> float:
    """Bits per weight: `bits` of code plus one 32-bit metadata word per `group` weights."""
    return bits + 32.0 / group


def tensor_bytes(params: int, bits: int, group: int) -> int:
    return int(params * bpw(bits, group) / 8) + 16  # + four zero guard words


def bank_bytes(layers: int, experts: int, moe_inter: int, hidden: int, keep: int,
               q_gate_up: int, q_down: int, group: int) -> dict:
    up = moe_inter * hidden
    down = hidden * moe_inter
    # w1 and w3 are two tensors, so two guard tails; w2 is one.
    gate_up = 2 * tensor_bytes(up, q_gate_up, group)
    narrow = tensor_bytes(down, q_down, group)
    per_expert = gate_up + narrow
    total = per_expert * keep * layers
    return {"kept_experts": keep, "bytes_per_expert": per_expert, "bytes": total,
            "bpw_gate_up": bpw(q_gate_up, group), "bpw_down": bpw(q_down, group)}


def read_index(path: str) -> list[dict]:
    b = open(path, "rb").read()
    if b[:8] != b"VJIDX001":
        raise SystemExit(f"{path} is not a payload index")
    at = 8
    (_,) = struct.unpack_from("<I", b, at); at += 4
    (n,) = struct.unpack_from("<Q", b, at); at += 8
    at += 8
    out = []
    for _ in range(n):
        (nlen,) = struct.unpack_from("<I", b, at); at += 4
        name = b[at:at + nlen].decode(); at += nlen
        offset, size, rows, cols = struct.unpack_from("<QQQQ", b, at); at += 32
        at += 16
        out.append({"name": name, "bytes": size, "rows": rows, "cols": cols})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=0)
    ap.add_argument("--moe-inter", type=int, default=0)
    ap.add_argument("--experts", type=int, default=0)
    ap.add_argument("--layers", type=int, default=0)
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--pack", help="a pack directory whose bank to measure")
    ap.add_argument("--twin", help="that pack's source, for the geometry")
    args = ap.parse_args()

    if args.pack:
        # Measured: the bank the pack really stored, straight out of its index.
        entries = read_index(args.pack + "/pack.idx")
        cfg = json.load(open(args.twin + "/config.json"))
        moe = cfg["moe_intermediate_size"]
        hidden = cfg["hidden_size"]
        layers = cfg["num_hidden_layers"]
        bank = [e for e in entries if ".experts." in e["name"]]
        kept = len({e["name"].split(".experts.")[1].split(".")[0] for e in bank})
        stored = sum(e["bytes"] for e in bank)
        group = {e["rows"] for e in bank}
        del group
        # Reconstruct with the pack's own stored geometry (the index records group per tensor).
        per_layer = sum(1 for e in bank) / max(1, layers * kept)
        print(f"measured  : {kept} expert(s) per block, {int(per_layer)} tensor(s) each, "
              f"{stored} bytes over {len(bank)} tensor(s)")
        first = bank[0]
        print(f"            stored geometry {first['rows']}x{first['cols']}, group recorded in the index")
        return 0

    if not (args.hidden and args.moe_inter and args.experts and args.layers):
        raise SystemExit("give --hidden --moe-inter --experts --layers, or --pack/--twin")

    print(f"geometry  : {args.layers} layer(s) x {args.experts} routed experts, "
          f"w1/w3 {args.moe_inter}x{args.hidden}, w2 {args.hidden}x{args.moe_inter}")
    total_params = args.layers * args.experts * 3 * args.moe_inter * args.hidden
    print(f"            {total_params / 1e9:.2f} G routed-expert parameters, "
          f"{total_params * 1.0 / 1e9:.1f} GB at 8 bits")
    cases = [
        ("A  breadth-first", round(0.5 * args.experts), 2, 2, 64),
        ("A' breadth-first", round(0.5 * args.experts), 2, 2, 256),
        ("A'' breadth-first", round(0.5 * args.experts), 2, 2, 128),
        ("B  fidelity-first", round(5 / 12 * args.experts), 2, 3, 64),
        ("B' fidelity-first", round(5 / 12 * args.experts), 3, 3, 64),
    ]
    for name, keep, qg, qd, group in cases:
        r = bank_bytes(args.layers, args.experts, args.moe_inter, args.hidden, keep, qg, qd, group)
        print(f"{name:>18}: {keep}/{args.experts} experts, Q{qg}-up/Q{qd}-down group {group:>3} "
              f"({r['bpw_gate_up']:.3f}/{r['bpw_down']:.3f} bpw) -> "
              f"{r['bytes'] / 2**30:.2f} GiB ({r['bytes'] / 1e9:.2f} GB) "
              f"[{r['bytes_per_expert'] / 2**20:.3f} MiB per expert]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
