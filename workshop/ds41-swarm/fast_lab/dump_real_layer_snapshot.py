#!/usr/bin/env python3
"""v2 Piece D: Extract a compact (<=150 MB) real Layer-0 Dense + MoE weight snapshot from Recipe D
(strictly read-only source) plus --attach-activations for real Layer-0 activations from VJ_DUMP_LAYER=0.
"""
import argparse
import hashlib
import json
import re
import shutil
import struct
from pathlib import Path

from build_twin2_pack import read_idx


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def select_l0_tensors(entries, max_experts: int = 8):
    """Pick 1 real Dense block (L0 wo_a/wo_b/wq_a/wkv + router/hc) + first K L0 routed experts + shared."""
    dense_pats = (
        re.compile(r"^layers\.0\.attn\.(wo_a|wo_b|wq_a|wkv_a|wkv)\."),
        re.compile(r"^layers\.0\.ffn\.gate\."),
        re.compile(r"^layers\.0\.ffn_gate_inp\."),
        re.compile(r"^layers\.0\.hc_"),
        re.compile(r"^layers\.0\.(attn_norm|ffn_norm)\."),
        re.compile(r"^layers\.0\.ffn\.shared_experts\."),
    )
    expert_re = re.compile(r"^layers\.0\.(?:ffn|mlp)\.experts\.(\d+)\.")
    alt_expert_re = re.compile(r"^layers\.0\.experts\.(\d+)\.")

    picked = []
    for e in entries:
        n = e["name"]
        if any(p.match(n) for p in dense_pats):
            picked.append(("dense", e))
            continue
        m = expert_re.match(n) or alt_expert_re.match(n)
        if m and int(m.group(1)) < max_experts:
            picked.append(("moe", e))
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d")
    ap.add_argument("--out", default="/srv/dev-bulk/vj-ds41-swarm/fast_lab/snapshots/ds41_l0_real")
    ap.add_argument("--max-experts", type=int, default=6, help="Number of real L0 routed experts (keeps total <=150 MB)")
    ap.add_argument("--max-mb", type=float, default=150.0)
    ap.add_argument("--attach-activations", default="", help="Copy/index VJ_DUMP_LAYER=0 real activation dumps into snapshot")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"

    if args.attach_activations:
        act_src = Path(args.attach_activations)
        act_dir = out / "activations"
        act_dir.mkdir(parents=True, exist_ok=True)
        attached = []
        if act_src.is_file():
            dst = act_dir / act_src.name
            shutil.copy2(act_src, dst)
            attached.append({"file": str(dst.relative_to(out)), "bytes": dst.stat().st_size, "sha256": sha256_bytes(dst.read_bytes())})
        elif act_src.is_dir():
            for p in sorted(act_src.rglob("*")):
                if p.is_file() and p.stat().st_size <= 64 * 1024 * 1024:
                    dst = act_dir / p.name
                    shutil.copy2(p, dst)
                    attached.append({"file": str(dst.relative_to(out)), "bytes": dst.stat().st_size, "sha256": sha256_bytes(dst.read_bytes())})
        m = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        m["activations"] = attached
        manifest_path.write_text(json.dumps(m, indent=2) + "\n")
        print(f"[snapshot] Attached {len(attached)} real activation file(s) into {act_dir}")
        return

    src = Path(args.src)
    pack_manifest = json.loads((src / "pack.json").read_text())
    _, _, _, entries = read_idx(src / "pack.idx")
    picked = select_l0_tensors(entries, max_experts=args.max_experts)

    # Cap total bytes strictly <= args.max_mb (prioritize dense first, then MoE experts)
    max_bytes = int(args.max_mb * 1024 * 1024)
    dense_items = [e for k, e in picked if k == "dense"]
    moe_items = [e for k, e in picked if k == "moe"]

    kept = []
    total = 0
    for kind, lst in (("dense", dense_items), ("moe", moe_items)):
        for e in lst:
            if total + e["bytes"] > max_bytes:
                continue
            kept.append((kind, e))
            total += e["bytes"]

    src_data = src / pack_manifest["data"]["shards"][0]
    records = []
    with src_data.open("rb") as fin:
        for kind, e in kept:
            fin.seek(e["offset"])
            raw = fin.read(e["bytes"])
            if len(raw) != e["bytes"]:
                raise RuntimeError(f"Short read for {e['name']}")
            safe = e["name"].replace("/", "_") + ".bin"
            (out / safe).write_bytes(raw)
            nonzero = sum(1 for b in raw[:4096] if b != 0)
            records.append(
                {
                    "kind": kind,
                    "name": e["name"],
                    "file": safe,
                    "bytes": e["bytes"],
                    "rows": e["rows"],
                    "cols": e["cols"],
                    "format": e["format"],
                    "group": e["group"],
                    "disk_type": e["disk_type"],
                    "sha256": sha256_bytes(raw),
                    "head4k_nonzero": nonzero,
                }
            )

    summary = {
        "source": str(src),
        "total_bytes": total,
        "total_mb": round(total / (1024 * 1024), 2),
        "dense_tensors": sum(1 for r in records if r["kind"] == "dense"),
        "moe_tensors": sum(1 for r in records if r["kind"] == "moe"),
        "capture_activations_hint": "VJ_DUMP_LAYER=0 VJ_DUMP_TAG=l0_real vegajet bench ... then dump_real_layer_snapshot.py --attach-activations <dir>",
        "tensors": records,
    }
    manifest_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"[dump_real_layer_snapshot] OK: {out} | {summary['dense_tensors']} dense + "
        f"{summary['moe_tensors']} moe = {len(records)} tensors | {summary['total_mb']} MB (<= {args.max_mb} MB)"
    )


if __name__ == "__main__":
    main()
