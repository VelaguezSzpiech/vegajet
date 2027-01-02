#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Native synthetic-only Qwen4 transfer trial collector: no executable launch or raw data retention."""

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TARGETS = (1024, 4096, 32768)
ARMS = {
    "base": (0, 0, 0),
    "head": (1, 0, 0),
    "pair": (0, 1, 0),
    "both": (1, 1, 0),
    "all": (1, 1, 1),
    "prefill-conv": (0, 0, 1),
    "restore": (0, 0, 0),
}
REPEATS = 5
OUT = 48
SHA = re.compile(r"[0-9a-f]{64}")
SCHEMA = "vegajet.q4.tinygrad-trial.v2"


def need(ok, what):
    if not ok:
        raise ValueError(what)


def positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def filehash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def weight_specs():
    return json.loads((ROOT / "engines/engines.json").read_text())["qwen4"]["files"]


def identity(a):
    # Reject by size before reading multi-GB weights. Never load a model or execute a binary.
    specs = weight_specs()
    need(len(specs) == 2, "expected catalog backbone and PLE")
    weights = []
    for path, spec in zip((a.backbone, a.ple), specs):
        need(
            path.stat().st_size == spec["size"],
            "weight size differs from the native engine catalog; do not load",
        )
        digest = filehash(path)
        need(
            digest == spec["sha256"],
            "weight digest differs from the native engine catalog; do not load",
        )
        weights.append(digest)
    objects = sorted(a.build.glob("*.co"))
    need(objects, "no compiled code objects")
    return {
        "weights": weights,
        "executable": filehash(a.build / "vj_q4_transfer_bench"),
        "modules": {p.name: filehash(p) for p in objects},
    }


def check_id(d):
    need(type(d) is dict and set(d) == {"weights", "executable", "modules"}, "wrong identity schema")
    need(
        d["weights"] == [x["sha256"] for x in weight_specs()],
        "not the two catalog-verified native model files",
    )
    need(
        isinstance(d["modules"], dict)
        and d["modules"]
        and all(re.fullmatch(r"[A-Za-z0-9_]+\.co", name) for name in d["modules"])
        and all(isinstance(s, str) and SHA.fullmatch(s) for s in [d["executable"], *d["modules"].values()]),
        "invalid build identity",
    )


MAX_VRAM = (151 * (1 << 30)) // 5  # Exactly the 30.2-GiB owner cap, rounded down to whole bytes.


def rig_sample(cards=None):
    """Read only. Device-wide used VRAM is conservative; these are boundary samples, not a continuous peak."""
    if cards is None:
        cards = [
            p
            for p in sorted(Path("/sys/bus/pci/drivers/amdgpu").glob("*:*"))
            if (p / "device").read_text().strip() in ("0x66a0", "0x66a1")
        ]
    need(len(cards) == 3, "require exactly three MI50s with readable telemetry")
    values = []
    for path in cards:
        h = [p for p in (path / "hwmon").glob("hwmon*") if (p / "name").read_text().strip() == "amdgpu"]
        need(
            len(h) == 1 and int((h[0] / "power1_cap").read_text()) == 175_000_000,
            "missing/incorrect 175 W MI50 power cap",
        )
        v = int((path / "mem_info_vram_used").read_text())
        hbm = int((h[0] / "temp3_input").read_text()) / 1000
        junction = int((h[0] / "temp2_input").read_text()) / 1000
        need(
            0 <= v <= MAX_VRAM and 0 < hbm < 75 and 0 < junction < 90,
            "unsafe/incomplete MI50 VRAM or temperature reading",
        )
        ras = dict(
            re.findall(r"^\s*(ue|de):\s*(\d+)\s*$", (path / "ras/umc_err_count").read_text(), re.MULTILINE)
        )
        need(
            set(ras) == {"ue", "de"} and all(int(n) == 0 for n in ras.values()),
            "missing or nonzero UMC UE/DE",
        )
        values.append([v, hbm, junction])
    return values


ROW_KEYS = {
    "arm", "ctx", "rep", "prompt_tokens", "generated_tokens", "prompt_sha256", "output_sha256",
    "prefill_ms", "decode_ms", "wall_ms", "head_calls", "pair_calls", "conv_calls", "cache_hits",
    "draft_tokens", "chats", "raw",
}
PREFIX = "VJ_TG_"


def unique_object(items):
    out = {}
    for key, value in items:
        need(key not in out, "duplicate native JSON key")
        out[key] = value
    return out


def parse_sample(row, ctx, arm, rep):
    need(type(row) is dict and set(row) == ROW_KEYS, "wrong native sample schema")
    integers = {
        "ctx": ctx, "rep": rep, "prompt_tokens": ctx, "generated_tokens": OUT,
        "cache_hits": 0, "draft_tokens": 0, "chats": 1, "raw": 1,
    }
    need(
        row["arm"] == arm and all(type(row[k]) is int and row[k] == v for k, v in integers.items()),
        "wrong native arm/context, raw mode, synthetic output length or sample number",
    )
    hits = [row[k] for k in ("head_calls", "pair_calls", "conv_calls")]
    need(
        all(type(h) is int and h >= 0 and (on or h == 0) for on, h in zip(ARMS[arm], hits)),
        "unexpected transfer dispatch",
    )
    need(
        all(isinstance(row[k], str) and SHA.fullmatch(row[k]) for k in ("prompt_sha256", "output_sha256"))
        and all(positive(row[k]) for k in ("prefill_ms", "decode_ms", "wall_ms")),
        "invalid token digests or timings",
    )
    return {
        "input": ctx, "rep": rep, "output": OUT, "hits": hits,
        "prompt_sha": row["prompt_sha256"], "output_sha": row["output_sha256"],
        "prefill_tok_s": ctx * 1000 / row["prefill_ms"],
        "decode_tok_s": (OUT - 1) * 1000 / row["decode_ms"],
        "wall_ms": row["wall_ms"],
    }


def capture(a, stream):
    ident = json.loads(a.identity.read_text())
    check_id(ident)
    peaks = rig_sample()
    samples = 1
    rows = []
    begin = done = False
    marker = {"arm": a.arm, "ctx": a.context, "samples": REPEATS + 1}

    def sample_rig(resident=False):
        nonlocal peaks, samples
        current = rig_sample()
        if resident:
            need(all(v > 0 for v, _, _ in current), "native engine not resident on three cards")
        peaks = [[max(x, y) for x, y in zip(old, new)] for old, new in zip(peaks, current)]
        samples += 1

    # Accept only fixed-schema native records. Ignore diagnostics without retaining or echoing them.
    # The outer owner-controlled foreground pipeline must use pipefail and only promote a
    # pending result when the native executable and the collector both exit successfully.
    while True:
        line = stream.readline(4097)
        if not line:
            break
        need(len(line) <= 4096 and line.endswith("\n"), "oversized or partial native input line")
        if not line.startswith(PREFIX):
            continue
        tag, sep, payload = line.partition(" ")
        need(sep and not done, "unexpected native record")
        try:
            row = json.loads(payload, object_pairs_hook=unique_object)
        except (ValueError, TypeError):
            raise ValueError("malformed native record") from None
        if tag in ("VJ_TG_BEGIN", "VJ_TG_DONE"):
            need(
                row == marker and type(row["ctx"]) is int and type(row["samples"]) is int,
                "wrong native trial marker",
            )
            if tag == "VJ_TG_BEGIN":
                need(not begin and not rows, "duplicate begin marker")
                begin = True
            else:
                need(begin and len(rows) == REPEATS + 1, "early done marker")
                done = True
            sample_rig(resident=begin and not done)
        elif tag == "VJ_TG_SAMPLE":
            need(begin and len(rows) <= REPEATS, "sample outside native trial")
            rows.append(parse_sample(row, a.context, a.arm, len(rows)))
            sample_rig(resident=True)
        else:
            raise ValueError("unexpected native record")
    need(begin and done and len(rows) == REPEATS + 1, "incomplete native trial")
    need(
        len({r["prompt_sha"] for r in rows}) == len({r["output_sha"] for r in rows}) == 1,
        "nondeterministic native token sequence",
    )
    return {
        "schema": SCHEMA,
        "identity": ident,
        "arm": a.arm,
        "contexts": [a.context],
        "rows": rows,
        "rig": {"cap_w": 175, "boundary_samples": samples, "max_vram_bytes_hbm_c_junction_c": peaks},
    }


def indexed(doc, arm):
    need(
        doc["schema"] == SCHEMA
        and doc["arm"] == arm
        and isinstance(doc["contexts"], list)
        and len(doc["contexts"]) == 1
        and all(type(c) is int and c in TARGETS for c in doc["contexts"]),
        "wrong trial identity/arm/targets",
    )
    check_id(doc["identity"])
    rig = doc["rig"]
    peaks = rig["max_vram_bytes_hbm_c_junction_c"]
    need(
        rig["cap_w"] == 175
        and rig["boundary_samples"] == 3 + len(doc["contexts"]) * (REPEATS + 1)
        and len(peaks) == 3
        and all(
            len(card) == 3
            and type(card[0]) is int
            and 0 < card[0] <= MAX_VRAM
            and positive(card[1])
            and card[1] < 75
            and positive(card[2])
            and card[2] < 90
            for card in peaks
        ),
        "missing or unsafe per-card hardware evidence",
    )
    idx = {}
    for r in doc["rows"]:
        key = (r["input"], r["rep"])
        hits = r["hits"]
        need(
            type(key[0]) is int
            and type(key[1]) is int
            and key not in idx
            and r["output"] == OUT
            and all(SHA.fullmatch(r[k]) for k in ("prompt_sha", "output_sha"))
            and len(hits) == 3
            and all(type(h) is int and h >= 0 and (on or h == 0) for on, h in zip(ARMS[arm], hits))
            and all(positive(r[k]) for k in ("wall_ms", "prefill_tok_s", "decode_tok_s")),
            "invalid or duplicate trial row",
        )
        idx[key] = r
    need(
        set(idx) == {(c, i) for c in doc["contexts"] for i in range(REPEATS + 1)},
        "incomplete trial",
    )
    return idx


def compare(base, cand, restore):
    arm = cand["arm"]
    need(
        arm in ("head", "pair", "both", "prefill-conv", "all"),
        "candidate must enable a transfer",
    )
    docs = [base, cand, restore]
    sets = [indexed(d, a) for d, a in zip(docs, ("base", arm, "restore"))]
    need(
        all(d["identity"] == base["identity"] and d["contexts"] == base["contexts"] for d in docs),
        "identities or cases differ",
    )
    report = []
    for ctx in base["contexts"]:
        rows = [[s[ctx, i] for i in range(1, REPEATS + 1)] for s in sets]
        need(
            len({s[ctx, i]["prompt_sha"] for s in sets for i in range(REPEATS + 1)}) == 1
            and len({s[ctx, i]["output_sha"] for s in sets for i in range(REPEATS + 1)}) == 1,
            f"{ctx}: deterministic output/prompt changed: reject this comparison",
        )
        covered = all(all((not on) or h > 0 for on, h in zip(ARMS[arm], r["hits"])) for r in rows[1])
        for k in ("prefill_tok_s", "decode_tok_s", "wall_ms"):
            a, b, c = [statistics.median(r[k] for r in group) for group in rows]
            report.append(
                {
                    "context": ctx,
                    "metric": k,
                    "dispatch": "observed" if covered else "not_observed_for_all_runs",
                    "base_p50": a,
                    "candidate_p50": b,
                    "restore_p50": c,
                    "delta_pct": 100 * (b / ((a + c) / 2) - 1),
                    "base_restore_drift_pct": 100 * (c / a - 1),
                }
            )
    return {
        "candidate": arm,
        "note": "Measured descriptive A/B/A only. No cross-GPU speedup, significance or promotion claim.",
        "results": report,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="op", required=True)
    i = sub.add_parser("identify")
    i.add_argument("--gguf", dest="backbone", type=Path, required=True)
    i.add_argument("--ple", type=Path, required=True)
    i.add_argument("--build", type=Path, required=True)
    t = sub.add_parser("capture")
    t.add_argument("--arm", choices=ARMS, required=True)
    t.add_argument("--identity", type=Path, required=True)
    t.add_argument("--context", type=int, choices=TARGETS, required=True)
    c = sub.add_parser("compare")
    c.add_argument("paths", nargs=3, type=Path, metavar="ARM_JSON")
    for q in (i, t):
        q.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    try:
        if a.op == "compare":
            print(
                json.dumps(
                    compare(*(json.loads(path.read_text()) for path in a.paths)),
                    indent=2,
                )
            )
            return
        need(not a.out.exists(), "refusing to overwrite an existing result")
        data = identity(a) if a.op == "identify" else capture(a, sys.stdin)
        with a.out.open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as e:
        p.exit(2, f"trial rejected: {e}\n")


if __name__ == "__main__":
    main()
