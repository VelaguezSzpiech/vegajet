#!/usr/bin/env python3
"""One NemoChonk-Nano benchmark: prefill tok/s, raw decode tok/s, MTP decode tok/s + acceptance, parity.

  gpuq run --cards 3 --wait 600 --max-sec 120 --purpose m5n-mtp-prefill -- \\
      python3 tools/vj_m5n_bench.py --engine BIN --pack DIR --tokenizer tekken.json --out DIR

This script never calls gpuq itself. --encode-only writes the fixed prompt ids and needs no GPU.
Parity (hard fail, exit 2): raw ids identical across repeats, MTP ids identical to raw ids, and raw
ids identical to --ref (a previous ids.json, e.g. from the CPU reference) when given.
Engine contract: see INTERFACES.md (mtp-prefill lane). --long-prompt N adds a prefill prompt of about
N tokens built by repeating the fixed texts. --mri sets VJ_RANK_MRI=1 and keeps the engine logs; on a
parity or engine failure the logs go through tools/vj_mri_diagnose.py.
"""
import argparse
import base64
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPTS = HERE / "m5n" / "prompts.json"
TAG = "VJ_M5N_RESULT "
# Tekken v15 split pattern restricted to ASCII: \p{Lu}.. -> [A-Z], \p{Ll}.. -> [a-z], \p{N} -> \d.
_NL = r"(?:(?![\r\n])[\W_])?"
SPLIT = re.compile(_NL + r"[A-Z]*[a-z]+|" + _NL + r"[A-Z]+[a-z]*|\d{1,3}(?=(?:\d{3})*(?!\d))|\d{1,2}"
                   r"| ?(?:(?!\s)[\W_])+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")


class Tekken:
    def __init__(self, path):
        t = json.loads(Path(path).read_text())
        n = t["config"]["default_vocab_size"]
        self.n_special = t["config"].get("default_num_special_tokens", len(t.get("special_tokens", [])))
        self.ranks = {base64.b64decode(v["token_bytes"]): v["rank"]
                      for v in t["vocab"][:n - self.n_special]}
        self.bos = next((s["rank"] for s in t.get("special_tokens", []) if s["token_str"] == "<s>"), 1)

    def encode(self, text):
        if not text.isascii():
            raise ValueError("fixed prompts must be ASCII")
        pieces = SPLIT.findall(text)
        if "".join(pieces) != text:
            raise ValueError("tokenizer split lost characters")
        ids = [self.bos]
        for piece in pieces:
            parts = [bytes([b]) for b in piece.encode()]
            while len(parts) > 1:
                best = min(((self.ranks.get(parts[i] + parts[i + 1], 1 << 60), i)
                            for i in range(len(parts) - 1)))
                if best[0] == 1 << 60:
                    break
                i = best[1]
                parts[i:i + 2] = [parts[i] + parts[i + 1]]
            ids += [self.ranks[p] + self.n_special for p in parts]
        return ids


def build_prompts(tok, long_tokens):
    items = json.loads(PROMPTS.read_text())
    out = [{"id": p["id"], "max_new": p["max_new"], "ids": tok.encode(p["text"])} for p in items]
    if long_tokens:
        body = [t for p in out for t in p["ids"][1:]]
        ids = [out[0]["ids"][0]] + (body * (long_tokens // len(body) + 1))[:long_tokens - 1]
        out.append({"id": f"long{long_tokens}", "max_new": 2, "ids": ids})
    return out


def parse_results(text):
    rows = {}
    for line in text.splitlines():
        if line.startswith(TAG):
            row = json.loads(line[len(TAG):])
            rows[row["id"]] = row
    return rows


def run_engine(args, prompts_file, spec, rep):
    log = args.out / f"engine_{spec}_{rep}.log"
    cmd = [args.engine, "--pack", args.pack, "--prompts", str(prompts_file), "--spec", spec, *args.engine_arg]
    env = dict(os.environ, **({"VJ_RANK_MRI": "1"} if args.mri else {}))
    with open(log, "w") as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, timeout=args.timeout).returncode
    if rc:
        diagnose(args, log)
        raise SystemExit(f"engine failed rc={rc}, see {log}")
    return parse_results(log.read_text(errors="replace")), log


def diagnose(args, log, ref_log=None):
    if args.mri:
        cmd = [sys.executable, str(HERE / "vj_mri_diagnose.py"), str(log), "--out", str(args.out / "diagnosis")]
        subprocess.run(cmd + (["--ref-log", str(ref_log)] if ref_log else []), check=False)


def rate(tokens, ms):
    return 1000.0 * tokens / ms if ms > 0 else None


def summarize(prompts, raw_runs, mtp_runs, ref):
    failures, rows = [], []
    for p in prompts:
        pid = p["id"]
        missing = [i for i, r in enumerate(raw_runs + mtp_runs) if pid not in r]
        if missing:
            failures.append(f"{pid}: no result in run(s) {missing}")
            continue
        base = raw_runs[0][pid]["ids"]
        if len(base) != p["max_new"]:
            failures.append(f"{pid}: emitted {len(base)} of {p['max_new']} tokens")
        for name, runs in (("raw", raw_runs), ("mtp", mtp_runs)):
            for i, r in enumerate(runs):
                got = r[pid]["ids"]
                if got != base:
                    at = next((j for j, (a, b) in enumerate(zip(got, base)) if a != b), min(len(got), len(base)))
                    failures.append(f"{pid}: {name}[{i}] diverges from raw[0] at token {at}")
        # A reference may be shorter (slow CPU oracle): it must be a non-empty prefix.
        if ref is not None and (not ref.get(pid) or base[:len(ref[pid])] != ref[pid]):
            failures.append(f"{pid}: raw differs from reference ids")

        def med(runs, f):
            vals = [f(r[pid]) for r in runs]
            return statistics.median(vals) if vals and all(v is not None for v in vals) else None

        drafted = sum(r[pid].get("drafted", 0) for r in mtp_runs)
        accepted = sum(r[pid].get("accepted", 0) for r in mtp_runs)
        rows.append({
            "id": pid, "prompt_tokens": len(p["ids"]), "new_tokens": len(base),
            "prefill_tok_s": med(raw_runs, lambda r: rate(r["prompt_tokens"], r["prefill_ms"])),
            "raw_tok_s": med(raw_runs, lambda r: rate(len(r["ids"]) - 1, r["decode_ms"])),
            "mtp_tok_s": med(mtp_runs, lambda r: rate(len(r["ids"]) - 1, r["decode_ms"])),
            "acceptance": accepted / drafted if drafted else None, "drafted": drafted, "accepted": accepted,
            "k_hist": [sum(c) for c in zip(*(r[pid].get("k_hist", [0] * 4) for r in mtp_runs))],
        })
    return rows, failures


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine")
    ap.add_argument("--pack")
    ap.add_argument("--engine-arg", action="append", default=[])
    ap.add_argument("--tokenizer", default=os.environ.get("VJ_M5N_TEKKEN", str(HERE.parents[1] / "work" / "tekken.json")))
    ap.add_argument("--prompts", type=Path, help="pre-encoded prompts.jsonl instead of --tokenizer")
    ap.add_argument("--long-prompt", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--ref", type=Path, help="ids.json to compare raw output against")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mri", action="store_true")
    ap.add_argument("--timeout", type=int, default=110)
    ap.add_argument("--encode-only", action="store_true")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.prompts:
        prompts = [json.loads(x) for x in args.prompts.read_text().splitlines() if x.strip()]
    else:
        prompts = build_prompts(Tekken(args.tokenizer), args.long_prompt)
    pfile = args.out / "prompts.jsonl"
    pfile.write_text("".join(json.dumps(p) + "\n" for p in prompts))
    if args.encode_only:
        print(json.dumps({p["id"]: len(p["ids"]) for p in prompts}))
        return 0
    if not args.engine or not args.pack:
        ap.error("--engine and --pack are required")
    raw, mtp, logs = [], [], []
    for rep in range(args.reps):
        for spec, dest in (("off", raw), ("mtp", mtp)):
            rows, log = run_engine(args, pfile, spec, rep)
            dest.append(rows)
            logs.append(log)
    ref = json.loads(args.ref.read_text()) if args.ref else None
    rows, failures = summarize(prompts, raw, mtp, ref)
    (args.out / "ids.json").write_text(json.dumps({k: v["ids"] for k, v in raw[0].items()}))
    result = {"parity": "PASS" if not failures else "FAIL", "failures": failures,
              "reference_checked": ref is not None, "reps": args.reps, "rows": rows}
    (args.out / "result.json").write_text(json.dumps(result, indent=1))

    def f(v):
        return "n/a" if v is None else f"{v:.1f}"

    print("prompt     tokens  prefill_tok/s  raw_tok/s  mtp_tok/s  accept")
    for r in rows:
        print(f"{r['id']:10s} {r['prompt_tokens']:6d} {f(r['prefill_tok_s']):>14s} {f(r['raw_tok_s']):>10s} "
              f"{f(r['mtp_tok_s']):>10s}  {'n/a' if r['acceptance'] is None else format(r['acceptance'], '.2f')}")
    print("parity:", result["parity"], "(reference checked)" if ref is not None else "(no reference: self-consistency only)")
    for line in failures:
        print("  " + line)
    if failures:
        diagnose(args, logs[-1], logs[0])
    return 2 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
