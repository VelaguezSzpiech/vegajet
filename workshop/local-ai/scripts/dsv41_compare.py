#!/usr/bin/env python3
"""dsv41_compare.py (session 80346f) - token/logprob correctness gate: strata-dsv41 (candidate) vs llama.cpp (reference)
on the same prompt ids (scripts/dsv41_prompts.py output).

Normalized engine file (JSON), what every subcommand below writes and `gate` reads:
  {"engine": str, "prompt": name, "prompt_ids_sha256": str, "prompt_len": L,
   "tokens":  [t0, t1, ...]        the reference continuation (greedy) - or, for a teacher-forced candidate, the
                                    tokens it was fed (= the reference's) ,
   "greedy":  [g0, g1, ...]        optional: the engine's own free-running greedy tokens,
   "positions": [{"top": [[id, logprob], ...] (descending), "lp": {"id": logprob, ...} (optional extra ids)}, ...]}
  positions[j] is the distribution that predicts tokens[j] (prompt + tokens[:j] already seen).

Subcommands
  llama-fetch   --url URL --prompt P.json --n N [--top-k 20] --out REF.json
                POST /completion to a running llama-server: prompt = the ids (no BOS added: the ids carry it),
                n_predict N, temperature 0 (greedy), n_probs K, post_sampling_probs false (softmax of the raw logits),
                cache_prompt false (llama.cpp issue #30944: cached-prefix reuse corrupts one token on deepseek41).
  strata-dump   --dump LOGITS.f32 --prompt P.json --ref REF.json --out CAND.json [--vocab 129280] [--top-k 20]
                [--greedy-stdout OUT.txt]
                LOGITS.f32 = `strata-dsv41 --ids @<prompt + ref tokens> --dump-logits F` (teacher forced: the engine
                is fed the prompt followed by the reference's tokens; row i = float32[vocab] logits after id i). The
                candidate's own greedy run (`--ids @P.ids --n N`, stdout "a,b,c,") can be attached with --greedy-stdout.
  strata-ids    --prompt P.json --ref REF.json --out IDS.txt     write prompt ids + ref tokens[:-1] (strata --ids @file)
  strata-greedy --stdout OUT.txt --prompt P.json --out CAND.json  greedy tokens only (no logprobs)
  gate          REF.json CAND.json [--min-identical 64] [--top1 0.95] [--kl 0.05] [--min-positions 64] [--json OUT]

GATE (exit 0 = pass, 1 = fail, 2 = unusable input):
  PASS if  (A) the candidate's free-running greedy tokens equal the reference's for >= --min-identical (64) tokens
           (counted from the first generated token; an EOS inside the identical prefix also passes if both stop there)
       or  (B) over >= --min-positions (64) teacher-forced positions: top-1 agreement >= --top1 (0.95)
               AND mean KL(ref || cand) < --kl (0.05 nats).
  KL is estimated from the reference's top-k plus one "rest" bucket: sum_i p_i (log p_i - log q_i) + p_rest
  log(p_rest / q_rest). Grouping can only lower KL, so this is a LOWER BOUND on the true per-position KL; with
  K = 20 on a peaked coding distribution the rest bucket is usually < 1e-3. When the candidate lacks an id
  (top-k only candidates, e.g. llama vs llama), q for that id is bounded by the candidate's smallest top-k
  probability and the estimate is marked approximate.
  Reported also: first divergence (teacher forced and free running), whether the reference was a near-tie there
  (top1 - top2 < 0.05 nats: a tie flip is not evidence of a bug), max/p95 KL, worst positions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import math
import pathlib
import sys
import urllib.request

if "strata-dump" in sys.argv[1:2]:   # numpy lives in the hfconvert venv on this box
    try:
        import numpy  # noqa: F401
    except ImportError:
        import os
        venv = pathlib.Path.home() / "venvs/hfconvert"
        if (venv / "bin/python").exists() and pathlib.Path(sys.prefix) != venv:
            os.execv(str(venv / "bin/python"), [str(venv / "bin/python"), *sys.argv])
        raise

EOS = 1  # tokenizer.ggml.eos_token_id (GGUF shard 1)
TIE_NATS = 0.05


def ids_sha(ids):
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()


def load_prompt(p):
    d = json.loads(pathlib.Path(p).read_text())
    if ids_sha(d["ids"]) != d["ids_sha256"]:
        sys.exit(f"unusable: {p}: ids do not match ids_sha256")
    return d


def write(path, obj):
    pathlib.Path(path).write_text(json.dumps(obj))
    print(f"wrote {path}")


# ---------------------------------------------------------------- llama.cpp reference
def cmd_llama_fetch(a):
    pr = load_prompt(a.prompt)
    body = {"prompt": pr["ids"], "n_predict": a.n, "temperature": 0.0, "n_probs": a.top_k, "post_sampling_probs": False,
            "cache_prompt": False, "return_tokens": True, "stream": False, "seed": 1}
    if a.ignore_eos:
        body["ignore_eos"] = True
    req = urllib.request.Request(a.url.rstrip("/") + "/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=a.timeout))
    probs = r.get("completion_probabilities") or []
    toks = r.get("tokens") or [p["id"] for p in probs]
    pos = []
    for p in probs:
        top = [[t["id"], t["logprob"]] for t in p["top_logprobs"]]
        pos.append({"top": top, "lp": {str(p["id"]): p["logprob"]}})
    if len(pos) != len(toks):
        sys.exit(f"unusable: {len(toks)} tokens but {len(pos)} probability rows")
    out = {"engine": f"llama.cpp {a.engine_label}".strip(), "prompt": pr["name"], "prompt_ids_sha256": pr["ids_sha256"],
           "prompt_len": len(pr["ids"]), "tokens": toks, "greedy": toks, "positions": pos,
           "timings": r.get("timings"), "request": {k: v for k, v in body.items() if k != "prompt"}}
    write(a.out, out)


# ---------------------------------------------------------------- strata-dsv41 candidate
def parse_stdout_ids(path):
    best = []
    for line in pathlib.Path(path).read_text().splitlines():
        # 80346f: the engine can append timing text to the id line ("...,339 ms around, verifying ..."): take the
        # leading run of comma-separated ids when it is long enough to be the answer (>= 4 ids)
        m = re.match(r"^\s*(\d+(?:,\d+){3,}),?", line)
        if m:
            best = [int(x) for x in m.group(1).split(",")]
    return best


def cmd_strata_ids(a):
    pr, ref = load_prompt(a.prompt), json.loads(pathlib.Path(a.ref).read_text())
    ids = pr["ids"] + ref["tokens"][:-1]   # the last ref token predicts nothing we compare
    pathlib.Path(a.out).write_text(",".join(map(str, ids)))
    print(f"wrote {a.out}: {len(pr['ids'])} prompt + {len(ref['tokens']) - 1} reference tokens")


def cmd_strata_dump(a):
    import numpy as np
    pr, ref = load_prompt(a.prompt), json.loads(pathlib.Path(a.ref).read_text())
    if ref["prompt_ids_sha256"] != pr["ids_sha256"]:
        sys.exit("unusable: the reference was made from another prompt")
    raw = np.memmap(a.dump, dtype=np.float32, mode="r")
    if raw.size % a.vocab:
        sys.exit(f"unusable: {a.dump}: {raw.size} floats is not a multiple of vocab {a.vocab}")
    rows = raw.reshape(-1, a.vocab)
    L, n = len(pr["ids"]), len(ref["tokens"])
    need = L - 1 + n   # rows for ids[0 .. L+n-2]
    if rows.shape[0] < need:
        sys.exit(f"unusable: dump has {rows.shape[0]} rows, need {need} (prompt {L} + {n - 1} fed ref tokens)")
    pos, nonfinite = [], 0
    for j in range(n):
        x = np.asarray(rows[L - 1 + j], dtype=np.float64)
        if not np.all(np.isfinite(x)):
            nonfinite += 1
            x = np.nan_to_num(x, nan=-1e30, posinf=1e30, neginf=-1e30)
        m = x.max()
        lse = m + math.log(np.exp(x - m).sum())
        lp = x - lse
        top = np.argpartition(-lp, a.top_k)[:a.top_k]
        top = top[np.argsort(-lp[top])]
        extra = {str(i): float(lp[i]) for i, _ in ref["positions"][j]["top"]}
        extra[str(ref["tokens"][j])] = float(lp[ref["tokens"][j]])
        pos.append({"top": [[int(i), float(lp[i])] for i in top], "lp": extra})
    out = {"engine": a.engine_label, "prompt": pr["name"], "prompt_ids_sha256": pr["ids_sha256"], "prompt_len": L,
           "tokens": ref["tokens"], "teacher_forced": True, "positions": pos, "nonfinite_rows": nonfinite,
           "dump_rows": int(rows.shape[0])}
    if a.greedy_stdout:
        out["greedy"] = parse_stdout_ids(a.greedy_stdout)
    write(a.out, out)


def cmd_strata_greedy(a):
    pr = load_prompt(a.prompt)
    g = parse_stdout_ids(a.stdout)
    if not g:
        sys.exit(f"unusable: no token line in {a.stdout}")
    write(a.out, {"engine": a.engine_label, "prompt": pr["name"], "prompt_ids_sha256": pr["ids_sha256"],
                  "prompt_len": len(pr["ids"]), "tokens": g, "greedy": g, "positions": []})


# ---------------------------------------------------------------- gate
def kl_pos(rp, cp):
    """KL(ref || cand) over ref top-k + rest bucket; returns (kl, approximate?)"""
    ref_top = rp["top"]
    cand = {int(k): v for k, v in cp.get("lp", {}).items()}
    for i, l in cp.get("top", []):
        cand.setdefault(int(i), l)
    floor = min((l for _, l in cp.get("top", [])), default=None)
    approx, kl, ps, qs = False, 0.0, 0.0, 0.0
    for i, lpi in ref_top:
        if i in cand:
            lqi = cand[i]
        else:
            if floor is None:
                return None, True
            lqi, approx = floor, True
        p = math.exp(lpi)
        kl += p * (lpi - lqi)
        ps += p
        qs += math.exp(lqi)
    pr, qr = max(0.0, 1.0 - ps), max(1e-12, 1.0 - qs)
    if pr > 1e-12:
        kl += pr * (math.log(pr) - math.log(qr))
    return max(0.0, kl), approx


def cmd_gate(a):
    ref, cand = (json.loads(pathlib.Path(p).read_text()) for p in (a.ref, a.cand))
    if ref["prompt_ids_sha256"] != cand["prompt_ids_sha256"]:
        print("unusable: different prompts")
        return 2
    rep = {"ref": ref["engine"], "cand": cand["engine"], "prompt": ref["prompt"], "prompt_len": ref["prompt_len"],
           "thresholds": {"min_identical": a.min_identical, "top1": a.top1, "kl": a.kl, "min_positions": a.min_positions}}
    # (A) free-running greedy
    rg, cg = ref.get("greedy") or ref["tokens"], cand.get("greedy")
    ident = None
    if cg:
        ident = 0
        for x, y in zip(rg, cg):
            if x != y:
                break
            ident += 1
        both_stop = ident == min(len(rg), len(cg)) and ident > 0 and rg[ident - 1] == EOS and cg[ident - 1] == EOS
        rep["greedy"] = {"identical_prefix": ident, "ref_len": len(rg), "cand_len": len(cg), "both_eos": both_stop,
                         "first_divergence": None if ident == min(len(rg), len(cg)) else ident}
        if rep["greedy"]["first_divergence"] is not None and ident < len(ref.get("positions", [])):
            t = ref["positions"][ident]["top"]
            rep["greedy"]["ref_margin_at_divergence"] = t[0][1] - t[1][1] if len(t) > 1 else None
    g = rep.get("greedy", {})
    # 80346f fix: an EOS pass needs both sequences fully identical (no early divergence) and >= 16 tokens, so a
    # one-token identical prefix that happens to end in EOS can no longer bypass --min-identical
    eos_ok = bool(g.get("both_eos")) and ident is not None and ident >= 16 and ident == g.get("ref_len") == g.get("cand_len")
    pass_a = ident is not None and (ident >= a.min_identical or eos_ok)
    # (B) teacher-forced distributions
    rp, cp = ref.get("positions", []), cand.get("positions", [])
    n = min(len(rp), len(cp))
    if not cand.get("teacher_forced"):   # two free runs: their distributions are comparable only on a shared prefix
        n = next((j for j in range(n) if cand["tokens"][j] != ref["tokens"][j]), n)
    pass_b = False
    if n:
        agree, kls, approx_any, first_tf, rows = 0, [], False, None, []
        for j in range(n):
            r1, c1 = rp[j]["top"][0][0], cp[j]["top"][0][0]
            same = r1 == c1
            agree += same
            k, ap = kl_pos(rp[j], cp[j])
            approx_any |= ap
            if k is not None:
                kls.append(k)
            margin = rp[j]["top"][0][1] - rp[j]["top"][1][1] if len(rp[j]["top"]) > 1 else None
            if not same and first_tf is None:
                first_tf = {"pos": j, "ref_top1": r1, "cand_top1": c1, "ref_margin": margin,
                            "near_tie": margin is not None and margin < TIE_NATS}
            rows.append((k if k is not None else -1, j, r1, c1))
        s = sorted(kls)
        mean = sum(kls) / len(kls) if kls else float("inf")
        rep["teacher_forced"] = {"positions": n, "top1_agreement": agree / n, "kl_mean": mean,
                                 "kl_p95": s[int(0.95 * (len(s) - 1))] if s else None, "kl_max": s[-1] if s else None,
                                 "kl_is_lower_bound": True, "kl_approximate": approx_any, "first_divergence": first_tf,
                                 "worst": [{"pos": j, "kl": k, "ref": r, "cand": c} for k, j, r, c in sorted(rows, reverse=True)[:5]],
                                 "nonfinite_rows": cand.get("nonfinite_rows", 0)}
        pass_b = n >= a.min_positions and agree / n >= a.top1 and mean < a.kl and not cand.get("nonfinite_rows")
    rep["pass_A_greedy"], rep["pass_B_distribution"] = pass_a, pass_b
    rep["verdict"] = "PASS" if (pass_a or pass_b) else "FAIL"
    if not cg and not n:
        rep["verdict"] = "UNUSABLE"
    txt = json.dumps(rep, indent=1)
    print(txt)
    if a.json:
        pathlib.Path(a.json).write_text(txt)
    return {"PASS": 0, "FAIL": 1}.get(rep["verdict"], 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("llama-fetch")
    p.add_argument("--url", default="http://127.0.0.1:8190")
    p.add_argument("--prompt", required=True)
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--ignore-eos", action="store_true")
    p.add_argument("--timeout", type=float, default=7200)
    p.add_argument("--engine-label", default="")
    p.add_argument("--out", required=True)
    p = sp.add_parser("strata-ids")
    p.add_argument("--prompt", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--out", required=True)
    p = sp.add_parser("strata-dump")
    p.add_argument("--dump", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--vocab", type=int, default=129280)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--greedy-stdout")
    p.add_argument("--engine-label", default="strata-dsv41")
    p = sp.add_parser("strata-greedy")
    p.add_argument("--stdout", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--engine-label", default="strata-dsv41")
    p = sp.add_parser("gate")
    p.add_argument("ref")
    p.add_argument("cand")
    p.add_argument("--min-identical", type=int, default=64)
    p.add_argument("--top1", type=float, default=0.95)
    p.add_argument("--kl", type=float, default=0.05)
    p.add_argument("--min-positions", type=int, default=64)
    p.add_argument("--json")
    a = ap.parse_args()
    fn = {"llama-fetch": cmd_llama_fetch, "strata-ids": cmd_strata_ids, "strata-dump": cmd_strata_dump,
          "strata-greedy": cmd_strata_greedy, "gate": cmd_gate}[a.cmd]
    sys.exit(fn(a) or 0)


if __name__ == "__main__":
    main()
