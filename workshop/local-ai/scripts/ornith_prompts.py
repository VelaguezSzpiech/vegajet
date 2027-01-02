#!/usr/bin/env python3
"""Calibrate nested corpus prefixes to exact token counts using the serving tokenizer.

    scripts/ornith_prompts.py [--url http://127.0.0.1:8101] [--corpus results/corpus-unique.txt]
                              [--targets 4096,32768,131072,262144]

Writes results/prompts/depth-<N>.txt for each target. The prefixes are NESTED (every
shorter prompt is a byte prefix of the longer one), so one engine process can reuse the
KV of a shallower request when depths are run ascending.

Calibration asks the server for the token count via /v1/messages/count_tokens and binary
searches the character length. If the endpoint is missing, it falls back to a measured
chars-per-token ratio and SAYS SO in the output - an uncalibrated prompt is labelled, never
presented as exact.
"""
import argparse, json, pathlib, sys, urllib.request

def count(url, text):
    req = urllib.request.Request(f"{url}/v1/messages/count_tokens",
                                 data=json.dumps({"model": "ornith",
                                                  "messages": [{"role": "user", "content": text}]}).encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=600))
    return int(r.get("input_tokens") or r.get("input_tokens_count") or r.get("count") or 0)

def calibrate(url, corpus, target):
    lo, hi = 1, len(corpus)
    if count(url, corpus) <= target:          # corpus smaller than the target
        return corpus, count(url, corpus), False
    best = (lo, None)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        n = count(url, corpus[:mid])
        if n <= target:
            best = (mid, n); lo = mid
        else:
            hi = mid - 1
    n = count(url, corpus[:best[0]])
    return corpus[:best[0]], n, True

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8101")
    ap.add_argument("--corpus", default="results/corpus-unique.txt")
    ap.add_argument("--targets", default="4096,32768,131072,262144")
    ap.add_argument("--outdir", default="results/prompts")
    a = ap.parse_args()
    corpus = pathlib.Path(a.corpus).read_text()
    out = pathlib.Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    targets = [int(x) for x in a.targets.split(",")]
    for t in targets:
        try:
            text, n, ok = calibrate(a.url, corpus, t)
            label = f"calibrated via count_tokens: {n} tokens"
        except Exception as e:
            ratio = 3.6                       # measured fallback, NOT exact
            chars = int(t * ratio)
            text, n, ok = corpus[:chars], None, False
            label = f"FALLBACK ratio {ratio} chars/token, {chars} chars, target {t} NOT verified ({type(e).__name__})"
            text = corpus[:min(chars, len(corpus))]
        (out / f"depth-{t}.txt").write_text(text)
        print(f"depth-{t}: {len(text)} chars | {label}")

if __name__ == "__main__":
    sys.exit(main())
