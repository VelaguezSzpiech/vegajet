#!/usr/bin/env python3
"""Verify the calibration corpus: secrets/personal-path scrub, token/span/domain consistency, re-tokenization.

    $HOME/venvs/hfconvert/bin/python -I tools/verify_corpus.py

Exit status is non-zero if any check fails. The report is printed as JSON.
"""

from __future__ import annotations

import json
import os
import re
import sys

import numpy as np
from tokenizers import Tokenizer

WORK = "/srv/dev-bulk/builds/vj-ds41-1214/w7-calib-corpus"
TOKENIZER = "$MNT/e/models-test/deepseek-v4.1-flash-1214/tokenizer.json"
VOCAB = 129280

# Strings that would identify the workstation, its owner, its project tree or its storage layout.
FORBIDDEN = ["user", "<redacted>", "szpiech", "/home/", "$MNT/", "/srv/", "/srv/dev", "/etc/workstation",
             "vegajet", "vj-ds41", "w7-calib", "local-ai", "LocalAI", "venvs", "/opt/dev/", "ssh "]
SECRET_PATTERNS = {
    "aws_access_key": r"AKIA[0-9A-Z]{16}",
    "github_token": r"gh[pousr]_[A-Za-z0-9]{20,}",
    "openai_style_key": r"sk-[A-Za-z0-9_-]{20,}",
    "slack_token": r"xox[baprs]-[A-Za-z0-9-]{10,}",
    "private_key_block": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "bearer_token": r"(?i)bearer\s+[A-Za-z0-9._-]{20,}",
    "credential_assignment": r"(?i)(password|passwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token)\s*[:=]\s*['\"]?[A-Za-z0-9/_+.@-]{8,}",
    "email_address": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    "ipv4_address": r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
}
ALLOWED_EMAIL_DOMAINS = {"example.com"}


def scrub(text: str, conv_id: str, hits: list) -> None:
    low = text.lower()
    for bad in FORBIDDEN:
        if bad.lower() in low:
            hits.append({"id": conv_id, "check": "forbidden", "match": bad})
    for name, pat in SECRET_PATTERNS.items():
        for m in re.finditer(pat, text):
            s = m.group(0)
            if name == "email_address" and s.split("@")[-1].lower() in ALLOWED_EMAIL_DOMAINS:
                continue
            if name == "ipv4_address" and s in ("0.0.0.0", "127.0.0.1", "255.255.255.0"):
                continue
            hits.append({"id": conv_id, "check": name, "match": s[:60]})


def main() -> int:
    failures: list[str] = []
    rows = [json.loads(line) for line in open(os.path.join(WORK, "calib_ds41_5domain.jsonl"), encoding="utf-8")]
    tokens = np.load(os.path.join(WORK, "calib_tokens.npy"))
    dom = np.load(os.path.join(WORK, "calib_domains.npy"))
    if tokens.dtype != np.int32 or dom.dtype != np.uint8 or tokens.shape != dom.shape:
        failures.append("array dtype/shape mismatch")

    hits: list = []
    for r in rows:
        scrub(r["prompt"], r["id"], hits)
        scrub(json.dumps(r["messages"], ensure_ascii=False), r["id"], hits)
    if hits:
        failures.append(f"{len(hits)} secret/personal-path hit(s)")

    tok = Tokenizer.from_file(TOKENIZER)
    expected_total = sum(r["token_len"] for r in rows)
    if expected_total != tokens.size:
        failures.append("sum of token_len differs from token array size")
    cursor = 0
    mismatches = 0
    per_domain = {}
    for i, r in enumerate(rows):
        if r["token_start"] != cursor:
            failures.append(f"span gap at {r['id']}")
            break
        seg = tokens[cursor: cursor + r["token_len"]]
        if not (np.all(dom[cursor: cursor + r["token_len"]] == r["domain_id"])):
            failures.append(f"domain ids misaligned at {r['id']}")
            break
        cursor += r["token_len"]
        per_domain.setdefault(r["domain"], [0, 0])
        per_domain[r["domain"]][0] += 1
        per_domain[r["domain"]][1] += r["token_len"]
    # exact check: re-render each sampled conversation with the vendored encoding.py and re-tokenize it
    # (plain-str encode would lose the control-token boundaries, so tokenize_prompt is the reference path)
    sys.path.insert(0, os.path.join(WORK, "ref", "encoding_ds41_1214"))
    import encoding as E

    class Wrap:
        backend_tokenizer = tok

    exact_bad = []
    for r in rows[::7]:
        msgs = r["messages"]
        prompt = E.encode_messages(msgs, thinking_mode=r["thinking_mode"])
        ids = E.tokenize_prompt(prompt, Wrap())
        if ids != tokens[r["token_start"]: r["token_start"] + r["token_len"]].tolist():
            exact_bad.append(r["id"])
    if exact_bad:
        failures.append(f"re-tokenization differs for {exact_bad[:5]}")

    if tokens.max() >= VOCAB or tokens.min() < 0:
        failures.append("token id outside vocab")

    report = {
        "conversations": len(rows),
        "total_tokens": int(tokens.size),
        "unique_token_ids": int(np.unique(tokens).size),
        "vocab_coverage_pct": round(100.0 * np.unique(tokens).size / VOCAB, 3),
        "per_domain_conversations_and_tokens": {k: {"conversations": v[0], "tokens": v[1],
                                                    "token_share_pct": round(100.0 * v[1] / tokens.size, 1)}
                                                for k, v in per_domain.items()},
        "scrub_hits": hits[:20],
        "re_tokenization_checked": len(rows[::7]),
        "re_tokenization_mismatches": exact_bad,
        "failures": failures,
        "status": "PASS" if not failures else "FAIL",
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
