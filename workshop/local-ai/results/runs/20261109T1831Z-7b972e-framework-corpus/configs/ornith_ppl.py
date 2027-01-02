#!/usr/bin/env python3
"""Prepare and score native q36 next-token perplexity evidence (CPU postprocessing only).

The GPU command is emitted as argv and is never executed here. For N corpus IDs,
run q36 with the first ID as ``--tokens`` and IDs ``[1:-1]`` as ``--force``.
q36 emits N-1 float32 vocab-logit rows, which predict corpus IDs ``[1:]``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - environment-specific diagnostic
    np = None
    _NUMPY_ERROR = exc
else:
    _NUMPY_ERROR = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ornith_correctness_io import load_tokenizer  # noqa: E402

PROTOCOL = "q36-native-ppl-v1"
CORPUS_TOKENS = 2048
SCORING_CONTEXT = 2048


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def ids_sha256(ids: list[int]) -> str:
    h = hashlib.sha256()
    for token in ids:
        h.update(struct.pack("<I", token))
    return h.hexdigest()


def tokenizer_file_id(tokenizer_dir: Path) -> tuple[str, int]:
    cfg_path = tokenizer_dir / "tokenizer.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    vocab_size = cfg.get("vocab_size")
    if type(vocab_size) is not int or vocab_size <= 0:
        raise ValueError("tokenizer metadata requires a positive integer vocab_size")
    files = {p.name: sha256_file(p) for p in sorted(tokenizer_dir.iterdir()) if p.is_file()}
    if not files:
        raise ValueError("tokenizer directory has no files")
    return canonical_sha256(files), vocab_size


def prepare_spec(
    *, source_text: Path, strata_source: Path, tokenizer_dir: Path,
    out_path: Path, tokens: int = CORPUS_TOKENS, context: int = SCORING_CONTEXT,
) -> dict[str, Any]:
    if tokens < 2 or context < tokens:
        raise ValueError("tokens must be >= 2 and context must cover the token sequence")
    tok, _, cfg, _ = load_tokenizer(strata_source, tokenizer_dir)
    raw = source_text.read_bytes()
    text = raw.decode("utf-8", errors="strict")
    all_ids = tok.encode(text, parse_special=False)
    if len(all_ids) < tokens:
        raise ValueError(f"source yields only {len(all_ids)} tokens; need {tokens}")
    chosen = [int(x) for x in all_ids[:tokens]]
    vocab_size = cfg.get("vocab_size")
    if type(vocab_size) is not int or vocab_size <= 1:
        raise ValueError("tokenizer metadata has invalid vocab_size")
    if any(x < 0 or x >= vocab_size for x in chosen):
        raise ValueError("tokenizer emitted an ID outside its declared vocabulary")
    tokenizer_sha, verified_vocab = tokenizer_file_id(tokenizer_dir)
    if verified_vocab != vocab_size:
        raise ValueError("tokenizer metadata changed while preparing the corpus")
    source_impl = strata_source / "tools" / "strata_tokenizer.py"
    protocol = {
        "name": PROTOCOL,
        "scoring": "mean next-token negative log likelihood over ids[1:] using float32 q36 logits",
        "target_alignment": "prompt=[ids[0]], force=ids[1:-1], logits rows predict ids[1:]",
        "scored_tokens": tokens - 1,
        "corpus_tokens": tokens,
        "context_tokens": context,
        "vocab_size": vocab_size,
        "logits_dtype": "little-endian float32",
        "logsumexp_dtype": "float64 stable max-subtracted",
        "tokenizer_sha256": tokenizer_sha,
        "tokenizer_implementation_sha256": sha256_file(source_impl),
    }
    protocol["sha256"] = canonical_sha256(protocol)
    spec = {
        "schema": 1,
        "protocol": protocol,
        "corpus": {
            "source_name": source_text.name,
            "source_sha256": hashlib.sha256(raw).hexdigest(),
            "token_ids_sha256": ids_sha256(chosen),
            "tokenizer_sha256": tokenizer_sha,
            "token_count": len(chosen),
            "token_ids": chosen,
        },
        "q36": {
            "prompt_ids": [chosen[0]],
            "forced_reference_ids": chosen[1:-1],
            "target_ids": chosen[1:],
            "n_logits_rows": len(chosen) - 1,
            "expected_vocab_size": vocab_size,
            "context": context,
            "mtp_drafts": 0,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    return spec


def q36_argv(spec: dict[str, Any], *, engine: str, model: str, logits_path: str) -> list[str]:
    """Build the direct q36 argv. Caller must wrap it with the recorded runtime/container."""
    q = spec["q36"]
    return [
        engine, "--model", model,
        "--ctx", str(q["context"]),
        "--mtp", "0",
        "--tokens", str(q["prompt_ids"][0]),
        "--force", ",".join(map(str, q["forced_reference_ids"])),
        "--dump-full-logits", logits_path,
    ]


def _validate_spec(spec: dict[str, Any]) -> tuple[list[int], int, int, str]:
    if not isinstance(spec, dict) or spec.get("schema") != 1:
        raise ValueError("spec must use schema 1")
    corpus, protocol, q = spec.get("corpus"), spec.get("protocol"), spec.get("q36")
    if not all(isinstance(x, dict) for x in (corpus, protocol, q)):
        raise ValueError("spec requires corpus, protocol and q36 objects")
    ids = corpus.get("token_ids")
    if not isinstance(ids, list) or len(ids) < 2 or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("corpus token_ids must be a non-empty non-negative integer sequence")
    vocab = protocol.get("vocab_size")
    if type(vocab) is not int or vocab <= 1 or any(i >= vocab for i in ids):
        raise ValueError("token IDs do not fit declared vocabulary")
    if q.get("prompt_ids") != ids[:1] or q.get("forced_reference_ids") != ids[1:-1] or q.get("target_ids") != ids[1:]:
        raise ValueError("q36 forced/target alignment differs from corpus token IDs")
    if q.get("n_logits_rows") != len(ids) - 1 or protocol.get("scored_tokens") != len(ids) - 1:
        raise ValueError("logit-row count does not match next-token targets")
    if protocol.get("name") != PROTOCOL or protocol.get("logits_dtype") != "little-endian float32":
        raise ValueError("unsupported q36 PPL scoring protocol")
    if corpus.get("token_ids_sha256") != ids_sha256(ids):
        raise ValueError("corpus token ID digest mismatch")
    proto_hash = protocol.get("sha256")
    proto_copy = dict(protocol)
    proto_copy.pop("sha256", None)
    if proto_hash != canonical_sha256(proto_copy):
        raise ValueError("scoring protocol digest mismatch")
    return ids, len(ids) - 1, vocab, protocol["sha256"]


def score_logits(logits_path: Path, spec: dict[str, Any]) -> dict[str, Any]:
    """Score q36 float32 logits in bounded memory; no top-1 proxy is accepted."""
    if np is None:
        raise RuntimeError(f"NumPy is required for efficient PPL scoring: {_NUMPY_ERROR}")
    ids, rows, vocab, protocol_sha = _validate_spec(spec)
    expected_bytes = rows * vocab * 4
    if logits_path.stat().st_size != expected_bytes:
        raise ValueError(f"logits byte length {logits_path.stat().st_size} != expected {expected_bytes}")
    logit_hash = hashlib.sha256()
    nll_sum = 0.0
    with logits_path.open("rb") as stream:
        for row_index, target in enumerate(ids[1:]):
            raw = stream.read(vocab * 4)
            if len(raw) != vocab * 4:
                raise ValueError(f"short logits row {row_index}")
            logit_hash.update(raw)
            row = np.frombuffer(raw, dtype="<f4")
            if not bool(np.isfinite(row).all()):
                raise ValueError(f"non-finite logit in row {row_index}")
            row64 = row.astype(np.float64)
            maximum = float(row64.max())
            log_z = maximum + math.log(float(np.exp(row64 - maximum).sum(dtype=np.float64)))
            nll = log_z - float(row64[target])
            if not math.isfinite(nll) or nll < -1e-8:
                raise ValueError(f"invalid next-token NLL at row {row_index}: {nll}")
            nll_sum += max(nll, 0.0)
        if stream.read(1):
            raise ValueError("trailing bytes after expected logits rows")
    mean_nll = nll_sum / rows
    ppl = math.exp(mean_nll)
    if not math.isfinite(ppl) or ppl <= 0:
        raise ValueError("computed PPL is not finite and positive")
    return {
        "schema": 1,
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha,
        "corpus_sha256": spec["corpus"]["source_sha256"],
        "token_ids_sha256": spec["corpus"]["token_ids_sha256"],
        "tokenizer_sha256": spec["corpus"]["tokenizer_sha256"],
        "corpus_tokens": len(ids),
        "scored_tokens": rows,
        "vocab_size": vocab,
        "mean_nll_nats": mean_nll,
        "ppl": ppl,
        "logits_sha256": logit_hash.hexdigest(),
        "logits_bytes": expected_bytes,
        "score_kind": "native_q36_full_logits_next_token_nll",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--text", type=Path, required=True)
    prep.add_argument("--strata-source", type=Path, required=True)
    prep.add_argument("--tokenizer", type=Path, required=True)
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--tokens", type=int, default=CORPUS_TOKENS)
    prep.add_argument("--context", type=int, default=SCORING_CONTEXT)
    show = sub.add_parser("argv", help="print the exact q36 argv for a prepared spec; do not run it")
    show.add_argument("--spec", type=Path, required=True)
    show.add_argument("--engine", required=True)
    show.add_argument("--model", required=True)
    show.add_argument("--logits", required=True)
    score = sub.add_parser("score")
    score.add_argument("--spec", type=Path, required=True)
    score.add_argument("--logits", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        if args.mode == "prepare":
            spec = prepare_spec(source_text=args.text, strata_source=args.strata_source,
                                tokenizer_dir=args.tokenizer, out_path=args.out,
                                tokens=args.tokens, context=args.context)
            print(json.dumps({"tokens": spec["corpus"]["token_count"],
                              "token_ids_sha256": spec["corpus"]["token_ids_sha256"],
                              "protocol_sha256": spec["protocol"]["sha256"]}))
        elif args.mode == "argv":
            spec = json.loads(args.spec.read_text(encoding="utf-8"))
            print(json.dumps(q36_argv(spec, engine=args.engine, model=args.model, logits_path=args.logits)))
        else:
            spec = json.loads(args.spec.read_text(encoding="utf-8"))
            result = score_logits(args.logits, spec)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"ppl": result["ppl"], "scored_tokens": result["scored_tokens"],
                              "logits_sha256": result["logits_sha256"]}))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError, RuntimeError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
