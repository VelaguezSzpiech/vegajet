#!/usr/bin/env python3
"""Prepare exact short Ornith prompts and decode saved q36 ``gen:`` logs; CPU-only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_tokenizer(source: Path, tokenizer_dir: Path):
    sys.path[:0] = [str(source), str(source / "tools")]
    import strata_tokenizer as ST
    cfg = json.loads((tokenizer_dir / "tokenizer.json").read_text())
    vocab = json.loads((tokenizer_dir / "vocab.json").read_text())
    tokens = [None] * len(vocab)
    for token, idx in vocab.items():
        tokens[idx] = token
    tok = ST.Tokenizer(tokens, (tokenizer_dir / "merges.txt").read_text().splitlines(),
                       json.loads((tokenizer_dir / "token_type.json").read_text()),
                       cfg["pre"], cfg.get("special_ids"))
    from serve.frontend import ChatTemplate
    template = ChatTemplate(tokenizer_dir / "chat_template.jinja")
    eos = sorted({int(v) for k, v in cfg.get("special_ids", {}).items()
                  if "eos_token_id" in k or "eog_token_id" in k})
    if not eos:
        raise ValueError("tokenizer metadata has no EOS/EOG token ID")
    return tok, template, cfg, eos


def prepare(source: Path, tokenizer_dir: Path, inputs: list[Path], outdir: Path):
    tok, template, cfg, eos = load_tokenizer(source, tokenizer_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    kwargs = {"enable_thinking": False}
    records = {}
    for path in inputs:
        content = path.read_text(encoding="utf-8")
        rendered = template.render([{"role": "user", "content": content}], tools=None,
                                   add_generation_prompt=True, **kwargs)
        ids = tok.encode(rendered, parse_special=True)
        roundtrip = tok.decode(ids)
        if roundtrip != rendered:
            raise ValueError(f"tokenizer round-trip failed for {path}")
        name = path.stem
        if name in records:
            raise ValueError(f"duplicate prompt name {name}")
        (outdir / f"{name}.prompt.txt").write_text(content, encoding="utf-8")
        (outdir / f"{name}.rendered.txt").write_text(rendered, encoding="utf-8")
        (outdir / f"{name}.ids.json").write_text(json.dumps(ids) + "\n")
        (outdir / f"{name}.ids.csv").write_text(",".join(map(str, ids)) + "\n")
        records[name] = {
            "prompt_source": str(path.resolve()), "prompt_source_sha256": sha(path),
            "prompt_sha256": sha(outdir / f"{name}.prompt.txt"),
            "rendered_sha256": sha(outdir / f"{name}.rendered.txt"),
            "token_ids_sha256": sha(outdir / f"{name}.ids.json"),
            "token_count": len(ids), "prompt_ids": ids,
            "eos_ids": eos, "roundtrip": True,
        }
        if name == "correct-1":
            records[name]["acceptance"] = {
                "language": "Python",
                "no_imports": True,
                "defines": "fib_memo(n)",
                "memo": "explicit dict; iterative and non-recursive",
                "must_call_n": 90,
                "expected_fibonacci_90": 2880067194370816120,
            }
        elif name == "correct-2":
            records[name]["acceptance"] = {
                "up_probability": "0.8", "down_probability": "0.2",
                "exactly_two_up_term": "3 * 0.8^2 * 0.2 = 0.384",
                "three_up_term": "0.8^3 = 0.512",
                "availability_fraction": "112/125",
                "availability_percentage": "89.6000%",
            }
        elif name == "correct-3":
            records[name]["acceptance"] = {
                "expected_entries_sorted_by_name": [
                    {"name": "STRATA_EXPERT_SLOTS", "type": "integer", "value": 22},
                    {"name": "STRATA_KV_TYPE", "type": "string", "value": "int8"},
                    {"name": "STRATA_MAX_CTX", "type": "integer", "value": 32768},
                    {"name": "STRATA_MMAP_EXPERTS", "type": "boolean", "value": False},
                ],
                "exclude_non_configuration_details": ["gfx906-rocblas-5.2.0.txt", "2048 MiB cache"],
                "format_note": "Prompt asks for one JSON object with name/type/value; clarify whether the intended collection is an array of records.",
            }
    metadata = {
        "schema": 1,
        "task": "short semantic correctness prompts for q36 Ornith probe",
        "tokenizer_source": str(tokenizer_dir.resolve()),
        "tokenizer_config": cfg,
        "tokenizer_files_sha256": {p.name: sha(p) for p in sorted(tokenizer_dir.iterdir()) if p.is_file()},
        "tokenizer_implementation": {
            "strata_tokenizer.py": {"path": str((source / "tools/strata_tokenizer.py").resolve()),
                                    "sha256": sha(source / "tools/strata_tokenizer.py")},
            "chat_template_frontend.py": {"path": str((source / "serve/frontend.py").resolve()),
                                          "sha256": sha(source / "serve/frontend.py")},
        },
        "chat_template_kwargs": kwargs,
        "add_generation_prompt": True,
        "generation": {"greedy": True, "mtp": 0, "max_tokens": 512},
        "samples": records,
        "note": "Exact rendered chat-template IDs; independently verify engine prompt token count from its stdout before interpreting output.",
    }
    (outdir / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def parse_gen(path: Path):
    text = path.read_text(encoding="utf-8")
    matches = [line.strip()[4:].strip() for line in text.splitlines() if line.strip().startswith("gen:")]
    if len(matches) != 1 or not matches[0]:
        raise ValueError(f"{path}: expected exactly one non-empty gen: line")
    try:
        ids = [int(item) for item in matches[0].split()]
    except ValueError as exc:
        raise ValueError(f"{path}: malformed token IDs") from exc
    if any(token < 0 for token in ids):
        raise ValueError(f"{path}: negative token ID")
    return ids


def decode_ids(tok, raw_ids, eos_ids):
    eos_at = next((i for i, token in enumerate(raw_ids) if token in eos_ids), None)
    text_ids = raw_ids if eos_at is None else raw_ids[:eos_at]
    return {
        "text": tok.decode(text_ids),
        "raw_generated_token_ids": raw_ids,
        "decoded_token_ids_excluding_eos": text_ids,
        "eos_index": eos_at,
        "finish_reason": "stop" if eos_at is not None else "length",
    }


def decode(source: Path, tokenizer_dir: Path, log: Path, out_prefix: Path):
    tok, _, _, eos_ids = load_tokenizer(source, tokenizer_dir)
    raw_ids = parse_gen(log)
    decoded = decode_ids(tok, raw_ids, eos_ids)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    txt_path = out_prefix.with_suffix(".txt")
    json_path = out_prefix.with_suffix(".json")
    txt_path.write_text(decoded["text"], encoding="utf-8")
    result = {
        "schema": 1,
        "log_path": str(log.resolve()), "log_sha256": sha(log),
        "tokenizer_source": str(tokenizer_dir.resolve()),
        "tokenizer_files_sha256": {p.name: sha(p) for p in sorted(tokenizer_dir.iterdir()) if p.is_file()},
        "eos_ids": eos_ids,
        "raw_generated_token_ids": decoded["raw_generated_token_ids"],
        "decoded_token_ids_excluding_eos": decoded["decoded_token_ids_excluding_eos"],
        "eos_index": decoded["eos_index"],
        "finish_reason": decoded["finish_reason"],
        "decoded_text_path": str(txt_path.resolve()), "decoded_text_sha256": sha(txt_path),
    }
    json_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--source", type=Path, required=True, help="Strata source tree containing tools/strata_tokenizer.py and serve/frontend.py")
    prep.add_argument("--tokenizer", type=Path, required=True, help="exported tokenizer directory")
    prep.add_argument("--outdir", type=Path, default=Path("run/ornith-correctness/prompts"))
    prep.add_argument("inputs", nargs="+", type=Path)
    dec = sub.add_parser("decode")
    dec.add_argument("--source", type=Path, required=True)
    dec.add_argument("--tokenizer", type=Path, required=True)
    dec.add_argument("--log", type=Path, required=True, help="saved stdout containing q36 gen: IDs")
    dec.add_argument("--out-prefix", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        if args.mode == "prepare":
            result = prepare(args.source, args.tokenizer, args.inputs, args.outdir)
            print(json.dumps({name: sample["token_count"] for name, sample in result["samples"].items()}))
        else:
            result = decode(args.source, args.tokenizer, args.log, args.out_prefix)
            print(json.dumps({"finish_reason": result["finish_reason"], "generated_ids": len(result["raw_generated_token_ids"]),
                              "decoded": result["decoded_text_path"]}))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
