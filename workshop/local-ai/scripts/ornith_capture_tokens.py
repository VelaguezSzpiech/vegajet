#!/usr/bin/env python3
"""Convert saved q36 ``--tokens`` / ``--force`` captures into compare_tokens schema.

CPU-only postprocessor. It never invokes an engine. Input manifest format (paths
relative to the manifest):

{
  "schema": 1,
  "engine": {"name": "strata q36", "path": "/path/to/strata", "sha256": "..."},
  "model": {"name": "...", "shards": [{"path": "/model-00001.gguf",
             "sha256": "..."}, ...]},
  "tokenizer": {"name": "...", "path": "tokenizer metadata/vocab file",
                "sha256": "...", "eos_ids": [248046]},
  "samples": {"R2": {
    "prompt_ids": [1, 2, ...], "prompt_source": {"path": "prompt.txt",
      "sha256": "..."}, "eos_ids": [3],
    "generated": {"stdout": "R2.stdout", "stderr": "R2.stderr",
                  "command": ["strata", "--tokens", "...", "--n", "1024"],
                  "exit_code": 0},
    "forced": {"stdout": "R2-force.stdout", "stderr": "R2-force.stderr",
               "command": ["strata", "--tokens", "...", "--force", "..."],
               "exit_code": 0,
               "reference_ids": [1, 2, ...]}
  }}
}

For the q36 CLI, ``forced.reference_ids`` is the full trusted reference sequence;
the command's --force list must be that sequence without its final token. The q36
CLI returns ``forced.size()+1`` predictions, one per reference ID. If the first
verified EOS ID appears in fixed-count generation, emitted IDs are clipped through
that EOS; the unmodified raw list is retained. If no verified EOS occurs, the
fixed-count request is recorded as ``finish_reason=length``. No text-based stop
reason is inferred. See tests/test_ornith_capture_tokens.py.
"""
import argparse
import hashlib
import json
import pathlib
import re
import sys


SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def parse_ids(path):
    text = pathlib.Path(path).read_text(errors="strict")
    lines = [line.strip() for line in text.splitlines() if line.strip().startswith("gen:")]
    if len(lines) != 1:
        raise ValueError(f"{path}: expected exactly one 'gen:' line, found {len(lines)}")
    payload = lines[0][len("gen:"):].strip()
    if not payload:
        raise ValueError(f"{path}: empty generated IDs")
    try:
        ids = [int(x) for x in payload.split()]
    except ValueError as exc:
        raise ValueError(f"{path}: malformed generated token IDs") from exc
    if any(x < 0 for x in ids):
        raise ValueError(f"{path}: negative generated token ID")
    return ids


def identity(obj, label):
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not obj["name"].strip():
        raise ValueError(f"manifest: missing {label} name")
    digest = obj.get("sha256")
    if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest):
        raise ValueError(f"manifest: {label}.sha256 must be a 64-character lowercase SHA-256")


def resolve(base, path):
    p = pathlib.Path(path)
    return p if p.is_absolute() else base / p


def capture_file(base, raw, sample, kind):
    if not isinstance(raw, dict):
        raise ValueError(f"{sample}: missing {kind} capture")
    command = raw.get("command")
    if not isinstance(command, list) or not command or not all(isinstance(x, str) for x in command):
        raise ValueError(f"{sample}: {kind}.command must be the exact argv list")
    if raw.get("exit_code") != 0:
        raise ValueError(f"{sample}: {kind}.exit_code must be 0")
    combined = raw.get("combined_log")
    if isinstance(combined, str) and combined:
        path = resolve(base, combined)
        if not path.is_file():
            raise ValueError(f"{sample}: {kind}.combined_log missing: {path}")
        digest = sha256(path)
        return parse_ids(path), {
            "command": command, "exit_code": 0, "streams_merged": True,
            "combined_log": str(path.resolve()), "sha256": digest,
        }
    paths = {}
    hashes = {}
    for stream in ("stdout", "stderr"):
        value = raw.get(stream)
        if not isinstance(value, str) or not value:
            raise ValueError(f"{sample}: {kind}.{stream} path is required")
        path = resolve(base, value)
        if not path.is_file():
            raise ValueError(f"{sample}: {kind}.{stream} capture missing: {path}")
        paths[stream] = str(path.resolve())
        hashes[stream] = sha256(path)
    gen = parse_ids(paths["stdout"])
    return gen, {"command": command, "exit_code": 0, "paths": paths, "sha256": hashes}


def int_ids(value, label, allow_empty=False):
    if not isinstance(value, list) or (not allow_empty and not value):
        raise ValueError(f"{label}: expected {'possibly empty ' if allow_empty else 'non-empty '}integer list")
    if any(type(x) is not int or x < 0 for x in value):
        raise ValueError(f"{label}: IDs must be non-negative integers")
    return value


def option(command, name, label):
    try:
        i = command.index(name)
    except ValueError as exc:
        raise ValueError(f"{label}: exact command is missing {name}") from exc
    if i + 1 >= len(command):
        raise ValueError(f"{label}: {name} has no value")
    return command[i + 1]


def check_command_ids(command, option_name, expected, label):
    try:
        actual = [int(x) for x in option(command, option_name, label).split(",") if x]
    except ValueError as exc:
        raise ValueError(f"{label}: malformed {option_name} ID list") from exc
    if actual != expected:
        raise ValueError(f"{label}: {option_name} IDs differ from manifest IDs")


def convert(manifest_path):
    mpath = pathlib.Path(manifest_path).resolve()
    base = mpath.parent
    m = json.loads(mpath.read_text())
    if not isinstance(m, dict) or m.get("schema") != 1 or not isinstance(m.get("samples"), dict) or not m["samples"]:
        raise ValueError("manifest must have schema 1 and a non-empty samples object")
    engine = m.get("engine")
    identity(engine, "engine")
    engine_path = engine.get("path")
    if not isinstance(engine_path, str) or not resolve(base, engine_path).is_file():
        raise ValueError("manifest: engine.path must name an existing binary")
    engine_file = resolve(base, engine_path)
    if sha256(engine_file) != engine["sha256"]:
        raise ValueError("manifest: engine sha256 does not match engine.path")
    model = m.get("model")
    if not isinstance(model, dict) or not isinstance(model.get("name"), str) or not model["name"]:
        raise ValueError("manifest: model.name is required")
    shards = model.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError("manifest: model.shards must identify every shard")
    model_provenance = []
    for shard in shards:
        if not isinstance(shard, dict) or not isinstance(shard.get("path"), str):
            raise ValueError("manifest: each model shard needs path and sha256")
        p = resolve(base, shard["path"])
        if not p.is_file() or not pathlib.Path(str(p) + ".ok").is_file():
            raise ValueError(f"manifest: model shard or verified .ok marker missing: {p}")
        digest = shard.get("sha256")
        if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest):
            raise ValueError("manifest: each model shard sha256 must be 64 lowercase hex chars")
        source = shard.get("sha256_source")
        if source is not None:
            source_path = resolve(base, source)
            if not source_path.is_file():
                raise ValueError(f"manifest: model hash source missing: {source_path}")
            found = False
            for line in source_path.read_text().splitlines():
                fields = line.strip().split(maxsplit=1)
                if len(fields) == 2 and fields[0] == digest and pathlib.Path(fields[1]).resolve() == p.resolve():
                    found = True
                    break
            if not found:
                raise ValueError(f"manifest: no matching preverified hash/path in {source_path}")
            hash_provenance = {"mode": "preverified-source-file", "path": str(source_path.resolve()),
                               "sha256": sha256(source_path), "model_bytes_rehashed": False}
        else:
            if sha256(p) != digest:
                raise ValueError(f"manifest: model shard sha256 does not match {p}")
            hash_provenance = {"mode": "computed-now", "model_bytes_rehashed": True}
        model_provenance.append({"path": str(p.resolve()), "size_bytes": p.stat().st_size,
                                 "mtime_ns": p.stat().st_mtime_ns, "sha256": digest,
                                 "sha256_provenance": hash_provenance,
                                 "ok_marker": str(pathlib.Path(str(p) + ".ok"))})
    tokenizer = m.get("tokenizer")
    identity(tokenizer, "tokenizer")
    tokenizer_path = tokenizer.get("path")
    if not isinstance(tokenizer_path, str) or not resolve(base, tokenizer_path).is_file():
        raise ValueError("manifest: tokenizer.path must name its tokenizer/vocabulary evidence file")
    tokenizer_file = resolve(base, tokenizer_path)
    if sha256(tokenizer_file) != tokenizer["sha256"]:
        raise ValueError("manifest: tokenizer sha256 does not match tokenizer.path")
    try:
        tokenizer_metadata = json.loads(tokenizer_file.read_text())
        specials = tokenizer_metadata["special_ids"]
        tokenizer_eos = [specials[k] for k in sorted(specials) if "eos_token_id" in k or "eog_token_id" in k]
        tokenizer_eos = sorted(set(int(x) for x in tokenizer_eos))
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("tokenizer metadata must be JSON with special_ids EOS/EOG entries") from exc
    declared_eos = int_ids(tokenizer.get("eos_ids"), "tokenizer.eos_ids")
    if sorted(set(declared_eos)) != tokenizer_eos:
        raise ValueError(f"manifest tokenizer.eos_ids {declared_eos} do not match tokenizer metadata {tokenizer_eos}")
    samples_out = {}
    for name, spec in m["samples"].items():
        if not isinstance(name, str) or not name or not isinstance(spec, dict):
            raise ValueError("manifest: sample names and records must be non-empty/object")
        prompt_ids = int_ids(spec.get("prompt_ids"), f"{name}.prompt_ids")
        prompt_source = spec.get("prompt_source")
        if not isinstance(prompt_source, dict) or not isinstance(prompt_source.get("path"), str):
            raise ValueError(f"{name}: prompt_source needs path and sha256")
        prompt_path = resolve(base, prompt_source["path"])
        prompt_hash = prompt_source.get("sha256")
        if not prompt_path.is_file() or not isinstance(prompt_hash, str) or not SHA256_RE.fullmatch(prompt_hash):
            raise ValueError(f"{name}: prompt_source path or SHA-256 is invalid")
        if sha256(prompt_path) != prompt_hash:
            raise ValueError(f"{name}: prompt_source SHA-256 mismatch")
        eos_ids = int_ids(spec.get("eos_ids"), f"{name}.eos_ids")
        if sorted(set(eos_ids)) != tokenizer_eos:
            raise ValueError(f"{name}: eos_ids differ from the verified tokenizer EOS/EOG list {tokenizer_eos}")
        eos_verified_against = spec.get("eos_verified_against_model_sha256")
        if not isinstance(eos_verified_against, str) or not SHA256_RE.fullmatch(eos_verified_against):
            raise ValueError(f"{name}: EOS list needs eos_verified_against_model_sha256")
        if eos_verified_against not in {shard["sha256"] for shard in shards}:
            raise ValueError(f"{name}: EOS evidence must identify one exact model shard")
        raw_gen, gen_prov = capture_file(base, spec.get("generated"), name, "generated")
        check_command_ids(gen_prov["command"], "--tokens", prompt_ids, f"{name}.generated")
        try:
            requested_n = int(option(gen_prov["command"], "--n", f"{name}.generated"))
        except ValueError as exc:
            raise ValueError(f"{name}: generated command must specify --n") from exc
        if requested_n != len(raw_gen):
            raise ValueError(f"{name}: generated --n {requested_n} does not match captured ID count {len(raw_gen)}")
        hit = next((i for i, token in enumerate(raw_gen) if token in set(eos_ids)), None)
        if hit is None:
            emitted = raw_gen
            finish = "length"
            stop_evidence = "requested generation count reached without a verified EOS ID"
        else:
            emitted = raw_gen[:hit + 1]
            finish = "stop"
            stop_evidence = f"first configured EOS ID {raw_gen[hit]} at generated index {hit}; clipped after EOS"
        sample_out = {
            "token_ids": emitted,
            "finish_reason": finish,
            "capture": {
                "prompt_ids": prompt_ids,
                "prompt_ids_sha256": hashlib.sha256(json.dumps(prompt_ids, separators=(",", ":")).encode()).hexdigest(),
                "prompt_source": {"path": str(prompt_path.resolve()), "sha256": prompt_hash},
                "eos_ids": eos_ids,
                "raw_generated_token_ids": raw_gen,
                "termination_evidence": stop_evidence,
                "generated": gen_prov,
            },
        }
        forced = spec.get("forced")
        if forced is not None:
            raw_tf, tf_prov = capture_file(base, forced, name, "forced")
            ref_ids = int_ids(forced.get("reference_ids"), f"{name}.forced.reference_ids")
            check_command_ids(tf_prov["command"], "--tokens", prompt_ids, f"{name}.forced")
            check_command_ids(tf_prov["command"], "--force", ref_ids[:-1], f"{name}.forced")
            if len(raw_tf) != len(ref_ids):
                raise ValueError(f"{name}: q36 --force emitted {len(raw_tf)} predictions, expected {len(ref_ids)} (forced.size()+1 alignment)")
            # This records predictions only. Cross-engine comparator will establish equality with its trusted ref bundle.
            sample_out["teacher_forced_top1_ids"] = raw_tf
            sample_out["capture"]["forced_reference_ids"] = ref_ids
            sample_out["capture"]["forced_reference_ids_sha256"] = hashlib.sha256(json.dumps(ref_ids, separators=(",", ":")).encode()).hexdigest()
            sample_out["capture"]["forced"] = tf_prov
        samples_out[name] = sample_out
    return {
        "schema": 1,
        "engine": {"name": engine["name"], "path": str(engine_file.resolve()), "sha256": engine["sha256"]},
        "model": {"name": model["name"], "shards": model_provenance},
        "tokenizer": {"name": tokenizer["name"], "path": str(tokenizer_file.resolve()), "sha256": tokenizer["sha256"]},
        "source_manifest": str(mpath),
        "source_manifest_sha256": sha256(mpath),
        "samples": samples_out,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", help="capture manifest JSON")
    ap.add_argument("--out", required=True, help="output tokens.json path")
    args = ap.parse_args(argv)
    try:
        result = convert(args.manifest)
        pathlib.Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    print(f"WROTE {args.out} ({len(result['samples'])} samples)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
