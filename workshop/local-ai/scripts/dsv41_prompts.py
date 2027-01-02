#!/usr/bin/env python3
"""dsv41_prompts.py (session 80346f) - fixed, tokenized DeepSeek-V4.1-Flash-1017 prompts for the engine tests.

    scripts/dsv41_prompts.py [--out run/dsv41-prompts-80346f] [--llama-tokenize ~/src/llama.cpp-ds41/build-cpu/bin/llama-tokenize]
    scripts/dsv41_prompts.py --decode OUT.stdout      # ids -> text (a smoke run's answer)

Writes, per prompt (c1, c4k, c64k):
  <name>.json   {"name", "ids", "n_tokens", "ids_sha256", "text_sha256", "template_sha256", "tokenizer_sha256",
                 "thinking_mode", "files", "target", "unique_lines_ratio", ...}
  <name>.ids    the ids comma-separated, for `strata-dsv41 --ids @<name>.ids`
  <name>.txt    the rendered chat text (what was tokenized)
and MANIFEST.json with every prompt's sha256 values.

Nothing is hand-rolled:
  * the chat template is the one the GGUF embeds (tokenizer.chat_template, read with gguf-py from shard 1 only; it
    must equal the repo's chat_template.jinja when that file is present), rendered with jinja2's sandbox the way
    transformers renders templates (trim_blocks, lstrip_blocks, raise_exception, tojson);
  * the ids come from DeepSeek's own tokenizer.json (HF `tokenizers`, revision recorded in run/dsv41-tokenizer-80346f);
  * the GGUF vocabulary is checked id-for-id against tokenizer.json;
  * optional second opinion: llama.cpp's llama-tokenize on a vocab-only GGUF made from shard 1 (no tensors, no
    other shard opened); any difference is a hard failure.

ids_sha256 = sha256 of the ids joined by "," (no spaces), the same string as <name>.ids.

The long prompts are real, unique source files (no file twice, no filler, the 4K and 64K file sets disjoint), each
under a "### File: <path>" header, then one coding question about them. They are sized to the largest prefix of
lines that keeps the whole templated prompt <= the target (defaults leave decode headroom inside 4096 / 65536).
Needs numpy + tokenizers: re-executes itself under ~/venvs/hfconvert/bin/python when they are missing.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import pathlib
import subprocess
import sys

VENV_PY = pathlib.Path.home() / "venvs/hfconvert/bin/python"
try:
    import numpy  # noqa: F401
    import tokenizers  # noqa: F401
except ImportError:
    if VENV_PY.exists() and pathlib.Path(sys.prefix) != VENV_PY.parent.parent:
        os.execv(str(VENV_PY), [str(VENV_PY), *sys.argv])
    raise

ROOT = pathlib.Path(__file__).resolve().parent.parent
HOME = pathlib.Path.home()
MODEL_DIR = pathlib.Path("$MNT/coding/models/dsv41-flash-1017-coder")
SHARD1 = MODEL_DIR / "IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf"
LLAMA_SRC = HOME / "src/llama.cpp-ds41"
sys.path.insert(0, str(LLAMA_SRC / "gguf-py"))
import gguf  # noqa: E402
from gguf.scripts.gguf_new_metadata import copy_with_new_metadata  # noqa: E402

C1_TASK = ("Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` that "
           "merges overlapping closed intervals and returns them sorted by start. Include type hints, a docstring and "
           "three assert-based tests at the end. Reply with the code only.")
LONG_TASK = ("Above are {n} source files from the llama.cpp repository. First list each file path with a one-line "
             "summary of what it does. Then choose the function in `{last}` that you consider most error-prone, "
             "explain one concrete bug or performance risk in it, and write a corrected version of that function.")

# disjoint, real source sets (sorted paths); generated template instances are excluded
SETS = {
    "c4k": ("src", (".cpp", ".h")),
    "c64k": ("ggml/src/ggml-cuda", (".cu", ".cuh")),
}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def ids_sha(ids: list[int]) -> str:
    return sha(",".join(map(str, ids)).encode())


def read_gguf_meta(path: pathlib.Path):
    ok = path.with_name(path.name + ".ok")
    if not ok.exists():
        sys.exit(f"REFUSED: {path} has no .ok marker (partial download?)")
    r = gguf.GGUFReader(str(path))
    if len(r.tensors) != 0:
        print(f"note: {path.name} holds {len(r.tensors)} tensors", file=sys.stderr)
    f = r.fields
    return r, {
        "arch": f["general.architecture"].contents(),
        "tokens": f["tokenizer.ggml.tokens"].contents(),
        "pre": f["tokenizer.ggml.pre"].contents(),
        "bos_id": f["tokenizer.ggml.bos_token_id"].contents(),
        "eos_id": f["tokenizer.ggml.eos_token_id"].contents(),
        "add_bos": f["tokenizer.ggml.add_bos_token"].contents() if "tokenizer.ggml.add_bos_token" in f else None,
        "template": f["tokenizer.chat_template"].contents(),
    }


def make_vocab_gguf(reader, out: pathlib.Path) -> pathlib.Path:
    """shard 1's metadata minus split.*, no tensors: llama.cpp opens it with vocab_only and never looks for shards 2-6"""
    if out.exists():
        return out
    arch = reader.fields["general.architecture"].contents()
    w = gguf.GGUFWriter(str(out), arch=arch, endianess=reader.endianess)
    drop = {"split.no", "split.count", "split.tensors.count"}
    copy_with_new_metadata(reader, w, {}, drop)
    return out


def render(template: str, messages: list[dict], meta: dict, thinking_mode: str) -> str:
    from jinja2.exceptions import TemplateError
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(msg):
        raise TemplateError(msg)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = lambda x, indent=None, ensure_ascii=False, separators=None, sort_keys=False: json.dumps(
        x, indent=indent, ensure_ascii=ensure_ascii, separators=separators, sort_keys=sort_keys)
    tok = meta["tokens"]
    return env.from_string(template).render(messages=messages, add_generation_prompt=True, thinking_mode=thinking_mode,
                                            bos_token=tok[meta["bos_id"]], eos_token=tok[meta["eos_id"]], tools=None)


class Tok:
    def __init__(self, tokdir: pathlib.Path, meta: dict):
        from tokenizers import Tokenizer
        self.path = tokdir / "tokenizer.json"
        self.t = Tokenizer.from_file(str(self.path))
        self.sha = sha(self.path.read_bytes())
        vocab = self.t.get_vocab(with_added_tokens=True)
        inv = {i: s for s, i in vocab.items()}
        gt = meta["tokens"]
        bad = [i for i in range(len(gt)) if inv.get(i) != gt[i]]
        # ids the GGUF pads beyond tokenizer.json (unused slots) are reported, not fatal; a real disagreement is
        real_bad = [i for i in bad if i in inv]
        print(f"vocab check: gguf {len(gt)} ids, tokenizer.json {len(inv)}; differing ids {len(bad)} "
              f"({len(real_bad)} where both define the id)", file=sys.stderr)
        if real_bad:
            sys.exit(f"FAIL: GGUF vocabulary disagrees with tokenizer.json at ids {real_bad[:10]}")

    def encode(self, text: str) -> list[int]:
        return self.t.encode(text, add_special_tokens=False).ids


def llama_tokenize(exe: pathlib.Path, vocab_gguf: pathlib.Path, text_path: pathlib.Path) -> list[int]:
    cmd = [str(exe), "-m", str(vocab_gguf), "-f", str(text_path), "--ids", "--no-escape", "--log-disable"]  # parse-special is the default
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"llama-tokenize exit {r.returncode}: {r.stderr[-800:]}")
    line = [l for l in r.stdout.splitlines() if l.startswith("[")][-1]
    return json.loads(line)


def source_blocks(root: pathlib.Path, sub: str, exts) -> list[tuple[str, str]]:
    out, seen = [], set()
    for p in sorted((root / sub).rglob("*")):
        if not p.is_file() or p.suffix not in exts or "template-instances" in p.parts:
            continue
        txt = p.read_text(encoding="utf-8", errors="strict")
        h = sha(txt.encode())
        if h in seen or not txt.strip():
            continue
        seen.add(h)
        out.append((str(p.relative_to(root)), txt))
    return out


def long_messages(blocks, n_last_lines: int | None):
    parts = []
    for k, (path, txt) in enumerate(blocks):
        if k == len(blocks) - 1 and n_last_lines is not None:
            txt = "".join(txt.splitlines(keepends=True)[:n_last_lines])
        lang = "cpp"
        parts.append(f"### File: {path}\n```{lang}\n{txt.rstrip()}\n```\n")
    body = "\n".join(parts) + "\n" + LONG_TASK.format(n=len(blocks), last=blocks[-1][0])
    return [{"role": "user", "content": body}]


def build_long(tok: Tok, meta, all_blocks, target: int, mode: str):
    # add whole files while the estimate fits, then binary-search the last file's line count (exact token counts)
    chosen, est = [], 600
    for b in all_blocks:
        n = len(tok.encode(b[1])) + 20
        chosen.append(b)
        est += n
        if est >= target:
            break
    else:
        sys.exit(f"FAIL: not enough source for {target} tokens")
    nlines = len(chosen[-1][1].splitlines())
    lo, hi, best = 0, nlines, None
    while lo <= hi:
        mid = (lo + hi) // 2
        text = render(meta["template"], long_messages(chosen, mid), meta, mode)
        n = len(tok.encode(text))
        if n <= target:
            best, lo = (mid, text), mid + 1
        else:
            hi = mid - 1
    if best is None or best[0] == 0:
        chosen = chosen[:-1]
        text = render(meta["template"], long_messages(chosen, None), meta, mode)
        return chosen, text
    if best[0] < nlines:
        last = chosen[-1]
        chosen[-1] = (last[0] + f" (first {best[0]} lines)", "".join(last[1].splitlines(keepends=True)[:best[0]]))
    return chosen, best[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", default=str(SHARD1), help="shard 1 (metadata only; must have .ok)")
    ap.add_argument("--hf-tokenizer", default=str(ROOT / "run/dsv41-tokenizer-80346f"),
                    help="dir with DeepSeek's tokenizer.json (deepseek-ai/DeepSeek-V4.1-Flash-1017, see SOURCE.txt)")
    ap.add_argument("--src-root", default=str(LLAMA_SRC), help="source tree the long prompts quote")
    ap.add_argument("--out", default=str(ROOT / "run/dsv41-prompts-80346f"))
    ap.add_argument("--thinking-mode", default="chat", choices=["chat", "thinking"])
    ap.add_argument("--target-4k", type=int, default=4096 - 128, help="max prompt tokens (headroom for 128 decoded)")
    ap.add_argument("--target-64k", type=int, default=65536 - 512, help="max prompt tokens (headroom for 512 decoded)")
    ap.add_argument("--only", default="c1,c4k,c64k")
    ap.add_argument("--llama-tokenize", default=str(LLAMA_SRC / "build-cpu/bin/llama-tokenize"),
                    help="cross-check with llama.cpp (skipped with a warning when the binary is absent)")
    ap.add_argument("--require-llama-check", action="store_true", help="fail if the llama.cpp cross-check cannot run")
    ap.add_argument("--decode", help="print the text of an ids file ('a,b,c,' as strata-dsv41 prints them, or [a, b]) and exit")
    a = ap.parse_args()

    if a.decode:
        from tokenizers import Tokenizer
        raw = pathlib.Path(a.decode).read_text()
        if a.decode.endswith(".json"):   # a dsv41_compare.py engine file (greedy) or a prompt file (ids)
            d = json.loads(raw)
            ids = d.get("greedy") or d.get("tokens") or d["ids"]
        else:
            raw = raw.replace("[", "").replace("]", "").replace(" ", "")
            ids = [int(x) for x in raw.replace("\n", ",").split(",") if x.strip().isdigit()]
        print(Tokenizer.from_file(str(pathlib.Path(a.hf_tokenizer) / "tokenizer.json")).decode(ids, skip_special_tokens=False))
        return

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    reader, meta = read_gguf_meta(pathlib.Path(a.gguf))
    if meta["arch"] != "deepseek41":
        sys.exit(f"FAIL: arch {meta['arch']}")
    jinja_file = MODEL_DIR / "chat_template.jinja"
    if jinja_file.exists() and jinja_file.read_text() != meta["template"]:
        sys.exit("FAIL: GGUF chat template differs from chat_template.jinja")
    tok = Tok(pathlib.Path(a.hf_tokenizer), meta)
    tsha = sha(meta["template"].encode())
    src = pathlib.Path(a.src_root)
    src_commit = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

    lt = pathlib.Path(a.llama_tokenize)
    vocab_gguf = None
    if lt.exists():
        vocab_gguf = make_vocab_gguf(reader, out / "vocab-only-deepseek41.gguf")
    elif a.require_llama_check:
        sys.exit(f"FAIL: {lt} missing and --require-llama-check given")
    else:
        print(f"WARNING: {lt} missing: llama.cpp tokenizer cross-check skipped (re-run when the build is done)", file=sys.stderr)

    manifest = {"created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "gguf": a.gguf,
                "template_sha256": tsha, "tokenizer_json_sha256": tok.sha, "src_root": str(src), "src_commit": src_commit,
                "thinking_mode": a.thinking_mode, "llama_tokenize_check": bool(vocab_gguf), "prompts": {}}
    used_paths: set[str] = set()
    for name in a.only.split(","):
        if name == "c1":
            files, text, target = [], render(meta["template"], [{"role": "user", "content": C1_TASK}], meta, a.thinking_mode), None
        else:
            sub, exts = SETS[name]
            target = a.target_4k if name == "c4k" else a.target_64k
            blocks = [b for b in source_blocks(src, sub, exts) if b[0] not in used_paths]
            chosen, text = build_long(tok, meta, blocks, target, a.thinking_mode)
            files = [c[0] for c in chosen]
            used_paths.update(f.split(" (first")[0] for f in files)
        ids = tok.encode(text)
        if ids[0] != meta["bos_id"]:
            sys.exit(f"FAIL: {name} does not start with BOS {meta['bos_id']} (got {ids[0]})")
        lines = [l for l in text.splitlines() if l.strip()]
        rec = {"name": name, "n_tokens": len(ids), "target": target, "ids_sha256": ids_sha(ids),
               "text_sha256": sha(text.encode()), "template_sha256": tsha, "tokenizer_sha256": tok.sha,
               "thinking_mode": a.thinking_mode, "files": files, "src_commit": src_commit,
               "unique_lines_ratio": round(len(set(lines)) / max(1, len(lines)), 4)}
        (out / f"{name}.txt").write_text(text, encoding="utf-8")
        (out / f"{name}.ids").write_text(",".join(map(str, ids)))
        if vocab_gguf is not None:
            lids = llama_tokenize(lt, vocab_gguf, out / f"{name}.txt")
            same = lids == ids
            first = next((i for i, (x, y) in enumerate(zip(ids, lids)) if x != y), None if same else min(len(ids), len(lids)))
            rec["llama_tokenize_match"] = same
            if not same:
                sys.exit(f"FAIL: {name}: llama.cpp tokenizer differs from tokenizer.json at position {first} "
                         f"({len(lids)} vs {len(ids)} tokens)")
        (out / f"{name}.json").write_text(json.dumps({**rec, "ids": ids}))
        manifest["prompts"][name] = rec
        print(f"{name}: {len(ids)} tokens, ids_sha256 {rec['ids_sha256'][:16]}, files {len(files)}, "
              f"unique-lines {rec['unique_lines_ratio']}, llama.cpp match {rec.get('llama_tokenize_match', 'skipped')}")
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    print(f"wrote {out}/MANIFEST.json")


if __name__ == "__main__":
    main()
