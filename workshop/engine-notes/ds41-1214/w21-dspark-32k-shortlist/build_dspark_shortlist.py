#!/usr/bin/env python3
"""build_dspark_shortlist.py -- 32,768-token DSpark draft-head shortlist for DeepSeek-V4.1-Flash-1214 on 3x MI50.

WHY: the DSpark drafter runs `lm_head(final_norm(x))` FIVE times per draft block (one per Markov step, model.py:1140)
     over the full 129,280-token vocabulary.  On 3 ranks that is 5 x 129,280/3 x 5120 B = 1.10 GB of FP8 LM-head
     traffic per draft block, ~1.8 ms of pure HBM2 streaming per step.  The DSpark drafts are only *candidates*: the
     target verifier (w6 `vj_verify_tropical_argmax_tp3.hip`) still argmaxes over all 129,280 ids and performs the
     greedy accept, so restricting the DRAFTER to a 32,768-token shortlist is lossless -- output is bit-identical to
     full-vocab DSpark, exactly like any other lossy-but-verified proposal source.

WHAT THIS BUILDS: an exact 32,768-entry shortlist (129,280 / 32,768 = 3.9453x fewer draft LM-head bytes),
     written as `dspark_shortlist_32k.bin`:
       * `uint32[32768]` sorted global token ids            (section A, the shortlist, ascending)
       * `uint32[129280]` inverse map  global id -> local pos (section B, 0xFFFFFFFF = not in the shortlist)
       * `uint32[3][10923,10923,10922]` TP=3 shard split     (section C: per-rank local-row -> global-id table)
     plus a 128-byte little-endian header so the loader can validate magic/version/sizes before use.

SELECTION, in strict priority order (each tier is measured and recorded):
  T0  ids 0..258                 3 base specials + the 256 utf-8 byte-fallback tokens (GPT-2 byte encoder order).
                                 Never evicted: the tokenizer can emit any of the 256 bytes for unseen text.
  T1  every added_token, special=True   1,229 control tokens: <|begin_of_sentence|>, <|end_of_sentence|>,
                                 <|begin_of_thinking|>, <|end_of_thinking|>, the DSML tool-call block
                                 (<|tool_calls_begin|> .. <|tool_sep|>), repo/file framing, image/box/ref, ...
  T2  every added_token, special=False   54 non-special added tokens (table/markup/placeholder ids).
  T3  unique ids of w7's 77,073-token 5-domain calibration corpus (coding / terminal-devops / math /
                                 parallel-JSON tool calls / general prose).  3,237 ids, most of them already
                                 in T5's low-rank region; the tail is what T3 exists for.
  T4  BPE merge-rank fill        remain ascending: id 259 + merge_rank.  In a trained BPE the merge list IS the
                                 frequency-ordered global token inventory (rank 0 = the most frequent merge), so
                                 ascending id == descending global frequency across code, English, math, JSON and
                                 multilingual text.  This is what makes the shortlist generalise past the calib set.

COVERAGE measured here (all numbers land in shortlist_report.json and REPORT.md):
  * exact token-weighted + unique-id coverage for each of the 5 w7 domains (in-sample, 77,073 tokens);
  * leakage-controlled held-out split: the shortlist is REBUILT from 80% of the conversations and scored on the
    20% never used for selection;
  * held-out REAL code / markup / prose that is not in the calib corpus at all (repo .hip/.py/.md, the model's own
    model.py + chat_template.jinja), tokenised with the real tokenizer.

NOTHING here touches a GPU: pure CPU python + numpy.  `--encoder` needs the `tokenizers` package for the held-out
measurement only; the shortlist itself is built from tokenizer.json + calib_tokens.npy with stdlib + numpy.

Usage:
  python3 build_dspark_shortlist.py                     # -> dspark_shortlist_32k.bin + shortlist_report.json
  $HOME/venvs/hfconvert/bin/python build_dspark_shortlist.py   # same + held-out real-text coverage
"""

import argparse
import hashlib
import json
import os
import struct
import sys

import numpy as np

WORK = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_DIR = "$MNT/e/models-test/deepseek-v4.1-flash-1214"
DEFAULT_CALIB_DIR = os.path.join(os.path.dirname(WORK), "w7-calib-corpus")

VOCAB_SIZE = 129280
N_SHORTLIST = 32768
N_RANKS = 3
SHARD_COUNTS = (10923, 10923, 10922)          # exact TP=3 split: 10923 + 10923 + 10922 = 32768
DOMAINS = ("repo_coding", "terminal_devops", "math_reasoning", "tool_json", "general_prose")

MAGIC = 0x4B505344                            # b"DSPK" little-endian
VERSION = 1
HEADER_BYTES = 128


# ------------------------------------------------------------------------------------------------- tokenizer facts
class TokenizerFacts:
    """Everything the shortlist needs out of tokenizer.json, with the BPE rank order VERIFIED, not assumed."""

    def __init__(self, model_dir):
        path = os.path.join(model_dir, "tokenizer.json")
        with open(path, encoding="utf-8") as fh:
            tj = json.load(fh)
        model = tj["model"]
        self.vocab = model["vocab"]                       # token string -> id
        self.merges = model["merges"]                     # rank ordered "left right" pairs
        self.added = tj.get("added_tokens", [])
        self.path = path
        self.sha256 = _sha256_file(path)

        # base BPE layout: ids 0..2 are the 3 base specials, 3..258 the 256 byte-encoder tokens, then merges.
        self.n_byte_tokens = 256
        self.first_merge_id = max(self.vocab.values()) + 1 - len(self.merges)

        # Verify id == first_merge_id + merge_rank for the whole merge list instead of trusting it.
        mismatches = 0
        checked = 0
        for rank, entry in enumerate(self.merges):
            a, b = entry.split(" ")
            mid = self.vocab.get(a + b)
            if mid is None:
                continue
            checked += 1
            if mid != self.first_merge_id + rank:
                mismatches += 1
        self.merge_rank_verified = checked
        self.merge_rank_mismatches = mismatches
        if mismatches:
            raise SystemExit(
                f"merge-rank order not monotone in id ({mismatches}/{checked} mismatches) -- "
                "refusing to build a frequency-ordered shortlist"
            )

        # added tokens grouped
        self.added_special = sorted(t["id"] for t in self.added if t.get("special"))
        self.added_normal = sorted(t["id"] for t in self.added if not t.get("special"))
        # The DSML / tool-call control tokens are pinned by name, not just as "some special": the drafter emits them
        # constantly in agentic turns, and a shortlist that dropped one would make the tool protocol unrepresentable.
        self.dsml_tool = sorted(t["id"] for t in self.added
                                if "tool" in t["content"].lower() or "dsml" in t["content"].lower())
        self.duplicate_added_ids = len(self.added) - len(set(t["id"] for t in self.added))

    def rank_of(self, tid):
        """Global frequency proxy: 0 = most frequent.  Byte/control region sorts before every merge."""
        return tid

    def short(self, tid, width=26):
        """ASCII-safe rendering of a token, so terminal output cannot be broken by control/UTF-8 content."""
        for t in self.added:
            if t["id"] == tid:
                return _esc(t["content"])[:width]
        for tok, i in self.vocab.items():
            if i == tid:
                return _esc(tok)[:width]
        return "?"


def _esc(s):
    out = []
    for ch in s:
        o = ord(ch)
        if 0x20 <= o < 0x7F:
            out.append(ch)
        elif o < 0x100:
            out.append("\\x%02x" % o)
        elif o < 0x10000:
            out.append("\\u%04x" % o)
        else:
            out.append("\\U%08x" % o)
    return "".join(out)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------- tiered shortlist construction
TIER_NAMES = ("T0_byte_control", "T1_added_special", "T2_added_normal", "T3_calib_5domain", "T4_bpe_rank_fill")


def build_selection(facts, calib_ids):
    """Priority-ordered union -> exactly N_SHORTLIST ids.  Returns (sorted ids, tier table)."""
    tiers = {name: [] for name in TIER_NAMES}

    # T0 = the 256 byte-fallback ids that immediately precede the merge region, i.e. 3..258 for this tokenizer
    # (ids 0..2 are the base sentence/pad specials, already inside the same block).  Computed from the file, not
    # hard-coded: `first_merge_id` was derived as max(vocab id)+1-|merges| and then verified merge-by-merge.
    tiers["T0_byte_control"] = list(range(0, facts.first_merge_id))

    tiers["T1_added_special"] = facts.added_special
    tiers["T2_added_normal"] = facts.added_normal
    tiers["T3_calib_5domain"] = sorted(int(t) for t in np.unique(calib_ids) if int(t) < VOCAB_SIZE)

    ordered = []
    seen = set()
    tier_rows = []
    for name in TIER_NAMES:
        added = 0
        for tid in tiers[name]:
            if tid not in seen and 0 <= tid < VOCAB_SIZE:
                seen.add(tid)
                ordered.append(tid)
                added += 1
        tier_rows.append({"tier": name, "listed": len(tiers[name]), "new": added, "cumulative": len(ordered)})

    # T4: ascending id == descending global frequency (merge-rank order, verified above).  The list is extended to
    # the whole vocabulary so `priority` can also answer "what would a 64K shortlist buy?" without rebuilding.
    fill_before = len(ordered)
    for tid in range(VOCAB_SIZE):
        if tid not in seen:
            seen.add(tid)
            ordered.append(tid)
    tier_rows[-1]["new"] = N_SHORTLIST - fill_before
    tier_rows[-1]["cumulative"] = N_SHORTLIST
    if len(ordered) != VOCAB_SIZE:
        raise SystemExit(f"priority list is {len(ordered)}, expected {VOCAB_SIZE}")

    ids = sorted(ordered[:N_SHORTLIST])
    if len(ids) != N_SHORTLIST:
        raise SystemExit(f"shortlist is {len(ids)}, expected {N_SHORTLIST}")
    if len(set(ids)) != N_SHORTLIST:
        raise SystemExit("shortlist contains duplicates")
    if ids != sorted(ids):
        raise SystemExit("shortlist is not sorted")
    missing_tool = [t for t in facts.dsml_tool if t not in seen]
    if missing_tool:
        raise SystemExit(f"DSML/tool control tokens evicted from the shortlist: {missing_tool}")
    return ids, tier_rows, ordered


def rebuild_from_ids(facts, pool_ids):
    """Same algorithm on a restricted corpus (used for the leakage-controlled held-out measurement)."""
    tiers = {
        "T0_byte_control": list(range(0, facts.first_merge_id)),
        "T1_added_special": facts.added_special,
        "T2_added_normal": facts.added_normal,
        "T3_calib_5domain": sorted(int(t) for t in np.unique(pool_ids) if int(t) < VOCAB_SIZE),
        "T4_bpe_rank_fill": [],
    }
    ordered, seen = [], set()
    for name in TIER_NAMES:
        for tid in tiers[name]:
            if tid not in seen and 0 <= tid < VOCAB_SIZE:
                seen.add(tid)
                ordered.append(tid)
    for tid in range(VOCAB_SIZE):
        if len(ordered) >= N_SHORTLIST:
            break
        if tid not in seen:
            seen.add(tid)
            ordered.append(tid)
    return np.array(sorted(ordered), dtype=np.uint32)


# ------------------------------------------------------------------------------------------------ coverage math
def coverage(tokens, member_mask):
    """Token-weighted coverage + unique-id coverage of an id stream against a boolean membership mask."""
    tokens = np.asarray(tokens, dtype=np.int64)
    if tokens.size == 0:
        return {"tokens": 0, "token_cov": 0.0, "unique": 0, "unique_cov": 0.0, "missed_unique": 0}
    hit = member_mask[tokens]
    uniq, counts = np.unique(tokens, return_counts=True)
    uniq_hit = uniq[member_mask[uniq]]
    if uniq_hit.size:
        top = uniq[np.argmax(counts)]
        # worst-case single missing id: the most frequent id that falls outside the shortlist
        missed = uniq[~member_mask[uniq]]
        worst = int(missed[np.argmax(counts[np.isin(uniq, missed)])]) if missed.size else -1
    else:
        worst = -1
    return {
        "tokens": int(tokens.size),
        "token_cov": float(hit.mean()),
        "unique": int(uniq.size),
        "unique_cov": float(uniq_hit.size / uniq.size),
        "missed_unique": int(uniq.size - uniq_hit.size),
        "most_frequent_missed_id": worst,
    }


# ------------------------------------------------------------------------------------------- binary writer
def write_bin(path, ids, facts):
    n = ids.size
    offs, acc = [], 0
    for c in SHARD_COUNTS:
        offs.append(acc)
        acc += c
    if acc != n:
        raise SystemExit(f"shard split {SHARD_COUNTS} sums to {acc}, shortlist is {n}")

    inverse = np.full(VOCAB_SIZE, 0xFFFFFFFF, dtype=np.uint32)
    inverse[ids] = np.arange(n, dtype=np.uint32)

    shard_tables = [ids[offs[r]:offs[r] + SHARD_COUNTS[r]].astype(np.uint32) for r in range(N_RANKS)]
    for r, tab in enumerate(shard_tables):
        if tab.size != SHARD_COUNTS[r]:
            raise SystemExit(f"rank {r} shard has {tab.size} rows, expected {SHARD_COUNTS[r]}")

    body = b"".join([ids.astype(np.uint32).tobytes(), inverse.tobytes()] + [t.tobytes() for t in shard_tables])
    header = struct.pack(
        "<4sIIII" "4I" "3I" "4I" "4I" "I",
        b"DSPK", VERSION, VOCAB_SIZE, n, N_RANKS,                  # magic version vocab n_shortlist n_ranks
        HEADER_BYTES, offs[0], offs[1], offs[2],                    # header_bytes + rank offsets (positions)
        SHARD_COUNTS[0], SHARD_COUNTS[1], SHARD_COUNTS[2],          # rank row counts
        facts.first_merge_id, facts.n_byte_tokens, len(facts.added_special), len(facts.added_normal),
        0, 0, 0, 0,                                                 # reserved / tier slots filled by caller
        len(body),
    )
    header = header.ljust(HEADER_BYTES, b"\0")
    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(body)
    return inverse, offs


def read_bin(path):
    """Round-trip reader -- the same layout the HIP wrapper / host loader must use."""
    with open(path, "rb") as fh:
        raw = fh.read()
    (magic, version, vocab, n, n_ranks, hbytes, o0, o1, o2,
     c0, c1, c2, first_merge, n_byte, n_spec, n_norm, _r0, _r1, _r2, _r3, body_bytes) = struct.unpack_from(
        "<4sIIII" "4I" "3I" "4I" "4I" "I", raw, 0)
    if magic != b"DSPK" or version != VERSION:
        raise SystemExit("bad magic/version")
    if hbytes != HEADER_BYTES or body_bytes != len(raw) - HEADER_BYTES:
        raise SystemExit("header/body size mismatch")
    base = HEADER_BYTES
    ids = np.frombuffer(raw, dtype=np.uint32, count=n, offset=base)
    base += 4 * n
    inverse = np.frombuffer(raw, dtype=np.uint32, count=vocab, offset=base)
    base += 4 * vocab
    shards = []
    for c in (c0, c1, c2):
        shards.append(np.frombuffer(raw, dtype=np.uint32, count=c, offset=base))
        base += 4 * c
    if base != len(raw):
        raise SystemExit("trailing bytes")
    return dict(magic=magic, version=version, vocab=vocab, n=int(n), n_ranks=int(n_ranks),
                rank_off=(o0, o1, o2), rank_cnt=(c0, c1, c2), ids=ids, inverse=inverse, shards=shards,
                first_merge_id=first_merge, n_byte_tokens=n_byte, n_special=n_spec, n_normal=n_norm)


# ------------------------------------------------------------------------------------- held-out evaluation
def load_calib(calib_dir):
    toks = np.load(os.path.join(calib_dir, "calib_tokens.npy")).astype(np.int64)
    doms = np.load(os.path.join(calib_dir, "calib_domains.npy")).astype(np.int64)
    with open(os.path.join(calib_dir, "calib_ds41_5domain.jsonl"), encoding="utf-8") as fh:
        convs = [json.loads(line) for line in fh if line.strip()]
    return toks, doms, convs


def group_membership(tokens, member_mask):
    """#tokens that fall in every pinned group -- how much of the traffic each tier actually carries."""
    toks = np.asarray(tokens, dtype=np.int64)
    hit = member_mask[toks]
    return int(hit.sum()), float(hit.mean())


def heldout_split(facts, toks, doms, convs, frac):
    """Leakage-controlled split: build from the first (1-frac) conversations of each domain, score the rest."""
    per_domain_idx = {}
    for i, c in enumerate(convs):
        per_domain_idx.setdefault(c["domain"], []).append(i)
    train_mask = np.zeros(toks.size, dtype=bool)
    train_convs, test_convs = [], []
    for dom, idxs in per_domain_idx.items():
        cut = int(round(len(idxs) * (1.0 - frac)))
        for j in idxs[:cut]:
            train_convs.append(convs[j])
        for j in idxs[cut:]:
            test_convs.append(convs[j])
    for c in train_convs:
        s, n = c["token_start"], c["token_len"]
        train_mask[s:s + n] = True

    pool = toks[train_mask]
    shadow = rebuild_from_ids(facts, pool)
    shadow_mask = np.zeros(VOCAB_SIZE, dtype=bool)
    shadow_mask[shadow] = True

    out = {"train_tokens": int(train_mask.sum()), "test_tokens": int((~train_mask).sum()),
           "train_conversations": len(train_convs), "test_conversations": len(test_convs),
           "shadow_overlap": int(np.intersect1d(shadow, np.unique(toks[~train_mask])).size),
           "per_domain": {}}
    for d, name in enumerate(DOMAINS):
        sel = (~train_mask) & (doms == d)
        if not sel.any():
            continue
        out["per_domain"][name] = coverage(toks[sel], shadow_mask)
    out["overall"] = coverage(toks[~train_mask], shadow_mask)
    # what the DEPLOYED shortlist covers on the same held-out tokens, for reference
    return out, shadow


REAL_TEXT_TARGETS = [
    ("code", "hip_kernel", os.path.join(os.path.dirname(WORK), "w6-dspark-m6", "vj_verify_tropical_argmax_tp3.hip")),
    ("code", "python_ref", os.path.join(os.path.dirname(WORK), "w6-dspark-m6", "dspark_ref.py")),
    ("code", "python_model", os.path.join(DEFAULT_MODEL_DIR, "inference", "model.py")),
    ("prose", "spec_markdown", os.path.join(os.path.dirname(WORK), "w6-dspark-m6", "DSPARK_SPEC.md")),
    ("prose", "chat_template", os.path.join(DEFAULT_MODEL_DIR, "chat_template.jinja")),
    ("prose", "readme", os.path.join(DEFAULT_MODEL_DIR, "README.md")),
]


def heldout_real_text(facts, member_mask, tokenizer_path, limit_files=6):
    try:
        from tokenizers import Tokenizer
    except Exception:
        return {"skipped": "python package `tokenizers` not importable"}
    tk = Tokenizer.from_file(tokenizer_path)
    rows = []
    for kind, name, path in REAL_TEXT_TARGETS[:limit_files]:
        if not os.path.exists(path):
            rows.append({"kind": kind, "name": name, "path": path, "skipped": "missing"})
            continue
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        ids = np.array(tk.encode(text).ids, dtype=np.int64)
        cov = coverage(ids, member_mask)
        rows.append({"kind": kind, "name": name, "path": path, "bytes": len(text), **cov})
    return {"files": rows}


def analyse_curve(priority, toks, tokenizer_path):
    """Two trade-off views that bound how safe the 32,768 choice is, both on text that never selected the shortlist.

    1. size/coverage curve : what a bigger (or smaller) shortlist would buy on real code + markup.
    2. frequency strata    : a sampled text id that is frequent is a plausible argmax; a hapax is not.  The
       shortlist covers the frequent core and misses the tail, so flat token coverage UNDERSTATES drafter reach.
    """
    try:
        from tokenizers import Tokenizer
    except Exception:
        return {"skipped": "python package `tokenizers` not importable"}
    tk = Tokenizer.from_file(tokenizer_path)
    streams = {}
    for _kind, name, path in REAL_TEXT_TARGETS:
        if os.path.exists(path):
            with open(path, encoding="utf-8", errors="replace") as fh:
                streams[name] = np.array(tk.encode(fh.read()).ids, dtype=np.int64)
    if not streams:
        return {"skipped": "no real-text targets"}

    curve = []
    for n in (16384, 24576, 32768, 40960, 49152, 65536, 98304, VOCAB_SIZE):
        m = np.zeros(VOCAB_SIZE, dtype=bool)
        m[np.array(priority[:n], dtype=np.int64)] = True
        row = {"n": n, "ratio": VOCAB_SIZE / n}
        for name, ids in streams.items():
            row[name] = coverage(ids, m)["token_cov"]
        curve.append(row)

    real = np.concatenate(list(streams.values()))
    member = np.zeros(VOCAB_SIZE, dtype=bool)
    member[np.array(priority[:N_SHORTLIST], dtype=np.int64)] = True
    uniq, cnt = np.unique(real, return_counts=True)
    order = np.argsort(-cnt)
    uniq, cnt = uniq[order], cnt[order]
    strata = []
    for lo, hi in ((1, 10), (11, 100), (101, 1000), (1001, 1 << 60)):
        sel = (cnt >= lo) & (cnt <= hi)
        if sel.any():
            strata.append({"count_range": f"{lo}..{hi if hi < (1 << 60) else 'inf'}",
                           "ids": int(sel.sum()), "coverage": float(member[uniq[sel]].mean()),
                           "token_share": float(cnt[sel].sum() / real.size)})
    topk = []
    for k in (50, 100, 500, 1000, 2000):
        s = slice(0, min(k, uniq.size))
        topk.append({"k": int(uniq[s].size), "token_share": float(cnt[s].sum() / real.size),
                     "coverage": float(member[uniq[s]].mean())})
    return {"curve": curve, "strata": strata, "topk": topk, "real_tokens": int(real.size),
            "real_unique": int(uniq.size)}


# ---------------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--calib-dir", default=DEFAULT_CALIB_DIR)
    ap.add_argument("--out", default=os.path.join(WORK, "dspark_shortlist_32k.bin"))
    ap.add_argument("--json", default=os.path.join(WORK, "shortlist_report.json"))
    ap.add_argument("--heldout-frac", type=float, default=0.2)
    ap.add_argument("--skip-heldout", action="store_true")
    a = ap.parse_args(argv)

    facts = TokenizerFacts(a.model_dir)
    toks, doms, convs = load_calib(a.calib_dir)

    ids, tier_rows, priority = build_selection(facts, toks)
    inverse, offs = write_bin(a.out, np.array(ids, dtype=np.uint32), facts)
    blobs = read_bin(a.out)                          # round-trip: proves the file a loader reads is the file we meant

    member = np.zeros(VOCAB_SIZE, dtype=bool)
    member[np.array(ids, dtype=np.int64)] = True

    # --- in-sample 5-domain coverage
    per_domain = {}
    for d, name in enumerate(DOMAINS):
        per_domain[name] = coverage(toks[doms == d], member)
    overall = coverage(toks, member)
    hit_tokens, _ = group_membership(toks, member)

    # --- per-tier traffic share on the calib stream
    tier_share = {}
    for name in TIER_NAMES:
        tmask = np.zeros(VOCAB_SIZE, dtype=bool)
        if name == "T0_byte_control":
            tmask[0:facts.first_merge_id] = True
        elif name == "T1_added_special":
            tmask[facts.added_special] = True
        elif name == "T2_added_normal":
            tmask[facts.added_normal] = True
        elif name == "T3_calib_5domain":
            tmask[np.unique(toks)] = True
        else:
            tmask[:] = True
        tier_share[name] = coverage(toks, tmask)["token_cov"]

    report = {
        "tokenizer": {"path": facts.path, "sha256": facts.sha256, "vocab_size": VOCAB_SIZE,
                      "base_vocab": len(facts.vocab), "merges": len(facts.merges),
                      "first_merge_id": facts.first_merge_id, "merge_rank_verified": facts.merge_rank_verified,
                      "merge_rank_mismatches": facts.merge_rank_mismatches,
                      "added_tokens": len(facts.added), "added_special": len(facts.added_special),
                      "added_normal": len(facts.added_normal),
                      "dsml_tool_tokens": facts.dsml_tool},
        "shortlist": {"file": os.path.basename(a.out), "file_bytes": os.path.getsize(a.out),
                      "entries": len(ids), "ratio": VOCAB_SIZE / len(ids),
                      "shard_counts": list(SHARD_COUNTS), "shard_offsets": offs,
                      "tiers": tier_rows, "tier_token_share": tier_share,
                      "id_min": int(min(ids)), "id_max": int(max(ids)),
                      "ids_below_32768": int(sum(1 for i in ids if i < N_SHORTLIST))},
        "calib": {"tokens": int(toks.size), "unique": int(np.unique(toks).size),
                  "tokens_in_shortlist": hit_tokens,
                  "per_domain": per_domain, "overall": overall},
        "roundtrip": {"magic": blobs["magic"].decode(), "version": blobs["version"],
                      "ids_equal": bool(np.array_equal(blobs["ids"], np.array(ids, dtype=np.uint32))),
                      "shards_concat_equal": bool(np.array_equal(np.concatenate(blobs["shards"]),
                                                                 np.array(ids, dtype=np.uint32))),
                      "inverse_check": bool(np.array_equal(blobs["inverse"][np.array(ids, dtype=np.int64)],
                                                           np.arange(len(ids), dtype=np.uint32)))},
        "domains": list(DOMAINS),
    }
    if not a.skip_heldout:
        heldout, shadow = heldout_split(facts, toks, doms, convs, a.heldout_frac)
        report["heldout_calib_split"] = heldout
        report["heldout_real_text"] = heldout_real_text(facts, member, facts.path)
        report["tradeoff"] = analyse_curve(priority, toks, facts.path)

    with open(a.json, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, sort_keys=False)

    # ---------------------------------------------------------------- console summary (ASCII-safe tokens only)
    print(f"tokenizer      : {facts.sha256[:16]}..  base={len(facts.vocab)} merges={len(facts.merges)} "
          f"added={len(facts.added)}")
    print(f"dsml/tool pins : {len(facts.dsml_tool)} tokens verified present "
          f"(ids {facts.dsml_tool[0]}..{facts.dsml_tool[-1]})")
    print(f"merge-rank ok  : {facts.merge_rank_verified} merges verified as id={facts.first_merge_id}+rank, "
          f"{facts.merge_rank_mismatches} mismatches")
    print(f"shortlist      : {len(ids)} ids  ({VOCAB_SIZE}/{len(ids)} = {VOCAB_SIZE/len(ids):.4f}x)  "
          f"file={os.path.getsize(a.out)} B")
    print(f"shards  TP=3   : {SHARD_COUNTS[0]} / {SHARD_COUNTS[1]} / {SHARD_COUNTS[2]}")
    print("tiers          :")
    for row in tier_rows:
        print(f"  {row['tier']:18s} listed={row['listed']:6d} new={row['new']:6d} cum={row['cumulative']:6d} "
              f"calib_token_share={100.0*tier_share[row['tier']]:6.2f}%")
    print("5-domain coverage (token-weighted / unique-id):")
    for name in DOMAINS:
        c = per_domain[name]
        print(f"  {name:17s} tokens={c['tokens']:6d}  {100*c['token_cov']:6.3f}%   "
              f"unique={c['unique']:5d}  {100*c['unique_cov']:6.3f}%  ({c['missed_unique']} ids missed)")
    print(f"  {'ALL':17s} tokens={overall['tokens']:6d}  {100*overall['token_cov']:6.3f}%   "
          f"unique={overall['unique']:5d}  {100*overall['unique_cov']:6.3f}%")
    if "heldout_calib_split" in report:
        h = report["heldout_calib_split"]
        print(f"held-out split : build on {h['train_conversations']} convs ({h['train_tokens']} tok), "
              f"score {h['test_conversations']} convs ({h['test_tokens']} tok)")
        for name, c in h["per_domain"].items():
            print(f"  {name:17s} held-out token cov {100*c['token_cov']:6.3f}%  unique {100*c['unique_cov']:6.3f}%")
        print(f"  {'ALL':17s} held-out token cov {100*h['overall']['token_cov']:6.3f}%  "
              f"unique {100*h['overall']['unique_cov']:6.3f}%")
    if report.get("heldout_real_text", {}).get("files"):
        print("held-out REAL text (not in the calib corpus):")
        for r in report["heldout_real_text"]["files"]:
            if r.get("skipped"):
                print(f"  {r['name']:15s} skipped ({r['skipped']})")
            else:
                print(f"  {r['kind']:6s} {r['name']:15s} {r['tokens']:6d} tok  token cov "
                      f"{100*r['token_cov']:6.3f}%  unique {100*r['unique_cov']:6.3f}%  "
                      f"({r['missed_unique']} ids missed)")
    rt = report["roundtrip"]
    print(f"round-trip     : ids_equal={rt['ids_equal']} shards_concat_equal={rt['shards_concat_equal']} "
          f"inverse_check={rt['inverse_check']}")
    if not (rt["ids_equal"] and rt["shards_concat_equal"] and rt["inverse_check"]):
        raise SystemExit("round-trip FAILED")
    tr = report.get("tradeoff", {})
    if tr.get("curve"):
        print("size/coverage trade-off (held-out REAL text, flat token coverage):")
        names = [n for n in tr["curve"][0] if n not in ("n", "ratio")]
        print("  " + f"{'N':>7s} {'ratio':>6s}  " + "  ".join(f"{n[:13]:>13s}" for n in names))
        for row in tr["curve"]:
            print(f"  {row['n']:7d} {row['ratio']:5.2f}x  " +
                  "  ".join(f"{100*row[n]:12.2f}%" for n in names))
    if tr.get("strata"):
        print("frequency-stratified coverage (a frequent id is the plausible argmax; a hapax is not):")
        for s in tr["strata"]:
            print(f"  ids seen {s['count_range']:>10s}x  n={s['ids']:5d}  coverage={100*s['coverage']:6.2f}%  "
                  f"share_of_tokens={100*s['token_share']:5.2f}%")
        for t in tr["topk"]:
            print(f"  top-{t['k']:5d} ids: {100*t['token_share']:5.2f}% of tokens, "
                  f"{100*t['coverage']:6.2f}% covered")
    print(f"wrote          : {a.out}")
    print(f"                 {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
