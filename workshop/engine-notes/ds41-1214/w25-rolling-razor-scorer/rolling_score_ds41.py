#!/usr/bin/env python3
# Incremental per-layer RAZOR expert scorer for DeepSeek-V4.1-Flash-1214.
#
# Scores each routed block 0..39 as soon as *its own* shards are 100% complete on disk, instead of
# waiting for the whole 48-shard download. The per-layer numbers are produced by the numeric core of
# w7's verified scorer (`w7-calib-corpus/scorer/score_ds41_from_calib.py`, read only) reproduced
# verbatim below, so a layer scored alone ranks exactly like the same layer inside w7's full pass.
#
# Modes
#   --status      which layers are complete on disk / already cached
#   --once        score every complete layer that has no cache entry, then merge
#   --watch       --once now, then re-check every --interval seconds until all 40 layers are scored
#   --merge       merge the cached layer_*.json into the three vj_fp8_pack keep-lists
#   --crosscheck  compare cached layers against a w7 model.keep*.vjscore produced by the reference
#
# Safety: CPU only, re-niced to 10, BLAS/OpenMP capped at --threads (default 8). Reads the checkpoint
# header/body but never writes into it. A shard is used only when its size equals
# 8 + header_len + max(data_offsets[1]), so a shard still being written is never read.
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import struct
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

_THREADS = "8"
for _i, _a in enumerate(sys.argv):
    if _a == "--threads" and _i + 1 < len(sys.argv):
        _THREADS = sys.argv[_i + 1]
    elif _a.startswith("--threads="):
        _THREADS = _a.split("=", 1)[1]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = _THREADS

import numpy as np  # noqa: E402  (after the thread caps)

WORK = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = "$MNT/e/models-test/deepseek-v4.1-flash-1214"
W7 = "/srv/dev-bulk/builds/vj-ds41-1214/w7-calib-corpus"
DEFAULT_TOKENS = os.path.join(W7, "calib_tokens.npy")
DEFAULT_DOMAINS = os.path.join(W7, "calib_domains.npy")
N_LAYERS = 40
RECIPES = (("model.keep160.vjscore", 160), ("model.keep136.vjscore", 136), ("model.keep128.vjscore", 128))

DEFAULT_DOMAIN_NAMES = ["repo_coding", "terminal_devops", "math_reasoning", "tool_json", "general_prose"]
E8M0_OK = ("F8_E8M0", "E8M0")
FP4_DTYPES = ("I8", "U8", "F4_E2M1", "F4", "FP4", "MXFP4")
# |E2M1| squared for the 3-bit magnitude code; the sign bit does not change a square.
FP4_SQ = np.array([0.0, 0.25, 1.0, 2.25, 4.0, 9.0, 16.0, 36.0], dtype=np.float32)
# Lookup: one packed byte holds two FP4 codes (low nibble first); table gives mag^2 sum of both nibbles.
BYTE_FP4_SQ = (FP4_SQ[np.arange(256) & 7] + FP4_SQ[(np.arange(256) >> 4) & 7]).astype(np.float32)

EXPERT_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(?:ffn|mlp)\.experts\.(\d+)\.(w1|w2|w3)\.weight$")
GATE_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(?:ffn|mlp)\.gate\.weight$")
NORM_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(?:ffn_norm|post_attention_layernorm)\.weight$")
BIAS_NAMES = ("gate.e_score_correction_bias", "gate.bias")  # 1214 uses gate.bias; never bias_vl
EMBED_RE = re.compile(r"(?:^|\.)(?:embed|embed_tokens)\.weight$")
BIAS_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(?:ffn|mlp)\.gate\.(?:bias|bias_vl|e_score_correction_bias)$")


def is_scoring_tensor(name: str) -> bool:
    """A tensor the score depends on: routed experts, the router, its correction bias, the ffn norm.

    The filter has to name every role explicitly: `ffn_norm` and `gate.bias` do not match the expert
    or `gate.weight` patterns, and dropping them silently changes the gate mass.
    """
    return bool(EXPERT_RE.search(name) or GATE_RE.search(name) or NORM_RE.search(name) or BIAS_RE.search(name))

LOG_PATH = os.path.join(WORK, "rolling_score.log")


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, file=sys.stderr, flush=True)
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def rss_mb() -> tuple[float, float]:
    """(current RSS, peak RSS) of this process in MB, from /proc."""
    cur = peak = 0.0
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    cur = float(line.split()[1]) / 1024.0
                elif line.startswith("VmHWM:"):
                    peak = float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return round(cur, 1), round(peak, 1)


# ------------------------------------------------------------------------------ safetensors header index
class Index:
    """Header-only view of a safetensors shard set, plus per-shard byte completeness.

    `self.t` exposes only shards whose body is fully on disk; `self.shard_info` keeps the verdict for
    every shard found, so a caller can never read a body that is still being written.
    """

    def __init__(self, root: str) -> None:
        self.root = root
        self.t: dict[str, dict] = {}
        self.shard_info: dict[str, dict] = {}
        self.header: dict[str, dict] = {}
        self._fds: dict[str, int] = {}
        self.refresh()

    def refresh(self) -> None:
        present = set()
        for path in sorted(glob.glob(os.path.join(self.root, "*.safetensors"))):
            shard = os.path.basename(path)
            present.add(shard)
            try:
                st = os.stat(path)
            except OSError:
                continue
            info = self.shard_info.get(shard)
            if info and info["size"] == st.st_size and info["mtime_ns"] == st.st_mtime_ns and info["header_ok"]:
                info["complete"] = info["size"] >= info["needed"]
                info["exact"] = info["size"] == info["needed"]
                continue
            info = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "header_len": 0, "max_end": 0,
                    "needed": 0, "complete": False, "exact": False, "header_ok": False}
            stale = self._fds.pop(path, None)  # the body changed: do not reuse an old descriptor
            if stale is not None:
                try:
                    os.close(stale)
                except OSError:
                    pass
            try:
                with open(path, "rb") as f:
                    head = f.read(8)
                    if len(head) != 8:
                        raise ValueError("no length prefix")
                    n = struct.unpack("<Q", head)[0]
                    raw = f.read(n)
                    if len(raw) != n:
                        raise ValueError("short header")
                    hdr = json.loads(raw)
                max_end = 0
                for name, e in hdr.items():
                    if name == "__metadata__":
                        continue
                    max_end = max(max_end, int(e["data_offsets"][1]))
                info.update(header_len=n, max_end=max_end, needed=8 + n + max_end, header_ok=True)
                info["complete"] = info["size"] >= info["needed"]
                info["exact"] = info["size"] == info["needed"]
                self.header[shard] = hdr
            except (ValueError, OSError, KeyError, TypeError):
                self.header.pop(shard, None)
            self.shard_info[shard] = info
        for shard in list(self.shard_info):
            if shard not in present:
                del self.shard_info[shard]
                self.header.pop(shard, None)
        self._rebuild()

    def _rebuild(self) -> None:
        self.t = {}
        for shard, info in self.shard_info.items():
            if not info["complete"] or not info["header_ok"]:
                continue
            hdr = self.header.get(shard)
            if hdr is None:
                continue
            base = 8 + info["header_len"]
            path = os.path.join(self.root, shard)
            for name, e in hdr.items():
                if name == "__metadata__":
                    continue
                begin, end = e["data_offsets"]
                self.t[name] = {"path": path, "begin": base + begin, "end": base + end,
                                "dtype": e["dtype"], "shape": list(e["shape"]), "shard": shard}

    @property
    def complete_shards(self) -> set[str]:
        return {s for s, i in self.shard_info.items() if i["complete"] and i["header_ok"]}

    @property
    def partial_shards(self) -> dict[str, dict]:
        return {s: {"bytes_on_disk": i["size"], "bytes_needed": i["needed"]}
                for s, i in self.shard_info.items() if i["header_ok"] and not i["complete"]}

    def _fd(self, path: str) -> int:
        """One read-only descriptor per shard, kept open: the mount charges a lot per open()."""
        fd = self._fds.get(path)
        if fd is None:
            fd = os.open(path, os.O_RDONLY)
            self._fds[path] = fd
        return fd

    def read(self, name: str, row_start: int = 0, row_count: int | None = None) -> bytes:
        e = self.t[name]
        R = e["shape"][0] if e["shape"] else 1
        nbytes = e["end"] - e["begin"]
        if row_count is None:
            off, length = e["begin"], nbytes
        else:
            rb = nbytes // R
            off, length = e["begin"] + row_start * rb, row_count * rb
        # pread: no seek state, so concurrent readers on one descriptor are safe
        return os.pread(self._fd(e["path"]), length, off)

    def scale_for(self, name: str) -> str | None:
        stem = name[: -len(".weight")] if name.endswith(".weight") else name
        for cand in (name + "_scale_inv", name + ".scale", name + ".weight_scale_inv", stem + ".scale",
                     name + "_scale", name + ".weight_scale"):
            if cand in self.t:
                return cand
        return None


# ------------------------------------------------------------------------------------ decoders
def decode_float(raw: bytes, dtype: str, shape: list[int]) -> np.ndarray:
    if dtype == "F32":
        return np.frombuffer(raw, np.float32).reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(raw, np.float16).astype(np.float32).reshape(shape)
    if dtype == "BF16":
        u = np.frombuffer(raw, np.uint16).astype(np.uint32) << 16
        return u.view(np.float32).reshape(shape).copy()
    if dtype in ("F8_E4M3", "F8_E4M3FN", "E4M3"):
        b = np.frombuffer(raw, np.uint8)
        exp = ((b >> 3) & 0x0F).astype(np.int32)
        man = (b & 0x07).astype(np.float32)
        v = np.where(exp == 0, np.ldexp(man, -9), np.ldexp(1.0 + man / 8.0, exp - 7)).astype(np.float32)
        return np.where(b & 0x80, -v, v).reshape(shape)
    raise SystemExit(f"score: unsupported dense dtype {dtype}")


def decode_scale(raw: bytes, dtype: str, shape: list[int]) -> np.ndarray:
    if dtype in E8M0_OK:
        return np.ldexp(np.float64(1.0), np.frombuffer(raw, np.uint8).astype(np.int32) - 127).reshape(shape)
    return decode_float(raw, dtype, shape).astype(np.float64)


def fp4_sumsq(ix: Index, name: str) -> float:
    """Exact sum of squares of a packed-FP4 (or any block-scaled) matrix without dequantising it."""
    e = ix.t[name]
    R = e["shape"][0]
    raw = ix.read(name)
    scale_name = ix.scale_for(name)
    if e["dtype"] in FP4_DTYPES:
        bytes_per_row = len(raw) // R
        arr = np.frombuffer(raw, np.uint8).reshape(R, bytes_per_row)
        if scale_name is None:
            return float(BYTE_FP4_SQ[arr].sum(dtype=np.float64))
        se = ix.t[scale_name]
        s = np.frombuffer(ix.read(scale_name), np.uint8).reshape(se["shape"])
        nb = s.shape[1]
        if bytes_per_row % nb:
            raise SystemExit(f"score: {name}: {bytes_per_row} bytes/row not divisible by {nb} scale blocks")
        block = bytes_per_row // nb  # bytes per block; a block is 2*block FP4 elements
        blk = BYTE_FP4_SQ[arr].reshape(R, nb, block).sum(axis=2, dtype=np.float64)
        if np.any(s == 255):
            raise SystemExit(f"score: {name}: NaN E8M0 scale encountered")
        return float(np.sum(blk * np.power(2.0, 2.0 * (s.astype(np.float64) - 127.0))))
    # dense or FP8 with optional block scale_inv: decode, apply block scale, square.
    vals = decode_float(raw, e["dtype"], e["shape"]).astype(np.float64)
    if scale_name is not None:
        se = ix.t[scale_name]
        sc = decode_scale(ix.read(scale_name), se["dtype"], se["shape"])
        br, bc = max(1, R // se["shape"][0]), max(1, e["shape"][1] // se["shape"][1])
        sc = np.repeat(np.repeat(sc, br, axis=0), bc, axis=1)[:R, : e["shape"][1]]
        vals = vals * sc
    return float(np.sum(vals * vals))


def _sumsq_from(ix: Index, name: str, raw: bytes, scale_raw: bytes | None) -> float:
    """`fp4_sumsq` with the payload already in hand, so reads can be pipelined ahead of the math.

    The arithmetic below is the same expression for expression, so the value is bit-identical.
    """
    e = ix.t[name]
    R = e["shape"][0]
    scale_name = ix.scale_for(name)
    if e["dtype"] in FP4_DTYPES:
        bytes_per_row = len(raw) // R
        arr = np.frombuffer(raw, np.uint8).reshape(R, bytes_per_row)
        if scale_name is None or scale_raw is None:
            return float(BYTE_FP4_SQ[arr].sum(dtype=np.float64))
        se = ix.t[scale_name]
        s = np.frombuffer(scale_raw, np.uint8).reshape(se["shape"])
        nb = s.shape[1]
        if bytes_per_row % nb:
            raise SystemExit(f"score: {name}: {bytes_per_row} bytes/row not divisible by {nb} scale blocks")
        block = bytes_per_row // nb
        blk = BYTE_FP4_SQ[arr].reshape(R, nb, block).sum(axis=2, dtype=np.float64)
        if np.any(s == 255):
            raise SystemExit(f"score: {name}: NaN E8M0 scale encountered")
        return float(np.sum(blk * np.power(2.0, 2.0 * (s.astype(np.float64) - 127.0))))
    vals = decode_float(raw, e["dtype"], e["shape"]).astype(np.float64)
    if scale_name is not None and scale_raw is not None:
        se = ix.t[scale_name]
        sc = decode_scale(scale_raw, se["dtype"], se["shape"])
        br, bc = max(1, R // se["shape"][0]), max(1, e["shape"][1] // se["shape"][1])
        sc = np.repeat(np.repeat(sc, br, axis=0), bc, axis=1)[:R, : e["shape"][1]]
        vals = vals * sc
    return float(np.sum(vals * vals))


def layer_sumsq(ix: Index, names: list[str], readers: int, window: int) -> dict[tuple[int, str], float]:
    """Sum of squares for every expert matrix of a layer, with bounded read-ahead.

    `readers` threads fetch payloads ahead of a single-threaded decode/sum, so the mount's per-read
    latency overlaps with the maths instead of serialising with it. Peak extra RAM is
    window * (weight + scale) bytes, about 25 MB at the default window.
    """
    def fetch(name: str):
        sc = ix.scale_for(name)
        return ix.read(name), (ix.read(sc) if sc else None)

    out: dict[tuple[int, str], float] = {}
    if readers <= 1 or window <= 1:
        for name in names:
            raw, scale_raw = fetch(name)
            m = EXPERT_RE.search(name)
            out[(int(m.group(2)), m.group(3))] = _sumsq_from(ix, name, raw, scale_raw)
        return out

    ex = ThreadPoolExecutor(max_workers=readers)
    try:
        queue: deque = deque()
        nxt = 0
        while len(queue) < window and nxt < len(names):
            queue.append((names[nxt], ex.submit(fetch, names[nxt])))
            nxt += 1
        while queue:
            name, fut = queue.popleft()
            raw, scale_raw = fut.result()
            if nxt < len(names):
                queue.append((names[nxt], ex.submit(fetch, names[nxt])))
                nxt += 1
            m = EXPERT_RE.search(name)
            out[(int(m.group(2)), m.group(3))] = _sumsq_from(ix, name, raw, scale_raw)
    finally:
        ex.shutdown(wait=True)
    return out


# ------------------------------------------------------------------------------ scoring pieces
def activation(logits: np.ndarray, scoring: str) -> np.ndarray:
    if scoring == "sqrtsoftplus":
        return np.sqrt(np.logaddexp(0.0, logits))
    if scoring == "softplus":
        return np.logaddexp(0.0, logits)
    if scoring == "sigmoid":
        return 1.0 / (1.0 + np.exp(-logits))
    if scoring == "softmax":
        z = logits - logits.max(axis=1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(axis=1, keepdims=True)
    raise SystemExit(f"score: unsupported scoring_func {scoring!r}")


# ----------------------------------------------------------------------------------- checkpoint view
class Checkpoint:
    def __init__(self, root: str) -> None:
        self.root = root
        cfg_path = os.path.join(root, "config.json")
        if not os.path.exists(cfg_path):
            raise SystemExit(f"score: no config.json under {root}")
        cfg_all = json.load(open(cfg_path))
        self.cfg_raw = cfg_all
        cfg = cfg_all.get("text_config", cfg_all)
        self.n_expert = int(cfg.get("n_routed_experts") or cfg.get("num_experts") or 0)
        self.top_k = int(cfg.get("num_experts_per_tok", 6))
        self.hidden = int(cfg.get("hidden_size", 0))
        self.scoring = cfg.get("scoring_func", "softmax")
        self.eps = float(cfg.get("rms_norm_eps", 1e-6))
        if not self.n_expert or not self.hidden:
            raise SystemExit("score: config.json does not declare n_routed_experts and hidden_size")
        self.index_path = os.path.join(root, "model.safetensors.index.json")
        self.declared: dict[str, str] = json.load(open(self.index_path))["weight_map"]
        self.ix = Index(root)

    def layer_tensors(self, layer: int) -> dict[str, list[str]]:
        """Scoring-relevant tensors of one layer, from the index (not from whatever headers we can read)."""
        pre = f"layers.{layer}."
        out = {"scoring": [], "other": []}
        for name in self.declared:
            if not name.startswith(pre):
                continue
            (out["scoring"] if is_scoring_tensor(name) else out["other"]).append(name)
        return out

    def layer_readiness(self, layer: int) -> dict:
        """Complete only when every shard holding that layer's ffn tensors is byte-complete on disk."""
        ts = self.layer_tensors(layer)
        need = sorted({self.declared[n] for n in ts["scoring"]})
        other_shards = sorted({self.declared[n] for n in ts["other"]} - set(need))
        missing_files = [s for s in need if s not in self.ix.shard_info]
        partial = [s for s in need
                   if s in self.ix.shard_info and not (self.ix.shard_info[s]["complete"]
                                                       and self.ix.shard_info[s]["header_ok"])]
        unreadable = [n for n in ts["scoring"] if n not in self.ix.t]
        experts = {}
        gate = None
        norm = None
        for n in ts["scoring"]:
            m = EXPERT_RE.search(n)
            if m:
                experts.setdefault(int(m.group(2)), set()).add(m.group(3))
            elif GATE_RE.search(n):
                gate = n
            elif NORM_RE.search(n):
                norm = n
        coverage = (len(experts) == self.n_expert
                    and all(v == {"w1", "w2", "w3"} for v in experts.values()))
        pending = [s for s in other_shards
                   if s not in self.ix.complete_shards]
        ready = bool(ts["scoring"]) and not missing_files and not partial and not unreadable \
            and coverage and gate is not None
        return {"layer": layer, "ready": ready, "shards": need, "missing_files": missing_files,
                "partial_shards": partial, "unreadable_tensors": unreadable[:5],
                "experts_declared": len(experts), "experts_complete": coverage,
                "gate": gate, "norm": norm, "pending_other_shards": pending,
                "n_bytes": sum(self.ix.t[n]["end"] - self.ix.t[n]["begin"]
                               for n in ts["scoring"] if n in self.ix.t)}


# ---------------------------------------------------------------------------------------- corpus
class Corpus:
    """Token ids + domain ids, and the embedding rows the router actually sees (w7's proxy)."""

    def __init__(self, ck: Checkpoint, tokens_path: str, domains_path: str, names: list[str],
                 weights: np.ndarray, oov: str) -> None:
        ix = ck.ix
        tokens = np.load(tokens_path).astype(np.int64)
        dom = np.load(domains_path).astype(np.int64)
        if tokens.shape != dom.shape:
            raise SystemExit("score: tokens and domains are not aligned")
        if dom.max() >= len(names):
            raise SystemExit("score: domain id outside the domain names")
        embed = next((n for n in sorted(ix.t) if EMBED_RE.search(n)
                      and "engram" not in n and "vision" not in n), None)
        if embed is None:
            raise SystemExit("score: no token embedding tensor found")
        rows_total = ix.t[embed]["shape"][0]
        if oov == "mod":
            tokens = tokens % rows_total
            keep_mask = np.ones(tokens.size, dtype=bool)
        else:
            keep_mask = tokens < rows_total
        self.dropped_oov = int((~keep_mask).sum())
        tok_k, dom_k = tokens[keep_mask], dom[keep_mask]
        uniq, inv = np.unique(tok_k, return_inverse=True)
        hidden = ck.hidden
        E_rows = np.zeros((uniq.size, hidden), dtype=np.float32)
        emb_scale = ix.scale_for(embed)
        if ix.t[embed]["dtype"] in ("BF16", "F16", "F32"):
            for j, r in enumerate(uniq):
                E_rows[j] = decode_float(ix.read(embed, int(r), 1), ix.t[embed]["dtype"], [hidden])
        else:
            full_scale = None
            if emb_scale is not None:
                full_scale = decode_scale(ix.read(emb_scale), ix.t[emb_scale]["dtype"], ix.t[emb_scale]["shape"])
                sbr = max(1, rows_total // full_scale.shape[0])
                sbc = max(1, hidden // full_scale.shape[1])
            for j, r in enumerate(uniq):
                row = decode_float(ix.read(embed, int(r), 1), ix.t[embed]["dtype"], [hidden]).reshape(-1)
                if full_scale is not None:
                    row = row * np.repeat(full_scale[int(r) // sbr], sbc)[:hidden].astype(np.float32)
                E_rows[j] = row
        self.embed_name = embed
        self.rows_total = rows_total
        self.tok = tok_k
        self.dom = dom_k
        self.uniq = uniq
        self.inv = inv
        self.E = E_rows
        self.names = names
        self.weights = weights
        log(f"corpus: {tokens.size} tokens, dropped OOV {self.dropped_oov}, unique ids {uniq.size}, "
            f"embed rows {rows_total} ({embed})")

    def summary(self) -> dict:
        return {"embedding": self.embed_name, "tokens": int(self.tok.size),
                "dropped_oov": self.dropped_oov, "unique_token_ids": int(self.uniq.size),
                "embedding_rows": int(self.rows_total),
                "vocab_coverage_pct": round(100.0 * self.uniq.size / self.rows_total, 3),
                "domains": {self.names[d]: {"weight": float(self.weights[d]),
                                            "tokens": int((self.dom == d).sum())}
                            for d in range(len(self.names))}}


# ----------------------------------------------------------------------------------- one layer score
def score_layer(ck: Checkpoint, corp: Corpus, layer: int, energy_weight: float, chunk: int,
                readers: int = 4, window: int = 8) -> dict:
    """Exact w7 math, restricted to one block. Returns the per-layer cache record."""
    t_layer0 = time.time()
    ix = ck.ix
    n_expert, top_k, eps, scoring = ck.n_expert, ck.top_k, ck.eps, ck.scoring
    ts = ck.layer_tensors(layer)["scoring"]

    # ---- router, correction bias, ffn_norm (exact names only)
    gate_name = next((n for n in ts if GATE_RE.search(n)), None)
    if gate_name is None:
        raise SystemExit(f"score: layer {layer} has no router tensor")
    G = decode_float(ix.read(gate_name), ix.t[gate_name]["dtype"], ix.t[gate_name]["shape"])
    if G.shape[0] != n_expert:
        raise SystemExit(f"score: {gate_name} has {G.shape[0]} rows, config declares {n_expert} experts")
    norm_name = next((n for n in ts if NORM_RE.search(n)), None)
    nw = None
    if norm_name is not None:
        nw = decode_float(ix.read(norm_name), ix.t[norm_name]["dtype"], ix.t[norm_name]["shape"]).reshape(-1)
    bias = np.zeros(n_expert, dtype=np.float32)
    for bname in BIAS_NAMES:
        cands = [n for n in ts if re.search(rf"(?:^|\.)layers\.{layer}\.(?:ffn|mlp)\.{re.escape(bname)}$", n)]
        if cands:
            bias = decode_float(ix.read(cands[0]), ix.t[cands[0]]["dtype"], ix.t[cands[0]]["shape"]).reshape(-1)
            break
    t_router = time.time()

    # ---- real FP4 weight energy, one expert tensor at a time
    expert_names = [n for n in ts if EXPERT_RE.search(n)]
    sumsq = layer_sumsq(ix, expert_names, readers, window)
    t_energy = time.time()
    if len(sumsq) != 3 * n_expert:
        raise SystemExit(f"score: layer {layer}: {len(sumsq)} expert matrices, expected {3 * n_expert}")

    # ---- routing mass per domain, then the balanced average (identical accumulation order to w7)
    nd = len(corp.names)
    mass_per_dom = np.zeros((nd, n_expert), dtype=np.float64)
    for c0 in range(0, corp.tok.size, chunk):
        sl = slice(c0, min(c0 + chunk, corp.tok.size))
        X = corp.E[corp.inv[sl]]
        X = X / np.sqrt(np.mean(X * X, axis=1, keepdims=True) + eps)
        if nw is not None:
            X = X * nw[None, :]
        logits = X @ G.T
        act = activation(logits.astype(np.float64), scoring)
        boosted = act + bias[None, :]
        k = min(top_k, n_expert)
        idx = np.argpartition(-boosted, k - 1, axis=1)[:, :k]
        sel = np.take_along_axis(act, idx, axis=1)
        p = sel / np.maximum(sel.sum(axis=1, keepdims=True), 1e-30)
        d_c = corp.dom[sl]
        for d in range(nd):
            rows = d_c == d
            if rows.any():
                mass_per_dom[d] += np.bincount(idx[rows].ravel(), weights=p[rows].ravel(), minlength=n_expert)
    per_dom_norm = np.zeros_like(mass_per_dom)
    for d in range(nd):
        tot = mass_per_dom[d].sum()
        if tot > 0:
            per_dom_norm[d] = mass_per_dom[d] / tot
    present = np.array([mass_per_dom[d].sum() > 0 for d in range(nd)])
    w = np.where(present, corp.weights, 0.0)
    gate_mass = (w[:, None] * per_dom_norm).sum(axis=0) / max(w.sum(), 1e-30)
    t_route = time.time()

    energy = np.array([np.sqrt(max(sumsq[(e, "w1")] * sumsq[(e, "w3")] * sumsq[(e, "w2")], 0.0))
                       for e in range(n_expert)], dtype=np.float64)
    e_norm = energy / max(energy.max(), 1e-30)
    score = gate_mass * np.power(np.maximum(e_norm, 1e-12), energy_weight)
    order = np.argsort(-score, kind="stable").tolist()
    cur_rss, peak_rss = rss_mb()

    rec = {
        "layer": layer,
        "n_expert": n_expert, "hidden": ck.hidden, "top_k": top_k, "scoring_func": scoring,
        "domains": corp.names, "domain_weights": [float(x) for x in corp.weights],
        "energy_weight": energy_weight,
        "order": order,
        "scores": [float(s) for s in score],
        "gate": [float(g) for g in gate_mass],
        "energy": [float(x) for x in energy],
        "per_domain_top5": {corp.names[d]: [int(i) for i in np.argsort(-per_dom_norm[d])[:5]]
                            for d in range(nd) if present[d]},
        "gate_mass_sum": float(gate_mass.sum()),
        "shards": sorted({ix.t[n]["shard"] for n in ts}),
        "timing_s": {"router": round(t_router - t_layer0, 2), "energy": round(t_energy - t_router, 2),
                     "routing": round(t_route - t_energy, 2), "total": round(t_route - t_layer0, 2)},
        "rss_mb": {"current": cur_rss, "peak": peak_rss},
        "tool": "w25 rolling_score_ds41.py",
        "proxy": "token embedding -> RMS norm -> layer ffn_norm (no attention/residual stream)",
        "produced_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    log(f"layer {layer:02d}: scored in {rec['timing_s']['total']:.1f}s "
        f"(router {rec['timing_s']['router']:.1f}s, energy {rec['timing_s']['energy']:.1f}s, "
        f"routing {rec['timing_s']['routing']:.1f}s), peak RSS {peak_rss:.0f}MB, "
        f"top {order[:3]} scores {[round(rec['scores'][i], 6) for i in order[:3]]}")
    return rec


# ------------------------------------------------------------------------------------------ merge
def merge(work: str, ck: Checkpoint | None, out_dir: str, quiet: bool = False) -> dict:
    cache = os.path.join(work, "layer_scores")
    files = sorted(glob.glob(os.path.join(cache, "layer_*.json")))
    recs = []
    for p in files:
        with open(p, "r", encoding="utf-8") as f:
            recs.append(json.load(f))
    recs.sort(key=lambda r: r["layer"])
    have = [r["layer"] for r in recs]
    missing = [L for L in range(N_LAYERS) if L not in set(have)]
    n_expert = recs[0]["n_expert"] if recs else (ck.n_expert if ck else 384)
    for r in recs:
        if r["n_expert"] != n_expert or len(r["order"]) != n_expert:
            raise SystemExit(f"merge: layer {r['layer']} is inconsistent ({len(r['order'])} ids, "
                             f"n_expert {r['n_expert']} vs {n_expert})")
        if len(set(r["order"])) != n_expert:
            # vj_fp8_pack drops duplicate ids, so a repeat would silently shrink the kept set
            raise SystemExit(f"merge: layer {r['layer']} ranking has duplicate expert ids")
    os.makedirs(out_dir, exist_ok=True)
    written = []
    for fname, keep_n in RECIPES:
        layers = [{"layer": r["layer"], "keep": r["order"][:keep_n], "scores": r["scores"],
                   "gate": r["gate"], "energy": r["energy"]} for r in recs]
        out = {"format": "vj-expert-score", "version": 1, "mode": "calibration",
               "n_expert": n_expert, "n_layer": len(layers), "hidden": recs[0]["hidden"] if recs else 5120,
               "top_k": recs[0]["top_k"] if recs else 6,
               "scoring_func": recs[0]["scoring_func"] if recs else "sqrtsoftplus",
               "domains": recs[0]["domains"] if recs else DEFAULT_DOMAIN_NAMES,
               "layers": layers}
        path = os.path.join(out_dir, fname)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
        os.replace(tmp, path)
        meta = {"tool": "w25 rolling_score_ds41.py --merge", "recipe": fname, "keep_per_block": keep_n,
                "keep_total": keep_n * len(layers), "keep_slots": len(layers) * n_expert,
                "n_layer": len(layers), "layers": [r["layer"] for r in recs],
                "missing_layers": missing, "complete": not missing,
                "note": ("layers absent from this file are not pruned by vj_fp8_pack when the keep list is "
                         "passed without --keep-experts/--keep-fraction (want falls back to the source count); "
                         "passing a count as well would silently select the first N ids for them"),
                "source_layers": [{"layer": r["layer"], "seconds": r["timing_s"]["total"],
                                   "peak_rss_mb": r["rss_mb"]["peak"], "produced_at": r["produced_at"]}
                                  for r in recs],
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with open(path + ".meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)
        written.append({"path": path, "keep_per_block": keep_n, "n_layer": len(layers)})
        if not quiet:
            log(f"merge: {fname}: {len(layers)}/{N_LAYERS} layers x {keep_n}/{n_expert} experts"
                + (f" (missing {len(missing)})" if missing else " (complete)"))
    return {"written": written, "layers": have, "missing": missing}


# ----------------------------------------------------------------------------------------- CLI
def cache_path(work: str, layer: int) -> str:
    return os.path.join(work, "layer_scores", f"layer_{layer:02d}.json")


def scored_layers(work: str) -> list[int]:
    out = []
    for p in sorted(glob.glob(os.path.join(work, "layer_scores", "layer_*.json"))):
        m = re.search(r"layer_(\d+)\.json$", p)
        if m:
            out.append(int(m.group(1)))
    return out


def do_status(ck: Checkpoint, work: str) -> int:
    done = set(scored_layers(work))
    rows = []
    for L in range(N_LAYERS):
        r = ck.layer_readiness(L)
        rows.append((L, r["ready"], L in done, ",".join(s.replace("model-", "").replace("-of-00048.safetensors", "")
                                                        for s in r["shards"]),
                     r["experts_declared"], ",".join(r["pending_other_shards"])))
    print(f"{'layer':>5} {'on disk':>8} {'scored':>7}  shards                 experts  pending")
    for L, is_ready, is_done, shards, exp, pend in rows:
        print(f"{L:>5} {'YES' if is_ready else 'no':>8} {'YES' if is_done else '-':>7}  "
              f"{shards:<22} {exp:>7}  {pend}")
    ready = [L for L, c, _, _, _, _ in rows if c]
    print(f"\nready on disk: {len(ready)}/{N_LAYERS} -> {ready}")
    print(f"scored:        {len(done)}/{N_LAYERS} -> {sorted(done)}")
    part = ck.ix.partial_shards
    if part:
        print("in-flight shards (never read): " + ", ".join(f"{s}={v['bytes_on_disk']}/{v['bytes_needed']}"
                                                            for s, v in sorted(part.items())))
    decl_shards = set(ck.declared.values())
    absent = sorted(decl_shards - set(ck.ix.shard_info))
    if absent:
        print(f"absent shards: {len(absent)} -> {absent[:6]}{' ...' if len(absent) > 6 else ''}")
    return 0


def run_cycle(ck: Checkpoint, corp: Corpus, args, work: str, merge_each: bool = False) -> list[int]:
    """Score every complete, uncached layer. Returns the layers scored in this cycle."""
    ck.ix.refresh()
    done = set(scored_layers(work))
    fresh = []
    for L in range(N_LAYERS):
        if L in done:
            continue
        if args.layers and L not in args.layers:
            continue
        r = ck.layer_readiness(L)
        if not r["ready"]:
            continue
        if r["pending_other_shards"]:
            log(f"layer {L:02d}: scoring now; non-ffn tensors still pending in {r['pending_other_shards']} "
                f"(engine/engram blocks, not part of the score)")
        try:
            rec = score_layer(ck, corp, L, args.energy_weight, args.chunk, args.readers, args.window)
        except (KeyError, OSError) as exc:
            log(f"layer {L:02d}: skipped, shard went away mid-read ({exc})")
            continue
        os.makedirs(os.path.join(work, "layer_scores"), exist_ok=True)
        path = cache_path(work, L)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)
        os.replace(tmp, path)
        fresh.append(L)
        done.add(L)
        if merge_each:  # keep the published keep-lists in step with the cache, layer by layer
            merge(work, ck, args.merge_out or work, quiet=True)
    return fresh


def corpus_for(ck: Checkpoint, args) -> Corpus:
    names = [s.strip() for s in args.domain_names.split(",") if s.strip()]
    weights = np.ones(len(names))
    if args.domain_weights:
        for item in args.domain_weights.split(","):
            k, _, v = item.partition("=")
            weights[names.index(k.strip())] = float(v)
    return Corpus(ck, args.tokens, args.domains, names, weights, args.oov)


def do_crosscheck(work: str, ref_path: str) -> int:
    ref = json.load(open(ref_path, encoding="utf-8"))
    ref_by = {b["layer"]: b for b in ref["layers"]}
    bad = 0
    checked = 0
    print(f"crosscheck against {ref_path} ({ref.get('n_layer')} blocks, mode {ref.get('mode')})")
    print(f"{'layer':>5} {'order':>9} {'max|dS|':>12} {'max rel':>10}  top5 match")
    for L in sorted(ref_by):
        p = cache_path(work, L)
        if not os.path.exists(p):
            print(f"{L:>5} {'(no cache)':>9}")
            continue
        mine = json.load(open(p, encoding="utf-8"))
        other = ref_by[L]
        rs = np.array(other["scores"], dtype=np.float64)
        ref_order = np.argsort(-rs, kind="stable").tolist()
        ms = np.array(mine["scores"], dtype=np.float64)
        mism = sum(1 for a, b in zip(ref_order, mine["order"]) if a != b)
        ds = float(np.max(np.abs(ms - rs))) if ms.shape == rs.shape else float("nan")
        denom = np.maximum(np.abs(rs), 1e-300)
        rel = float(np.max(np.abs(ms - rs) / denom))
        top5 = ref_order[:5] == mine["order"][:5]
        checked += 1
        bad += 1 if mism else 0
        print(f"{L:>5} {mism:>9} {ds:>12.3e} {rel:>10.2e}  {'yes' if top5 else 'NO'}")
    print(f"\nchecked {checked} layer(s); layers with ranking mismatches: {bad}")
    return 0 if bad == 0 and checked else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="incremental per-layer RAZOR expert scorer (DS-V4.1-1214)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--work", default=WORK, help="cache + merged output root (default: script dir)")
    ap.add_argument("--tokens", default=DEFAULT_TOKENS)
    ap.add_argument("--domains", default=DEFAULT_DOMAINS)
    ap.add_argument("--domain-names", default=",".join(DEFAULT_DOMAIN_NAMES))
    ap.add_argument("--domain-weights", default="", help="comma list name=weight; default equal (balanced)")
    ap.add_argument("--energy-weight", type=float, default=1.0)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--readers", type=int, default=4, help="read-ahead threads inside the energy pass")
    ap.add_argument("--window", type=int, default=8, help="expert matrices prefetched ahead")
    ap.add_argument("--oov", choices=["drop", "mod"], default="drop")
    ap.add_argument("--threads", default=_THREADS)
    ap.add_argument("--layers", default="", help="comma list restricting which layers to score")
    ap.add_argument("--interval", type=int, default=300, help="--watch poll interval in seconds")
    ap.add_argument("--merge-out", default="", help="directory for the merged keep-lists (default: --work)")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--crosscheck", default="", metavar="W7_VJSCORE")
    args = ap.parse_args()

    cur = os.nice(0)
    if cur < 10 and args.threads == _THREADS:
        os.nice(10 - cur)
    args.layers = {int(x) for x in args.layers.split(",") if x.strip()} if args.layers else set()
    out_dir = args.merge_out or args.work
    log(f"start: model={args.model} work={args.work} threads={args.threads} nice={os.nice(0)} "
        f"mode={'watch' if args.watch else 'merge' if args.merge else 'crosscheck' if args.crosscheck else 'status' if args.status else 'once'}")

    ck = Checkpoint(args.model)
    log(f"checkpoint: {ck.n_expert} experts, top_k {ck.top_k}, hidden {ck.hidden}, scoring {ck.scoring}; "
        f"{len(ck.ix.complete_shards)}/{len(set(ck.declared.values()))} shards byte-complete")

    if args.status:
        return do_status(ck, args.work)
    if args.crosscheck:
        return do_crosscheck(args.work, args.crosscheck)
    if args.merge:
        res = merge(args.work, ck, out_dir)
        print(json.dumps(res, indent=1))
        return 0

    corp = corpus_for(ck, args)
    if not args.watch:
        fresh = run_cycle(ck, corp, args, args.work)
        log(f"scored this run: {fresh}")
        res = merge(args.work, ck, out_dir)
        print(json.dumps(res, indent=1))
        return 0

    # ---- watch loop
    t_start = time.time()
    while True:
        # run_cycle merges after every layer it scores, so the published keep-lists never lag the cache
        fresh = run_cycle(ck, corp, args, args.work, merge_each=True)
        done = scored_layers(args.work)
        if len(done) >= N_LAYERS:
            res = merge(args.work, ck, out_dir)
            log(f"COMPLETE: all {N_LAYERS} layers scored and merged ({len(done)} cached); watch exits")
            print(json.dumps({"complete": True, "layers": done, "files": res["written"]}, indent=1))
            return 0
        wait_ready = [L for L in range(N_LAYERS) if L not in set(done) and ck.layer_readiness(L)["ready"]]
        if fresh:
            log(f"cycle: +{fresh} -> {len(done)}/{N_LAYERS} scored, keep-lists merged; next poll in {args.interval}s")
        else:
            log(f"cycle: nothing new ({len(done)}/{N_LAYERS} scored, {len(wait_ready)} complete but unscored); "
                f"poll in {args.interval}s")
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
