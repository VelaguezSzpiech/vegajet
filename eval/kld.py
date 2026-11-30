# SPDX-License-Identifier: AGPL-3.0-only
"""KLD between a candidate logprob dump and a reference logprob dump.

One JSON record is one token position.  Supported shapes::

    {"id": "prompt-7#12", "top_logprobs": [{"token": " the", "logprob": -0.12}, ...]}
    {"id": "prompt-7#12", "logprobs": {" the": -0.12, " a": -2.4}}
    {"id": "prompt-7#12", "logits": [0.1, -1.2, ...], "tokens": [" a", " b", ...]}

``logprob`` values are natural logarithms, as in the OpenAI API.  Files may be
a JSON array, a JSON object with ``records``/``data``, or JSONL.

Top-k dumps are an approximation of the full distribution.  Each side's
top-k probabilities are used as-is and the remaining mass is kept as a single
shared tail bucket, which makes the comparison mass-correct instead of
silently renormalising every position.  Full ``logits`` records use an exact
softmax over the supplied vocabulary.
"""

from __future__ import annotations

import json
import math
import random

LN2 = math.log(2.0)
PROB_FLOOR = 1e-12


def load_dump(path):
    """Read a JSON/JSONL logprob dump into a list of records."""
    with open(path, "r", encoding="utf-8") as handle:
        text = handle.read()
    try:
        data = json.loads(text)
    except ValueError:
        records = []
        for line_no, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                records.append(json.loads(line))
            except ValueError as exc:
                raise ValueError("%s:%d: %s" % (path, line_no, exc)) from None
        return _records(records, path)
    return _records(data, path)


def _records(data, path):
    if isinstance(data, dict):
        for key in ("records", "data", "positions"):
            if isinstance(data.get(key), list):
                return data[key]
        return [data]
    if isinstance(data, list):
        return data
    raise ValueError("%s: expected a JSON object or array" % path)


def _as_top_map(record):
    raw = record.get("top_logprobs")
    if raw is None:
        raw = record.get("logprobs")
    if isinstance(raw, dict):
        return {str(token): float(logprob) for token, logprob in raw.items()}
    if isinstance(raw, list):
        out = {}
        for entry in raw:
            if isinstance(entry, dict):
                token, logprob = entry.get("token"), entry.get("logprob")
            elif isinstance(entry, (list, tuple)) and len(entry) == 2:
                token, logprob = entry
            else:
                raise ValueError("record %r: bad top_logprobs entry" % record.get("id"))
            if token is None or logprob is None:
                raise ValueError("record %r: token/logprob missing" % record.get("id"))
            out[str(token)] = float(logprob)
        if out:
            return out
    raise ValueError("record %r: no top_logprobs/logprobs/logits" % record.get("id"))


def _softmax(logits):
    if not logits:
        raise ValueError("empty logits")
    peak = max(logits)
    exps = [math.exp(value - peak) for value in logits]
    total = sum(exps)
    return [value / total for value in exps]


def _tail_kl(reference, candidate):
    """KL(reference || candidate) for two top-k maps, with one shared tail."""
    ref_probs = {token: math.exp(lp) for token, lp in reference.items() if lp > -745.0}
    cand_probs = {token: math.exp(lp) for token, lp in candidate.items() if lp > -745.0}
    ref_mass = sum(ref_probs.values())
    cand_mass = sum(cand_probs.values())
    if ref_mass > 1.0 + 1e-9 or cand_mass > 1.0 + 1e-9:
        # Badly normalised dump: renormalise rather than emit a negative tail.
        ref_probs = {token: value / ref_mass for token, value in ref_probs.items()}
        cand_probs = {token: value / cand_mass for token, value in cand_probs.items()}
        ref_mass = cand_mass = 1.0
    ref_tail = max(0.0, 1.0 - ref_mass)
    cand_tail = max(0.0, 1.0 - cand_mass)
    total = 0.0
    for token in set(ref_probs) | set(cand_probs):
        p = ref_probs.get(token, 0.0)
        if p <= 0.0:
            continue
        q = max(cand_probs.get(token, 0.0), PROB_FLOOR)
        total += p * math.log(p / q)
    if ref_tail > 0.0:
        total += ref_tail * math.log(ref_tail / max(cand_tail, PROB_FLOOR))
    return total


def _logits_kl(reference, candidate):
    ref = reference.get("logits")
    cand = candidate.get("logits")
    if not isinstance(ref, list) or not isinstance(cand, list):
        raise ValueError("logits records need list-valued 'logits'")
    if len(ref) != len(cand):
        raise ValueError("logits length mismatch: %d vs %d" % (len(ref), len(cand)))
    ref_tokens = reference.get("tokens")
    cand_tokens = candidate.get("tokens")
    if ref_tokens is not None and cand_tokens is not None and list(ref_tokens) != list(cand_tokens):
        raise ValueError("token vocabularies differ for record %r" % reference.get("id"))
    p = _softmax([float(x) for x in ref])
    q = _softmax([float(x) for x in cand])
    return sum(pi * math.log(pi / max(qi, 1e-300)) for pi, qi in zip(p, q) if pi > 0.0)


def _is_logits(record):
    return isinstance(record.get("logits"), list)


def _top1(record):
    if _is_logits(record):
        logits = record.get("logits") or []
        if not logits:
            return None
        tokens = record.get("tokens")
        index = max(range(len(logits)), key=lambda i: logits[i])
        if tokens is not None and index < len(tokens):
            return str(tokens[index])
        return str(index)
    try:
        top = _as_top_map(record)
    except ValueError:
        return None
    return max(top.items(), key=lambda pair: pair[1])[0] if top else None


def _percentile(sorted_values, fraction):
    if not sorted_values:
        return float("nan")
    index = min(len(sorted_values) - 1, max(0, math.ceil(fraction * len(sorted_values)) - 1))
    return sorted_values[index]


def bootstrap_ci(values, iterations=2000, seed=1234):
    """Percentile bootstrap 95% CI for the mean."""
    if not values:
        return [float("nan"), float("nan")]
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(iterations):
        total = 0.0
        for _ in range(n):
            total += values[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    return [_percentile(means, 0.025), _percentile(means, 0.975)]


def compare_dumps(reference_records, candidate_records, iterations=2000, seed=1234):
    """Pair records by ``id`` and return a KLD report."""
    def index(records, label):
        out = {}
        for record in records:
            if not isinstance(record, dict) or "id" not in record:
                raise ValueError("%s record without 'id'" % label)
            key = str(record["id"])
            if key in out:
                raise ValueError("%s: duplicate id %r" % (label, key))
            out[key] = record
        return out

    ref = index(reference_records, "reference")
    cand = index(candidate_records, "candidate")
    missing = sorted(set(ref) - set(cand))
    extra = sorted(set(cand) - set(ref))
    if missing:
        raise ValueError("candidate is missing %d id(s), first: %s" % (len(missing), missing[0]))
    if extra:
        raise ValueError("candidate has %d id(s) not in the reference, first: %s" % (len(extra), extra[0]))

    values = []
    top1_hits = 0
    top1_total = 0
    for key in sorted(ref):
        r, c = ref[key], cand[key]
        if _is_logits(r) or _is_logits(c):
            if not (_is_logits(r) and _is_logits(c)):
                raise ValueError("record %r mixes logits and top-k shapes" % key)
            values.append(_logits_kl(r, c))
        else:
            values.append(_tail_kl(_as_top_map(r), _as_top_map(c)))
        rt, ct = _top1(r), _top1(c)
        if rt is not None and ct is not None:
            top1_total += 1
            top1_hits += int(rt == ct)

    if not values:
        raise ValueError("no positions to compare")
    ordered = sorted(values)
    mean = sum(values) / len(values)
    p99 = _percentile(ordered, 0.99)
    return {
        "schema": "vegajet.kld.v1",
        "n_positions": len(values),
        "mean_kld": mean,
        "mean_kld_bits": mean / LN2,
        "p99_kld": p99,
        "max_kld": ordered[-1],
        "ci95_mean": bootstrap_ci(values, iterations=iterations, seed=seed),
        "top1_agreement": (top1_hits / top1_total) if top1_total else None,
    }


def run_kld(reference_path, candidate_path, iterations=2000, seed=1234, threshold=None):
    report = compare_dumps(
        load_dump(reference_path),
        load_dump(candidate_path),
        iterations=iterations,
        seed=seed,
    )
    report["threshold"] = threshold
    report["pass"] = None if threshold is None else report["mean_kld"] <= threshold
    return report
