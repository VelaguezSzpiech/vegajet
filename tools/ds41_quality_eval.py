#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""DS4.1 <= 5% Quality Floor Evaluation Harness (stdlib only, no GPU access in offline mode).

Scores a candidate `vegajet bench` run against the lossless baseline on a built-in
six-prompt multi-domain suite:

  1. systems_prose   - tensor parallelism / AllReduce explanation
  2. cpp20_binary_search - C++20 binary search + two unit-test assertions
  3. python_dp       - Python dynamic-programming function + example call
  4. math_word       - multi-step word problem with exact numeric answer (270)
  5. json_tool_call  - strict JSON tool-call object
  6. factual_reasoning - short factual reasoning (2^10 vs 10^3, difference 24)

Modes
  Offline:
    ds41_quality_eval.py --prompts all \
        --baseline-dir BASE_LOGS --candidate-dir CAND_LOGS
    # Optional single-pair convenience (for saved arm logs):
    ds41_quality_eval.py --baseline-dir DIR --candidate-dir DIR \
        --baseline-log BASE.log --candidate-log CAND.log

    Logs are `vegajet bench` stdout+stderr captures. For multi-prompt directories,
    name files after prompt ids/aliases, e.g. `1_systems_prose.log`, `p2_cpp.log`,
    `3_python_dp.log`, ... Single-log directories are paired automatically.

  Live (coordinator only; this tool itself never opens a device unless it runs
  the command you pass):
    ds41_quality_eval.py --prompts all \
        --baseline-dir SAVED_BASELINE_LOGS \
        --run-cmd 'gpuq run --cards 0,1,2 --max-sec 300 -- /path/to/vegajet bench ... --prompt {prompt}'
    # Or live both arms:
    ds41_quality_eval.py --baseline-cmd '... --prompt {prompt}' --run-cmd '... --prompt {prompt}'

Placeholders in command templates: {prompt} (shell-quoted prompt text),
{prompt_id}, {index}, {out} (shell-quoted log path). If no {prompt} placeholder
is present, ` --prompt <shell-quoted prompt>` is appended.

Per-prompt metrics
  * exact token-prefix agreement and normalized token edit similarity vs baseline
  * repetition-loop detector (repeated n-gram/phrase >= 3x is an immediate FAIL)
  * domain structural checks (JSON parse/keys, Python AST parse, C++ heuristics,
    exact numeric answer, coherent English)
  * quality retention 0-100%; aggregate PASS requires >= 95.0% (<= 5% budget)
    and no repetition/structural/baseline hard failures.

Exit codes: 0 PASS, 1 FAIL, 2 unusable input/configuration.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import re
import shlex
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

SCHEMA = "vegajet.ds41_quality_eval.v1"
DEFAULT_THRESHOLD = 95.0
BUDGET_PCT = 5.0

# --------------------------------------------------------------------------- prompt suite
PROMPTS = [
    {
        "index": 1,
        "id": "systems_prose",
        "title": "Systems prose explanation",
        "domain": "prose",
        "prompt": "Explain in three short bullet points why tensor parallelism requires an AllReduce.",
        "aliases": ["systems", "prose", "systems_prose", "p1", "prompt1", "01"],
    },
    {
        "index": 2,
        "id": "cpp20_binary_search",
        "title": "C++20 binary search + unit tests",
        "domain": "cpp",
        "prompt": (
            "Write a clean C++20 function that performs binary search on a sorted "
            "std::vector<int> and returns std::optional<size_t>, then show two short "
            "unit test assertions."
        ),
        "aliases": ["cpp", "cpp20", "binary_search", "cpp20_binary_search", "p2", "prompt2", "02"],
    },
    {
        "index": 3,
        "id": "python_dp",
        "title": "Python dynamic programming",
        "domain": "python",
        "prompt": (
            "Write a Python function that uses dynamic programming to compute the minimum "
            "number of coins needed to make a target amount from a list of coin denominations. "
            "Include one example call."
        ),
        "aliases": ["python", "python_dp", "dp", "coins", "p3", "prompt3", "03"],
    },
    {
        "index": 4,
        "id": "math_word",
        "title": "Multi-step arithmetic word problem",
        "domain": "math",
        "prompt": (
            "A train travels at 60 km/h for 2.5 hours, then at 80 km/h for 1.5 hours. "
            "What is the total distance traveled? Show the steps and state the exact "
            "numeric answer in kilometers."
        ),
        "aliases": ["math", "math_word", "arithmetic", "word_problem", "p4", "prompt4", "04"],
        "expected_numbers": [270],
    },
    {
        "index": 5,
        "id": "json_tool_call",
        "title": "Strict JSON tool-call output",
        "domain": "json",
        "prompt": (
            'Return only valid JSON, with no markdown or extra text, for a tool call that '
            'gets the weather in Paris. Use exactly the keys "name" and "arguments"; set '
            'name to "get_weather" and arguments to an object with city set to "Paris" '
            'and units set to "celsius".'
        ),
        "aliases": ["json", "tool_json", "tool_call", "json_tool_call", "p5", "prompt5", "05"],
    },
    {
        "index": 6,
        "id": "factual_reasoning",
        "title": "Short factual reasoning",
        "domain": "factual",
        "prompt": (
            "Which is larger, 2^10 or 10^3? Answer in one short sentence, name the larger "
            "value, and give the exact positive difference."
        ),
        "aliases": ["factual", "reasoning", "factual_reasoning", "p6", "prompt6", "06"],
        "expected_numbers": [1024, 24],
    },
]

PROMPT_BY_ID = {p["id"]: p for p in PROMPTS}


def select_prompts(spec):
    """Parse --prompts: all/builtin/suite, or comma/space separated indices/ids/aliases."""
    if spec is None:
        return list(PROMPTS)
    text = str(spec).strip()
    if not text or text.lower() in ("all", "builtin", "built-in", "suite"):
        return list(PROMPTS)
    chosen = []
    for token in re.split(r"[\s,]+", text):
        key = token.strip().lower()
        if not key:
            continue
        if key in ("all", "builtin", "built-in", "suite"):
            return list(PROMPTS)
        match = None
        for prompt in PROMPTS:
            aliases = [str(prompt["index"]), prompt["id"]] + list(prompt["aliases"])
            if key in (a.lower() for a in aliases):
                match = prompt
                break
        if match is None:
            raise ValueError("unknown prompt selector %r" % token)
        if match not in chosen:
            chosen.append(match)
    if not chosen:
        raise ValueError("no prompts selected")
    return chosen


# --------------------------------------------------------------------------- log parsing
def trim_output(text):
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def extract_generated_text(log_text):
    """Extract generated text from a vegajet bench log.

    In the pack path, generated pieces are written to stdout while diagnostics go
    to stderr; stdout is block-buffered, so the generated text follows the last
    `[vegajet::kfd] AllReduce:` line at the tail of the captured log. Explicit
    markers, `[GEN ...]:`, and `[PARITY ...]:` lines are also understood.
    """
    if not log_text:
        return ""
    m = re.search(r"<<<VJ_OUTPUT>>>(.*?)<<<END_VJ_OUTPUT>>>", log_text, re.S)
    if m:
        return trim_output(m.group(1))

    lines = log_text.splitlines()
    last_allreduce = -1
    for idx, line in enumerate(lines):
        if line.startswith("[vegajet::kfd] AllReduce:"):
            last_allreduce = idx
    if last_allreduce >= 0:
        return trim_output("\n".join(lines[last_allreduce + 1:]))

    for pattern in (
        r"^\[(?:GEN|OUTPUT|RESPONSE)[^\]]*\]:\s?(.*)$",
        r"^\[PARITY [^\]]*\]:\s?(.*)$",
    ):
        matches = list(re.finditer(pattern, log_text, re.M))
        if matches:
            return trim_output(matches[-1].group(1))

    # Full bench diagnostics without an execution section mean no captured output.
    diagnostic_markers = (
        "dry-run:",
        "[vegajet] pack run",
        "[vegajet::kfd] hsaco manifest ok",
        "gpuq:",
    )
    if any(marker in log_text for marker in diagnostic_markers):
        return ""
    return trim_output(log_text)


def parse_bench_log(path):
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    speed = None
    pack_rate = re.search(
        r"pack run \d+: \d+ prompt \+ \d+ generated, wall [\d.]+ ms "
        r"\(prefill [\d.]+, decode [\d.]+, ([\d.]+) tok/s\)",
        text,
    )
    if pack_rate:
        speed = float(pack_rate.group(1))
    else:
        rates = re.findall(r"([0-9]+(?:\.[0-9]+)?)\s*tok/s", text)
        if rates:
            speed = float(rates[-1])
    if speed is not None and (not math.isfinite(speed) or speed < 0):
        speed = None
    return {
        "path": str(path),
        "text": extract_generated_text(text),
        "tok_s": speed,
        "bytes": len(text.encode("utf-8", errors="replace")),
    }


# --------------------------------------------------------------------------- metrics
def tokenize(text):
    return re.findall(r"\w+|[^\w\s]", text or "", re.UNICODE)


def levenshtein_distance(a, b):
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            replace = previous[j - 1] + (0 if left == right else 1)
            current.append(min(insert, delete, replace))
        previous = current
    return previous[-1]


def longest_common_prefix(a, b):
    n = 0
    for left, right in zip(a, b):
        if left != right:
            break
        n += 1
    return n


def similarity_metrics(base_text, cand_text):
    a, b = tokenize(base_text), tokenize(cand_text)
    denom = max(len(a), len(b), 1)
    prefix = longest_common_prefix(a, b)
    edit_distance = levenshtein_distance(a, b)
    edit_similarity = 1.0 - (edit_distance / denom) if (a or b) else 0.0
    edit_similarity = max(0.0, min(1.0, edit_similarity))
    return {
        "base_tokens": len(a),
        "cand_tokens": len(b),
        "prefix_tokens": prefix,
        "prefix_ratio": prefix / denom if (a or b) else 0.0,
        "edit_distance": edit_distance,
        "edit_similarity": edit_similarity,
    }


def detect_repetition(text, min_ngram=4, min_count=3):
    """Flag degenerate loops: any >=4-token phrase repeated >=3 times, or a repeated line."""
    empty = {"loop": False, "count": 0, "ngram": 0, "phrase": "", "detail": "no repetition loop"}
    if not text or not text.strip():
        return empty
    words = re.findall(r"[a-z0-9']+", text.lower(), re.UNICODE)
    best = None  # (count, n, phrase)
    upper = min(len(words), min_ngram + 4)
    for n in range(min_ngram, upper + 1):
        counts = Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
        for gram, count in counts.items():
            if count < min_count:
                continue
            candidate = (count, n, " ".join(gram))
            if best is None or (candidate[0], candidate[1]) > (best[0], best[1]):
                best = candidate

    lines = [ln.strip().lower() for ln in text.splitlines() if len(ln.strip()) >= 8]
    if lines:
        line, count = Counter(lines).most_common(1)[0]
        if count >= min_count:
            candidate = (count, len(line.split()), line)
            if best is None or (candidate[0], candidate[1]) > (best[0], best[1]):
                best = candidate

    repeat_word = re.search(r"\b(\w{2,})\b(?:\s+\1\b){5,}", text, re.I | re.UNICODE)
    if repeat_word:
        count = len(re.findall(r"\b" + re.escape(repeat_word.group(1)) + r"\b",
                               repeat_word.group(0), re.I))
        candidate = (count, 1, repeat_word.group(1).lower())
        if best is None or candidate[0] > best[0]:
            best = candidate

    if best is None:
        return empty
    count, n, phrase = best
    return {
        "loop": True,
        "count": int(count),
        "ngram": int(n),
        "phrase": phrase,
        "detail": "phrase %r repeated %dx" % (phrase[:80], count),
    }


# --------------------------------------------------------------------------- structural checks
def _plain_chars_ok(text):
    if not text or not text.strip():
        return False, "empty output"
    if "\ufffd" in text:
        return False, "replacement character in output"
    bad_controls = sum(1 for c in text if ord(c) < 32 and c not in "\n\r\t")
    if bad_controls > max(1, int(len(text) * 0.01)):
        return False, "control characters in output"
    non_ascii = sum(1 for c in text if ord(c) > 127)
    if non_ascii > max(4, int(len(text) * 0.10)):
        return False, "mostly non-ASCII/non-English noise"
    return True, ""


def coherent_english(text, min_words=6):
    ok, detail = _plain_chars_ok(text)
    if not ok:
        return False, detail
    s = text.strip()
    if len(s) < 12:
        return False, "output too short"
    alpha = [c for c in s if c.isascii() and c.isalpha()]
    if len(alpha) / max(1, len(s)) < 0.40:
        return False, "too few alphabetic characters"
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", s)
    if len(words) < min_words:
        return False, "too few English words (%d)" % len(words)
    unique = len({w.lower() for w in words}) / len(words)
    if unique < 0.25:
        return False, "low lexical diversity (%.2f)" % unique
    vowel_words = sum(1 for w in words if re.search(r"[aeiouyAEIOUY]", w))
    if vowel_words / len(words) < 0.60:
        return False, "non-word gibberish"
    avg_len = sum(len(w) for w in words) / len(words)
    if avg_len > 16.0:
        return False, "gibberish word lengths"
    return True, "%d coherent English words" % len(words)


def check_systems_prose(text):
    ok, detail = coherent_english(text, min_words=8)
    if not ok:
        return False, detail
    low = text.lower()
    if not re.search(r"all[- ]?reduce|\breduce\b|\breduction\b", low):
        return False, "does not mention AllReduce/reduction"
    if not re.search(r"tensor|parallel|gpu|device|layer", low):
        return False, "does not discuss tensor parallelism"
    return True, detail


def _strip_code_fences(text):
    blocks = re.findall(r"```(?:[A-Za-z0-9_+-]+)?\s*\n(.*?)```", text, re.S)
    if blocks:
        return "\n\n".join(block.strip() for block in blocks)
    return text.strip()


def _balanced(code, opening, closing):
    return code.count(opening) > 0 and code.count(opening) == code.count(closing)


def check_cpp20_binary_search(text):
    ok, detail = _plain_chars_ok(text)
    if not ok:
        return False, detail
    code = _strip_code_fences(text.strip())
    if len(code) < 30:
        return False, "code output too short"
    if not re.search(r"\bstd\s*::\s*optional\s*<", code):
        return False, "missing std::optional return type"
    if not re.search(r"\bstd\s*::\s*vector\s*<", code):
        return False, "missing std::vector parameter type"
    if not re.search(r"\breturn\b", code):
        return False, "missing return statement"
    if not re.search(r"\bmid\b|\bbinary[_ ]search\b|\bwhile\b|\blower_bound\b|\bleft\b|\blo\b", code):
        return False, "no binary-search loop/midpoint found"
    for opening, closing in (("{", "}"), ("(", ")"), ("[", "]")):
        if not _balanced(code, opening, closing):
            return False, "unbalanced %s%s delimiters" % (opening, closing)
    assertions = re.findall(
        r"\b(?:assert|EXPECT_\w+|ASSERT_\w+|CHECK(?:_EQ|_NE|_GE|_LE)?|REQUIRE\w*)\s*\(",
        code,
    )
    if len(assertions) < 2:
        return False, "expected two unit-test assertions, found %d" % len(assertions)
    return True, "C++20 structure OK, %d assertion(s)" % len(assertions)


def check_python_dp(text):
    ok, detail = _plain_chars_ok(text)
    if not ok:
        return False, detail
    raw = _strip_code_fences(text.strip())
    candidates = [raw]
    # Tolerate a prose preamble before a fenced/plain function body.
    def_match = re.search(r"(?m)^(?:async\s+)?def\s+\w+\s*\(", raw)
    if def_match and def_match.start() > 0:
        candidates.append(raw[def_match.start():])
    if not raw:
        return False, "empty output"
    tree = None
    parse_error = ""
    for candidate in candidates:
        try:
            tree = ast.parse(candidate)
            break
        except SyntaxError as exc:
            parse_error = "%s (line %s)" % (exc.msg, exc.lineno)
    if tree is None:
        return False, "invalid Python syntax: %s" % (parse_error or "parse failed")
    funcs = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if not funcs:
        return False, "no Python function definition"
    if not any(isinstance(node, ast.Return) for node in ast.walk(tree)):
        return False, "no return statement"
    has_loop = any(isinstance(node, (ast.For, ast.While, ast.ListComp, ast.DictComp, ast.SetComp))
                   for node in ast.walk(tree))
    identifiers = {
        node.id.lower() for node in ast.walk(tree) if isinstance(node, ast.Name)
    } | {
        node.arg.lower() for node in ast.walk(tree) if isinstance(node, ast.arg)
    } | {f.name.lower() for f in funcs}
    dp_hint = has_loop or any(
        key in identifiers for key in ("dp", "memo", "coins", "amount", "min_coins", "inf")
    )
    if not dp_hint:
        return False, "no dynamic-programming loop/memo found"
    return True, "Python AST parse OK, %d function(s)" % len(funcs)


def check_math_word(text):
    ok, detail = _plain_chars_ok(text)
    if not ok:
        return False, detail
    if len(text.strip()) < 8:
        return False, "output too short"
    if not re.search(r"(?<![\d.])(?:270|270\.0+)(?![\d])(?!\.\d)", text):
        return False, "expected numeric answer 270 not found"
    intermediates = re.findall(r"(?<![\d.])(?:60|80|2\.5|1\.5|150|120)(?![\d.])", text)
    if len(intermediates) < 1:
        return False, "expected intermediate arithmetic steps not found"
    if not re.search(r"[A-Za-z]{3,}", text):
        return False, "no explanatory English text"
    return True, "expected numeric answer 270 found"


def check_json_tool_call(text):
    stripped = (text or "").strip()
    if not stripped:
        return False, "empty output"
    parsed = None
    parse_error = ""
    try:
        parsed = json.loads(stripped)
    except (ValueError, TypeError) as exc:
        parse_error = str(exc)
        fence = re.search(r"```(?:json)?\s*\n?(.*?)```", stripped, re.S | re.I)
        if fence:
            try:
                parsed = json.loads(fence.group(1).strip())
            except (ValueError, TypeError) as inner:
                parse_error = str(inner)
    if parsed is None:
        return False, "invalid JSON: %s" % parse_error[:120]
    if not isinstance(parsed, dict):
        return False, "JSON root is not an object"
    if set(parsed.keys()) != {"name", "arguments"}:
        return False, "JSON keys must be exactly name/arguments, got %s" % sorted(parsed.keys())
    if parsed.get("name") != "get_weather":
        return False, "tool name is not get_weather"
    args = parsed.get("arguments")
    if not isinstance(args, dict):
        return False, "arguments is not an object"
    if str(args.get("city", "")).lower() != "paris":
        return False, "arguments.city is not Paris"
    if str(args.get("units", "")).lower() != "celsius":
        return False, "arguments.units is not celsius"
    return True, "valid JSON tool call"


def check_factual_reasoning(text):
    ok, detail = coherent_english(text, min_words=5)
    if not ok:
        return False, detail
    if not re.search(r"(?<![\d.])(?:1024|1,024)(?![\d])(?!\.\d)", text):
        return False, "expected value 1024 not found"
    if not re.search(r"(?<![\d.])24(?![\d])(?!\.\d)", text):
        return False, "expected difference 24 not found"
    return True, detail


CHECKERS = {
    "systems_prose": check_systems_prose,
    "cpp20_binary_search": check_cpp20_binary_search,
    "python_dp": check_python_dp,
    "math_word": check_math_word,
    "json_tool_call": check_json_tool_call,
    "factual_reasoning": check_factual_reasoning,
}


def structural_check(prompt, text):
    checker = CHECKERS[prompt["id"]]
    try:
        ok, detail = checker(text)
    except Exception as exc:  # fail closed on a malformed output
        return False, "checker error: %s" % exc
    return bool(ok), detail


# --------------------------------------------------------------------------- evaluation
def evaluate_pair(prompt, base_log, cand_log, threshold=DEFAULT_THRESHOLD):
    base_text = (base_log or {}).get("text", "") or ""
    cand_text = (cand_log or {}).get("text", "") or ""
    base_rep = detect_repetition(base_text)
    cand_rep = detect_repetition(cand_text)
    base_struct_ok, base_struct_detail = structural_check(prompt, base_text)
    cand_struct_ok, cand_struct_detail = structural_check(prompt, cand_text)
    sim = similarity_metrics(base_text, cand_text)

    base_has_text = bool(base_text.strip())
    cand_has_text = bool(cand_text.strip())
    base_valid = base_has_text and not base_rep["loop"] and base_struct_ok
    cand_valid = cand_has_text and not cand_rep["loop"] and cand_struct_ok

    if base_valid and cand_valid:
        retention_pct = 100.0 * sim["edit_similarity"]
    else:
        retention_pct = 0.0

    reasons = []
    if not base_has_text:
        reasons.append("baseline produced no generated text")
    else:
        if base_rep["loop"]:
            reasons.append("baseline repetition loop: " + base_rep["detail"])
        if not base_struct_ok:
            reasons.append("baseline structural check failed: " + base_struct_detail)
    if not cand_has_text:
        reasons.append("candidate produced no generated text")
    else:
        if cand_rep["loop"]:
            reasons.append("candidate repetition loop: " + cand_rep["detail"])
        if not cand_struct_ok:
            reasons.append("candidate structural check failed: " + cand_struct_detail)
    if base_valid and cand_valid and retention_pct + 1e-9 < threshold:
        reasons.append("retention %.2f%% < %.2f%% floor" % (retention_pct, threshold))

    base_rc = (base_log or {}).get("rc")
    cand_rc = (cand_log or {}).get("rc")
    if base_rc not in (None, 0):
        reasons.append("baseline command exited rc=%s" % base_rc)
    if cand_rc not in (None, 0):
        reasons.append("candidate command exited rc=%s" % cand_rc)

    passed = (
        base_valid
        and cand_valid
        and base_rc in (None, 0)
        and cand_rc in (None, 0)
        and retention_pct + 1e-9 >= threshold
    )
    return {
        "index": prompt["index"],
        "id": prompt["id"],
        "title": prompt["title"],
        "domain": prompt["domain"],
        "prompt": prompt["prompt"],
        "baseline_path": (base_log or {}).get("path"),
        "candidate_path": (cand_log or {}).get("path"),
        "baseline_tok_s": (base_log or {}).get("tok_s"),
        "candidate_tok_s": (cand_log or {}).get("tok_s"),
        "base_tokens": sim["base_tokens"],
        "cand_tokens": sim["cand_tokens"],
        "prefix_tokens": sim["prefix_tokens"],
        "prefix_ratio": sim["prefix_ratio"],
        "edit_distance": sim["edit_distance"],
        "edit_similarity": sim["edit_similarity"],
        "retention_pct": retention_pct,
        "baseline_repetition": base_rep,
        "candidate_repetition": cand_rep,
        "baseline_structural_ok": base_struct_ok,
        "baseline_structural_detail": base_struct_detail,
        "candidate_structural_ok": cand_struct_ok,
        "candidate_structural_detail": cand_struct_detail,
        "baseline_valid": base_valid,
        "candidate_valid": cand_valid,
        "baseline_preview": base_text[:180],
        "candidate_preview": cand_text[:180],
        "reasons": reasons,
        "passed": bool(passed),
    }


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def aggregate_rows(rows, threshold=DEFAULT_THRESHOLD, skipped=None):
    n = len(rows)
    retention = _mean([r["retention_pct"] for r in rows]) or 0.0
    prefix = _mean([r["prefix_ratio"] for r in rows]) or 0.0
    edit_sim = _mean([r["edit_similarity"] for r in rows]) or 0.0
    base_tps = _mean([r["baseline_tok_s"] for r in rows])
    cand_tps = _mean([r["candidate_tok_s"] for r in rows])
    speedup = None
    speed_delta_pct = None
    if base_tps is not None and cand_tps is not None:
        if base_tps > 0:
            speedup = cand_tps / base_tps
            speed_delta_pct = 100.0 * (cand_tps - base_tps) / base_tps

    hard_fail_reasons = []
    for row in rows:
        if not row["baseline_valid"]:
            hard_fail_reasons.append("%s: baseline invalid" % row["id"])
        if not row["candidate_valid"]:
            hard_fail_reasons.append("%s: candidate invalid" % row["id"])
        if row["baseline_repetition"]["loop"]:
            hard_fail_reasons.append("%s: baseline repetition" % row["id"])
        if row["candidate_repetition"]["loop"]:
            hard_fail_reasons.append("%s: candidate repetition" % row["id"])
    has_hard_fail = bool(hard_fail_reasons)
    passed = n > 0 and not has_hard_fail and retention + 1e-9 >= threshold

    budget = max(0.0, 100.0 - threshold)
    if passed:
        verdict = "PASS (>= %.1f%%, <= %g%% budget)" % (threshold, budget)
    else:
        verdict = "FAIL (below %.1f%% floor or hard check failed)" % threshold
    return {
        "prompts_evaluated": n,
        "skipped_prompts": list(skipped or []),
        "mean_retention_pct": retention,
        "mean_prefix_ratio": prefix,
        "mean_edit_similarity": edit_sim,
        "baseline_mean_tok_s": base_tps,
        "candidate_mean_tok_s": cand_tps,
        "speedup": speedup,
        "speed_delta_pct": speed_delta_pct,
        "repetition_failures": sum(1 for r in rows if r["candidate_repetition"]["loop"]),
        "structural_pass": sum(1 for r in rows if r["candidate_structural_ok"]),
        "baseline_valid_count": sum(1 for r in rows if r["baseline_valid"]),
        "candidate_valid_count": sum(1 for r in rows if r["candidate_valid"]),
        "hard_fail_reasons": hard_fail_reasons,
        "threshold_pct": threshold,
        "budget_pct": budget,
        "passed": bool(passed),
        "verdict": verdict,
    }


def _fmt_num(value, digits=2, suffix=""):
    if value is None:
        return "n/a"
    return ("%." + str(digits) + "f%s") % (value, suffix)


def _short(text, limit=72):
    text = re.sub(r"\s+", " ", str(text)).strip()
    if len(text) > limit:
        return text[:limit - 3] + "..."
    return text


def format_markdown(report):
    """Render the speed-vs-quality table and explicit PASS/FAIL verdict."""
    agg = report["aggregate"]
    rows = report["prompts"]
    lines = [
        "## DS4.1 Quality Floor Evaluation",
        "",
        "Quality floor: **>= %.1f%% retention** (<= %g%% budget), "
        "hard FAIL on repetition loops or structural/baseline failures."
        % (agg["threshold_pct"], agg["budget_pct"]),
        "",
        "| # | Prompt | Prefix | EditSim | Repetition | Structural | Retention | Base tok/s | Cand tok/s | Speedup | Verdict |",
        "|---:|---|---:|---:|---|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        rep = ("FAIL: " + _short(row["candidate_repetition"]["detail"], 34) if row["candidate_repetition"]["loop"]
               else "PASS")
        structural = ("PASS" if row["candidate_structural_ok"]
                      else "FAIL: " + _short(row["candidate_structural_detail"], 34))
        speedup = "n/a"
        if row["baseline_tok_s"] and row["candidate_tok_s"] is not None and row["baseline_tok_s"] > 0:
            speedup = "%.2fx" % (row["candidate_tok_s"] / row["baseline_tok_s"])
        verdict = "PASS" if row["passed"] else "FAIL"
        lines.append(
            "| %d | %s | %.1f%% | %.1f%% | %s | %s | %.1f%% | %s | %s | %s | %s |"
            % (
                row["index"], row["title"],
                100.0 * row["prefix_ratio"], 100.0 * row["edit_similarity"],
                rep, structural, row["retention_pct"],
                _fmt_num(row["baseline_tok_s"]), _fmt_num(row["candidate_tok_s"]),
                speedup, verdict,
            )
        )
    lines.append(
        "| **Agg** | **%d prompt(s)** | **%.1f%%** | **%.1f%%** | **%d loop(s)** | "
        "**%d/%d** | **%.1f%%** | **%s** | **%s** | **%s** | **%s** |"
        % (
            agg["prompts_evaluated"],
            100.0 * agg["mean_prefix_ratio"], 100.0 * agg["mean_edit_similarity"],
            agg["repetition_failures"], agg["structural_pass"], agg["prompts_evaluated"],
            agg["mean_retention_pct"],
            _fmt_num(agg["baseline_mean_tok_s"]), _fmt_num(agg["candidate_mean_tok_s"]),
            ("%.2fx" % agg["speedup"]) if agg["speedup"] is not None else "n/a",
            "PASS" if agg["passed"] else "FAIL",
        )
    )

    lines += [
        "",
        "### Speed vs Quality",
        "",
        "| Metric | Baseline | Candidate | Delta |",
        "|---|---:|---:|---:|",
        "| Mean decode tok/s | %s | %s | %s |"
        % (
            _fmt_num(agg["baseline_mean_tok_s"]),
            _fmt_num(agg["candidate_mean_tok_s"]),
            ("%+.2f%%" % agg["speed_delta_pct"]) if agg["speed_delta_pct"] is not None else "n/a",
        ),
        "| Quality retention | 100.0%% | %.1f%% | %.1f%% |"
        % (agg["mean_retention_pct"], agg["mean_retention_pct"] - 100.0),
        "| Repetition failures | 0 | %d | %s |"
        % (agg["repetition_failures"], "FAIL" if agg["repetition_failures"] else "PASS"),
        "| Structural checks | %d/%d | %d/%d | %s |"
        % (agg["baseline_valid_count"], agg["prompts_evaluated"],
           agg["structural_pass"], agg["prompts_evaluated"],
           "PASS" if agg["structural_pass"] == agg["prompts_evaluated"] else "FAIL"),
        "| **Verdict** | | | **%s** |" % agg["verdict"],
        "",
        "**Verdict: %s**" % agg["verdict"],
    ]
    if agg["skipped_prompts"]:
        lines.append("")
        lines.append("Skipped prompts (no log in one or both dirs): %s"
                     % ", ".join(agg["skipped_prompts"]))
    if agg["hard_fail_reasons"]:
        lines.append("")
        lines.append("Hard failures: " + "; ".join(agg["hard_fail_reasons"]))
    lines.append("")
    lines.append("### Per-prompt checks")
    for row in rows:
        status = "PASS" if row["passed"] else "FAIL"
        lines.append(
            "- **%d %s** (%s): baseline structural=%s, candidate structural=%s, "
            "candidate repetition=%s, retention=%.1f%%%s"
            % (
                row["index"], row["id"], status,
                "PASS" if row["baseline_structural_ok"] else "FAIL: " + row["baseline_structural_detail"],
                "PASS" if row["candidate_structural_ok"] else "FAIL: " + row["candidate_structural_detail"],
                "FAIL: " + row["candidate_repetition"]["detail"] if row["candidate_repetition"]["loop"] else "PASS",
                row["retention_pct"],
                ("; " + "; ".join(row["reasons"])) if row["reasons"] else "",
            )
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------- file/command modes
def _prompt_filename_match(path):
    stem = Path(path).stem.lower()
    tokens = set(re.findall(r"[a-z0-9]+", stem))
    best = None
    for prompt in PROMPTS:
        for alias in prompt["aliases"]:
            alias = alias.lower()
            if alias in tokens:
                score = 3 if alias == prompt["id"] else 2
            elif len(alias) >= 4 and alias in stem:
                score = 1
            else:
                continue
            candidate = (score, len(alias), prompt["id"])
            if best is None or candidate > best:
                best = candidate
    return best[2] if best else None


def _resolve_prompt_id(name):
    if name in PROMPT_BY_ID:
        return name
    for prompt in PROMPTS:
        if str(prompt["index"]) == str(name):
            return prompt["id"]
    for prompt in PROMPTS:
        if str(name).lower() in {a.lower() for a in prompt["aliases"]}:
            return prompt["id"]
    raise ValueError("unknown prompt id/selector %r" % name)


def _log_files(directory):
    files = []
    for path in sorted(Path(directory).iterdir()):
        if path.is_file() and path.suffix.lower() in (".log", ".txt"):
            if path.stem.lower().startswith("preflight"):
                continue
            files.append(path)
    return files


def resolve_dir_logs(directory, selected, explicit=None, assume_prompt=None):
    """Map prompt ids to saved bench log files in a directory."""
    if directory is None and explicit:
        directory = Path(explicit).parent
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError("log directory not found: %s" % directory)
    assume_id = _resolve_prompt_id(assume_prompt) if assume_prompt else None

    if explicit:
        path = Path(explicit)
        if not path.is_absolute():
            path = directory / path
        if not path.is_file():
            raise ValueError("log file not found: %s" % path)
        pid = assume_id or _prompt_filename_match(path)
        if not pid:
            pid = selected[0]["id"] if len(selected) == 1 else "systems_prose"
        return {pid: {"path": str(path), "rc": None}}

    files = _log_files(directory)
    if not files:
        raise ValueError("no .log/.txt files found in %s" % directory)

    mapping = {}
    ambiguous = {}
    for prompt in selected:
        matches = []
        for path in files:
            if _prompt_filename_match(path) == prompt["id"]:
                matches.append(path)
        if len(matches) > 1:
            # Prefer exact prompt-id filenames if present.
            exact = [p for p in matches if prompt["id"] in p.stem.lower()]
            if len(exact) == 1:
                matches = exact
            else:
                ambiguous[prompt["id"]] = matches
                continue
        if matches:
            mapping[prompt["id"]] = {"path": str(matches[0]), "rc": None}
    if ambiguous:
        detail = "; ".join("%s -> %s" % (pid, [p.name for p in paths]) for pid, paths in ambiguous.items())
        raise ValueError("ambiguous log match in %s (%s); use explicit --*-log" % (directory, detail))
    if not mapping:
        if len(files) == 1:
            pid = assume_id or (selected[0]["id"] if len(selected) == 1 else "systems_prose")
            mapping[pid] = {"path": str(files[0]), "rc": None}
        else:
            raise ValueError(
                "no prompt-named logs matched in %s (found %s); name logs like "
                "1_systems_prose.log or pass --baseline-log/--candidate-log"
                % (directory, ", ".join(p.name for p in files[:8]))
            )
    return mapping


def _substitute_command(template, prompt, log_path):
    command = template
    placeholder_used = False
    replacements = {
        "{prompt}": shlex.quote(prompt["prompt"]),
        "{prompt_id}": prompt["id"],
        "{index}": str(prompt["index"]),
        "{out}": shlex.quote(str(log_path)),
    }
    for token, value in replacements.items():
        if token in command:
            command = command.replace(token, value)
            if token in ("{prompt}", "{prompt_id}", "{index}"):
                placeholder_used = True
    if not placeholder_used:
        command = command + " --prompt " + shlex.quote(prompt["prompt"])
    return command


def run_prompt_commands(template, selected, out_dir, timeout):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for prompt in selected:
        log_path = out_dir / ("%d_%s.log" % (prompt["index"], prompt["id"]))
        command = _substitute_command(template, prompt, log_path)
        rc = None
        stderr = ""
        stdout = ""
        try:
            proc = subprocess.run(
                command, shell=True, capture_output=True, text=True, timeout=timeout
            )
            rc = proc.returncode
            stderr = proc.stderr or ""
            stdout = proc.stdout or ""
        except subprocess.TimeoutExpired as exc:
            rc = 124
            stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else (exc.stderr or b"").decode("utf-8", "replace")
            stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", "replace")
            stderr += "\n[quality_eval] timeout after %.1f s\n" % timeout
        except OSError as exc:
            rc = 127
            stderr = "[quality_eval] command failed to start: %s\n" % exc
        combined = stderr
        if combined and not combined.endswith("\n"):
            combined += "\n"
        combined += stdout
        if combined and not combined.endswith("\n"):
            combined += "\n"
        if rc not in (0, None):
            combined += "[quality_eval] command exited rc=%s\n" % rc
        log_path.write_text(combined, encoding="utf-8")
        results[prompt["id"]] = {"path": str(log_path), "rc": rc}
    return results


# --------------------------------------------------------------------------- CLI
def build_parser():
    parser = argparse.ArgumentParser(
        description="DS4.1 <= 5% quality floor harness (offline logs or live --run-cmd).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--prompts", nargs="?", const="all", default="all",
        help="built-in suite selector: all (default) or comma list of 1..6 / prompt ids / aliases",
    )
    parser.add_argument("--baseline-dir", type=Path, help="directory of saved baseline bench logs")
    parser.add_argument("--candidate-dir", type=Path, help="directory of saved candidate bench logs")
    parser.add_argument("--baseline-log", help="specific baseline log filename/path (offline convenience)")
    parser.add_argument("--candidate-log", help="specific candidate log filename/path (offline convenience)")
    parser.add_argument("--run-cmd", help="live candidate command template (uses {prompt})")
    parser.add_argument("--baseline-cmd", help="live baseline command template (uses {prompt})")
    parser.add_argument("--out-dir", type=Path, help="directory for live logs (default: timestamped under cwd)")
    parser.add_argument("--json-out", type=Path, help="optional JSON report output path")
    parser.add_argument("--assume-prompt", help="force prompt id for a single explicit log pair")
    parser.add_argument("--timeout", type=float, default=300.0, help="per-command timeout in live mode (seconds)")
    parser.add_argument(
        "--threshold", type=float, default=DEFAULT_THRESHOLD,
        help="quality retention floor percentage (default 95.0)",
    )
    return parser


def load_mapping(mapping):
    loaded = {}
    for prompt_id, meta in mapping.items():
        parsed = parse_bench_log(meta["path"])
        parsed["rc"] = meta.get("rc")
        loaded[prompt_id] = parsed
    return loaded


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not (0.0 < args.threshold <= 100.0):
        print("error: --threshold must be in (0, 100]", file=sys.stderr)
        return 2
    try:
        selected = select_prompts(args.prompts)
    except ValueError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2

    live = bool(args.run_cmd or args.baseline_cmd)
    try:
        if live:
            if not args.run_cmd:
                raise ValueError("--run-cmd is required in live mode")
            if args.out_dir:
                out_dir = args.out_dir
            else:
                out_dir = Path("ds41_quality_runs_%s" % time.strftime("%Y%m%d-%H%M%S"))
            if args.baseline_cmd:
                base_map = run_prompt_commands(
                    args.baseline_cmd, selected, out_dir / "baseline", args.timeout
                )
            elif args.baseline_dir or args.baseline_log:
                base_map = resolve_dir_logs(
                    args.baseline_dir, selected, args.baseline_log, args.assume_prompt
                )
            else:
                raise ValueError("live mode needs --baseline-dir/--baseline-log or --baseline-cmd")
            cand_map = run_prompt_commands(
                args.run_cmd, selected, out_dir / "candidate", args.timeout
            )
        else:
            if not (args.baseline_dir or args.baseline_log):
                raise ValueError("offline mode needs --baseline-dir (or --baseline-log)")
            if not (args.candidate_dir or args.candidate_log):
                raise ValueError("offline mode needs --candidate-dir (or --candidate-log)")
            base_map = resolve_dir_logs(
                args.baseline_dir, selected, args.baseline_log, args.assume_prompt
            )
            cand_map = resolve_dir_logs(
                args.candidate_dir, selected, args.candidate_log, args.assume_prompt
            )
        base_logs = load_mapping(base_map)
        cand_logs = load_mapping(cand_map)
    except (ValueError, OSError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2

    common_ids = [p["id"] for p in selected if p["id"] in base_logs and p["id"] in cand_logs]
    skipped = [p["id"] for p in selected if p["id"] not in common_ids]
    if not common_ids:
        print(
            "error: no common prompt logs between baseline and candidate "
            "(baseline=%s, candidate=%s); check log names or use --assume-prompt"
            % (sorted(base_logs), sorted(cand_logs)),
            file=sys.stderr,
        )
        return 2

    rows = []
    for prompt in PROMPTS:
        if prompt["id"] not in common_ids:
            continue
        rows.append(evaluate_pair(prompt, base_logs[prompt["id"]], cand_logs[prompt["id"]], args.threshold))

    aggregate = aggregate_rows(rows, args.threshold, skipped)
    report = {
        "schema": SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "mode": "live" if live else "offline",
        "prompts": rows,
        "aggregate": aggregate,
    }
    markdown = format_markdown(report)
    print(markdown)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if aggregate["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
