# SPDX-License-Identifier: AGPL-3.0-only
"""Built-in, deterministic sample items for the six vj-eval tasks.

No dataset is downloaded.  The corpora below are small generators and fixed
lists so that every run at a given seed sees exactly the same items.  The
production suite (~300 items per task) is a separate, larger corpus with the
same item schema; these samples exist to exercise the harness and to keep
CPU-only CI meaningful.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass

TASKS = (
    "arithmetic",
    "multiple_choice",
    "code_completion",
    "instruction_following",
    "long_context_retrieval",
    "tool_call_json",
)

BUILD_SEED = 20261201


@dataclass(frozen=True)
class Item:
    task: str
    id: str
    prompt: str
    answer: object
    grader: str

    def public(self):
        return {"id": self.id, "task": self.task, "prompt": self.prompt, "grader": self.grader}


# --------------------------------------------------------------------------- graders
def _strip_wrappers(text):
    text = text.strip()
    if text.startswith("```"):
        if "\n" not in text and text.endswith("```") and len(text) >= 6:
            text = text[3:-3].strip()
        else:
            lines = text.splitlines()
            if lines:
                lines = lines[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            text = "\n".join(lines).strip()
    for left, right in (("`", "`"), ('"', '"'), ("'", "'"), ("“", "”")):
        if len(text) >= 2 and text.startswith(left) and text.endswith(right):
            text = text[1:-1].strip()
    return text


def _norm_exact(text):
    text = _strip_wrappers(text)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.rstrip(".")
    return text.lower()


def _norm_code(text):
    text = _strip_wrappers(text)
    text = text.replace("'", '"')
    text = re.sub(r"\s+", "", text)
    return text.lower()


_NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")


def grade(item, output):
    """Return True when ``output`` satisfies the item's grader."""
    if output is None:
        return False
    if item.grader == "numeric":
        numbers = _NUMBER.findall(str(output))
        if not numbers:
            return False
        try:
            return abs(float(numbers[-1]) - float(item.answer)) < 1e-9
        except ValueError:
            return False
    if item.grader == "choice":
        match = re.search(r"\b([A-D])\b", str(output), re.IGNORECASE)
        return bool(match) and match.group(1).upper() == str(item.answer).upper()
    if item.grader == "exact":
        return _norm_exact(str(output)) == _norm_exact(str(item.answer))
    if item.grader == "code":
        return _norm_code(str(output)) == _norm_code(str(item.answer))
    if item.grader == "tool_json":
        text = _strip_wrappers(str(output))
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return False
        try:
            value = json.loads(text[start : end + 1])
        except ValueError:
            return False
        expected = item.answer
        return (
            isinstance(value, dict)
            and value.get("name") == expected["name"]
            and value.get("arguments") == expected["arguments"]
        )
    raise ValueError("unknown grader: %s" % item.grader)


# --------------------------------------------------------------------------- item builders
def _arith(rng, count=30):
    items = []
    ops = ("+", "-", "*")
    for i in range(count):
        a, b = rng.randint(2, 99), rng.randint(2, 99)
        op = rng.choice(ops)
        answer = {"+": a + b, "-": a - b, "*": a * b}[op]
        prompt = "What is %d %s %d? Reply with the number only." % (a, op, b)
        items.append(Item("arithmetic", "arithmetic-%03d" % i, prompt, answer, "numeric"))
    return items


def _multiple_choice(rng, count=20):
    items = []
    ops = ("+", "-", "*")
    deltas = (-13, -7, -3, -2, -1, 1, 2, 3, 7, 13)
    for i in range(count):
        a, b = rng.randint(3, 40), rng.randint(2, 20)
        op = rng.choice(ops)
        answer = {"+": a + b, "-": a - b, "*": a * b}[op]
        values = [answer]
        while len(values) < 4:
            candidate = answer + rng.choice(deltas)
            if candidate not in values:
                values.append(candidate)
        rng.shuffle(values)
        letter = "ABCD"[values.index(answer)]
        options = "\n".join("%s) %d" % ("ABCD"[j], v) for j, v in enumerate(values))
        prompt = "What is %d %s %d?\n%s\nAnswer with the letter only." % (a, op, b, options)
        items.append(Item("multiple_choice", "multiple_choice-%03d" % i, prompt, letter, "choice"))
    return items


_CODE_ITEMS = (
    ("def square(x): return ...  # return x squared", "x * x"),
    ("def is_even(n): return ...  # return a bool", "n % 2 == 0"),
    ("nums = [3, 1, 2]; nums.sort(); nums", "[1, 2, 3]"),
    ('",".join(["a", "b"])', "a,b"),
    ("len(set([1, 1, 2]))", "2"),
    ("[x * 2 for x in range(3)]", "[0, 2, 4]"),
    ("max([4, 9, 2])", "9"),
    ("sum(range(4))", "6"),
    ("{k: k + 1 for k in [1]}[1]", "2"),
    ('"abc"[::-1]', "cba"),
    ("bool([])", "False"),
    ("sorted({'b': 1, 'a': 2})", "['a', 'b']"),
    ("tuple([1, 2])", "(1, 2)"),
    ('"x" * 3', "xxx"),
    ("len('vega') + len('jet')", "7"),
)


def _code(count=None):
    rows = _CODE_ITEMS if count is None else _CODE_ITEMS[:count]
    items = []
    for i, (expr, answer) in enumerate(rows):
        prompt = "Evaluate this Python expression. Reply with the value only, no explanation:\n`%s`" % expr
        items.append(Item("code_completion", "code_completion-%03d" % i, prompt, answer, "code"))
    return items


_INSTRUCTION_WORDS = (
    "alpha",
    "bravo",
    "cobalt",
    "delta",
    "ember",
    "fjord",
    "gamma",
    "harbor",
    "indigo",
    "juniper",
    "kestrel",
    "lumen",
)

_INSTRUCTION_SPECIAL = (
    ("Reply with the integer seven in digits and nothing else.", "7"),
    ("Reply with the three letters a, b, c separated by commas and no spaces.", "a,b,c"),
    ("Reply with an empty JSON object and nothing else.", "{}"),
    ("Reply with the word VegaJet and nothing else.", "vegajet"),
    ("Reply with the number of days in a week in digits and nothing else.", "7"),
    ("Reply with the first three letters of the alphabet in lowercase and nothing else.", "abc"),
    ("Reply with the boolean value true in lowercase JSON and nothing else.", "true"),
    ("Reply with a single dash character and nothing else.", "-"),
)


def _instruction():
    items = []
    for i, word in enumerate(_INSTRUCTION_WORDS):
        prompt = "Reply with exactly the word %s and nothing else." % word
        items.append(Item("instruction_following", "instruction_following-%03d" % i, prompt, word, "exact"))
    offset = len(items)
    for j, (prompt, answer) in enumerate(_INSTRUCTION_SPECIAL):
        items.append(
            Item("instruction_following", "instruction_following-%03d" % (offset + j), prompt, answer, "exact")
        )
    return items


def _retrieval(rng, count=10):
    items = []
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    filler = "The regional archive records routine maintenance notes and shelf locations for the coming season. "
    for i in range(count):
        code = "VJ-" + "".join(rng.choice(alphabet) for _ in range(4))
        parts = [filler] * 60
        parts.insert(rng.randrange(5, 55), "The access code is %s. " % code)
        prompt = "".join(parts) + "\nQuestion: What is the access code? Reply with the code only."
        items.append(Item("long_context_retrieval", "long_context_retrieval-%03d" % i, prompt, code, "exact"))
    return items


_TOOL_CALLS = (
    ("get_weather", {"city": "Paris", "unit": "celsius"}),
    ("get_weather", {"city": "Tokyo", "unit": "fahrenheit"}),
    ("get_weather", {"city": "Lima", "unit": "celsius"}),
    ("search_docs", {"query": "expert pruning", "limit": 5}),
    ("search_docs", {"query": "quantization", "limit": 10}),
    ("search_docs", {"query": "router stats", "limit": 3}),
    ("create_event", {"title": "nightly eval", "hour": 22}),
    ("create_event", {"title": "screening run", "hour": 9}),
    ("create_event", {"title": "merge train", "hour": 16}),
    ("convert_currency", {"amount": 100, "from_currency": "USD", "to_currency": "EUR"}),
    ("convert_currency", {"amount": 25, "from_currency": "GBP", "to_currency": "USD"}),
    ("convert_currency", {"amount": 500, "from_currency": "JPY", "to_currency": "CHF"}),
    ("read_file", {"path": "README.md", "lines": 20}),
    ("read_file", {"path": "docs/api/openapi.yaml", "lines": 50}),
    ("run_tests", {"suite": "cpu", "verbose": True}),
)


def _tool_calls():
    items = []
    for i, (name, arguments) in enumerate(_TOOL_CALLS):
        shown = ", ".join("%s=%s" % (k, json.dumps(v)) for k, v in arguments.items())
        prompt = (
            'Return one JSON object for this tool call. No prose. Shape: '
            '{"name": "<tool>", "arguments": {<arguments>}}.\n'
            "Tool name: %s. Arguments: %s." % (name, shown)
        )
        answer = {"name": name, "arguments": arguments}
        items.append(Item("tool_call_json", "tool_call_json-%03d" % i, prompt, answer, "tool_json"))
    return items


def build_items(seed=BUILD_SEED):
    """Return the built-in item list in a stable order."""
    rng = random.Random(seed)
    items = []
    items.extend(_arith(rng))
    items.extend(_multiple_choice(rng))
    items.extend(_code())
    items.extend(_instruction())
    items.extend(_retrieval(rng))
    items.extend(_tool_calls())
    return items


def select_items(screen=None, tasks=None, seed=BUILD_SEED):
    """Select items, optionally stratified down to ``screen`` total items.

    Screening mode is deterministic: tasks are visited round-robin and the
    first items of each task are taken, so a 100-item screen always covers all
    six tasks and never depends on request latency or a random shuffle.
    """
    items = build_items(seed)
    if tasks:
        wanted = set(tasks)
        unknown = wanted - set(TASKS)
        if unknown:
            raise ValueError("unknown task(s): %s" % ", ".join(sorted(unknown)))
        items = [item for item in items if item.task in wanted]
    if screen is None:
        return items
    if screen < 1:
        raise ValueError("screen must be >= 1")
    grouped = {task: [] for task in TASKS}
    for item in items:
        grouped[item.task].append(item)
    selected = []
    while len(selected) < min(screen, len(items)):
        progressed = False
        for task in TASKS:
            if grouped[task] and len(selected) < screen:
                selected.append(grouped[task].pop(0))
                progressed = True
        if not progressed:
            break
    return selected
