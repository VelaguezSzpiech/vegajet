#!/usr/bin/env python3
"""Offline protocol and legacy-regression tests; no GPU or model server needed."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from m5n_tok import Tekken
from nano_vibe import request_effort
from v15_protocol import encode_v15, is_v15_request, message_v15, normalize_tools

DATA = ROOT / "tests" / "data"
TOKENIZER = "/srv/dev-bulk/builds/m5n/engine/work/tekken.json"
PRODUCTION = Path("/srv/dev-bulk/builds/m5n/fast/production/nano.py")
TOK = Tekken(TOKENIZER)
S = TOK.special
IMAGE_CASES = {"user_image_then_user", "user_image_text_text", "user_then_image_user"}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def render(case):
    return encode_v15(
        TOK,
        case["messages"],
        tools=case.get("tools"),
        effort=case.get("effort", "high"),
        response_format=case.get("response_format"),
        continue_final=case.get("continue_final", False),
    )


def output(*parts):
    ids = []
    for part in parts:
        if isinstance(part, str):
            ids.extend(TOK.encode(part))
        else:
            ids.append(part)
    return ids


class GoldenRenderTest(unittest.TestCase):
    def test_mistral_common_golden_files(self):
        # Image cases are checked separately below: this Vibe profile declares
        # supports_images=false and must never pretend to send image embeddings.
        checked = 0
        for filename in ("mistral_common_render.json", "mistral_common_render2.json", "mistral_common_render3.json"):
            cases = json.loads((DATA / filename).read_text())
            for name, case in cases.items():
                if name in IMAGE_CASES:
                    continue
                with self.subTest(file=filename, case=name):
                    if case.get("error"):
                        with self.assertRaises(ValueError):
                            render(case)
                        continue
                    ids = render(case)
                    self.assertEqual(TOK.decode(ids), case["text"])
                    if "tokens" in case:
                        self.assertEqual(ids, case["tokens"])
                    checked += 1
        self.assertEqual(checked, 39)

    def test_image_golden_cases_are_explicitly_rejected(self):
        checked = 0
        for filename in ("mistral_common_render.json", "mistral_common_render2.json", "mistral_common_render3.json"):
            cases = json.loads((DATA / filename).read_text())
            for name in IMAGE_CASES:
                if name not in cases:
                    continue
                with self.subTest(file=filename, case=name):
                    with self.assertRaisesRegex(ValueError, "text-only"):
                        render(cases[name])
                    checked += 1
        self.assertEqual(checked, 3)

    def test_reasoning_off_omits_settings_and_closes_empty_think(self):
        ids = encode_v15(TOK, [{"role": "user", "content": "Hi"}], effort="off")
        self.assertEqual(TOK.decode(ids), "<s>[INST]Hi[/INST][THINK][/THINK]")

    def test_tool_argument_golden_files(self):
        cases = json.loads((DATA / "mistral_common_tool_args.json").read_text())
        for name, case in cases.items():
            with self.subTest(case=name):
                messages = [
                    {"role": "user", "content": "go"},
                    {"role": "assistant", "content": "", "tool_calls": [{
                        "id": "abc", "type": "function",
                        "function": {"name": "f", "arguments": case["arguments"]},
                    }]},
                    {"role": "tool", "tool_call_id": "abc", "name": "f", "content": "r"},
                ]
                text = TOK.decode(encode_v15(TOK, messages, effort="high"))
                self.assertTrue(text.endswith(case["tail"]), (name, text, case["tail"]))

    def test_non_finite_history_arguments_are_rejected(self):
        for raw in ('{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}', '{"x": 1e999}'):
            with self.subTest(arguments=raw):
                messages = [
                    {"role": "user", "content": "go"},
                    {"role": "assistant", "content": "", "tool_calls": [{
                        "id": "abc", "type": "function",
                        "function": {"name": "f", "arguments": raw},
                    }]},
                    {"role": "tool", "tool_call_id": "abc", "name": "f", "content": "r"},
                ]
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    encode_v15(TOK, messages, effort="high")

    def test_tool_normalization_is_idempotent(self):
        tools = [{"type": "function", "function": {
            "parameters": {"type": "object", "properties": {}},
            "strict": True,
            "name": "ping",
        }}]
        once = normalize_tools(tools)
        self.assertEqual(normalize_tools(once), once)
        self.assertEqual(once[0]["function"]["description"], "")
        self.assertNotIn("strict", once[0]["function"])


class OutputParserTest(unittest.TestCase):
    def parse(self, ids, tools=("get_weather", "a", "b", "f", "known"), parallel=True):
        return message_v15(TOK, ids, 42, tools, parallel)

    def test_reasoningthen_call(self):
        ids = output(S["[THINK]"], "need weather", S["[/THINK]"], S["[TOOL_CALLS]"],
                     "get_weather", S["[ARGS]"], '{"city": "Paris", "days": 3}', TOK.eos)
        message, finish = self.parse(ids)
        self.assertEqual(finish, "tool_calls")
        self.assertEqual(message["reasoning_content"], "need weather")
        self.assertEqual(message["content"], "")
        call = message["tool_calls"][0]
        self.assertEqual(call["index"], 0)
        self.assertEqual(call["function"]["name"], "get_weather")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"city": "Paris", "days": 3})

    def test_parallel_calls_and_surrounding_content(self):
        ids = output("Let me look. ", S["[TOOL_CALLS]"], "a", S["[ARGS]"], '{"x": 1}',
                     S["[TOOL_CALLS]"], "b", S["[ARGS]"], '{"y": {"z": [1, 2]}}', " done", TOK.eos)
        message, finish = self.parse(ids)
        self.assertEqual(finish, "tool_calls")
        self.assertEqual([call["function"]["name"] for call in message["tool_calls"]], ["a", "b"])
        self.assertEqual([call["index"] for call in message["tool_calls"]], [0, 1])
        self.assertEqual(message["content"], "Let me look.  done")

    def test_marker_text_in_reasoning_is_not_a_call(self):
        ids = output(S["[THINK]"], "I could write [TOOL_CALLS]f[ARGS]{\"a\": 1} but no",
                     S["[/THINK]"], "Final.", TOK.eos)
        message, finish = self.parse(ids)
        self.assertEqual(finish, "stop")
        self.assertNotIn("tool_calls", message)
        self.assertIn("[TOOL_CALLS]", message["reasoning_content"])
        self.assertEqual(message["content"], "Final.")

    def test_marker_text_inside_json_string_is_preserved(self):
        raw = '{"code": "print(\\"[TOOL_CALLS]x[ARGS]{}\\")", "b": "}"}'
        ids = output(S["[TOOL_CALLS]"], "f", S["[ARGS]"], raw, TOK.eos)
        message, finish = self.parse(ids)
        self.assertEqual(finish, "tool_calls")
        self.assertEqual(json.loads(message["tool_calls"][0]["function"]["arguments"]), json.loads(raw))

    def test_incomplete_or_invalid_call_never_executes(self):
        for label, ids, expected in (
            ("truncated string", output(S["[TOOL_CALLS]"], "f", S["[ARGS]"], '{"a": "par'), "length"),
            ("unterminated string at EOS", output(S["[TOOL_CALLS]"], "f", S["[ARGS]"], '{"a": "par', TOK.eos), "stop"),
            ("not JSON", output(S["[TOOL_CALLS]"], "f", S["[ARGS]"], "not json", TOK.eos), "stop"),
            ("empty object but truncated", output(S["[TOOL_CALLS]"], "f", S["[ARGS]"], "{}"), "length"),
            ("no arguments and truncated", output(S["[TOOL_CALLS]"], "f", S["[ARGS]"]), "length"),
            ("no arguments at EOS", output(S["[TOOL_CALLS]"], "f", S["[ARGS]"], TOK.eos), "stop"),
        ):
            with self.subTest(case=label):
                message, finish = self.parse(ids)
                self.assertEqual(finish, expected)
                self.assertNotIn("tool_calls", message)
                self.assertIn("[TOOL_CALLS]", message["content"])

    def test_non_finite_call_arguments_never_execute(self):
        for raw in ('{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}', '{"x": 1e999}'):
            with self.subTest(arguments=raw):
                ids = output(S["[TOOL_CALLS]"], "f", S["[ARGS]"], raw, TOK.eos)
                message, finish = self.parse(ids)
                self.assertEqual(finish, "stop")
                self.assertNotIn("tool_calls", message)
                self.assertIn("[TOOL_CALLS]", message["content"])

    def test_valid_empty_object_is_executable_only_at_eos(self):
        ids = output(S["[TOOL_CALLS]"], "f", S["[ARGS]"], "{}", TOK.eos)
        message, finish = self.parse(ids)
        self.assertEqual(finish, "tool_calls")
        self.assertEqual(message["tool_calls"][0]["function"]["arguments"], "{}")

    def test_unknown_tool_never_executes(self):
        ids = output(S["[TOOL_CALLS]"], "missing", S["[ARGS]"], "{}", TOK.eos)
        message, finish = self.parse(ids, tools=("known",))
        self.assertEqual(finish, "stop")
        self.assertNotIn("tool_calls", message)

    def test_mixed_valid_and_unknown_calls_are_atomic(self):
        standard = output(S["[TOOL_CALLS]"], "known", S["[ARGS]"], '{"x": 1}',
                          S["[TOOL_CALLS]"], "missing", S["[ARGS]"], "{}", TOK.eos)
        raw = '[{"name": "known", "arguments": {"x": 1}}, {"name": "missing", "arguments": {}}]'
        array = output(S["[TOOL_CALLS]"], raw, TOK.eos)
        for label, ids in (("standard", standard), ("array", array)):
            with self.subTest(form=label):
                message, finish = self.parse(ids, tools=("known",))
                self.assertEqual(finish, "stop")
                self.assertNotIn("tool_calls", message)
                self.assertIn("known", message["content"])
                self.assertIn("missing", message["content"])

    def test_call_ids_are_used_and_made_unique(self):
        ids = output(S["[TOOL_CALLS]"], "a", S["[CALL_ID]"], "same", S["[ARGS]"], "{}",
                     S["[TOOL_CALLS]"], "b", S["[CALL_ID]"], "same", S["[ARGS]"], "{}", TOK.eos)
        message, _ = self.parse(ids)
        self.assertEqual([call["id"] for call in message["tool_calls"]], ["same", "same-2"])

    def test_array_compatibility_form(self):
        raw = '[{"name": "a", "arguments": {"p": 1}}, {"name": "b", "arguments": "{\\"q\\": 2}"}]'
        ids = output(S["[TOOL_CALLS]"], raw, TOK.eos)
        message, finish = self.parse(ids)
        self.assertEqual(finish, "tool_calls")
        self.assertEqual([call["function"]["name"] for call in message["tool_calls"]], ["a", "b"])
        self.assertEqual([call["index"] for call in message["tool_calls"]], [0, 1])
        self.assertEqual(json.loads(message["tool_calls"][1]["function"]["arguments"]), {"q": 2})

    def test_parallel_false_emits_only_the_first_call(self):
        ids = output(S["[TOOL_CALLS]"], "a", S["[ARGS]"], "{}",
                     S["[TOOL_CALLS]"], "b", S["[ARGS]"], "{}", TOK.eos)
        message, _ = self.parse(ids, parallel=False)
        self.assertEqual(len(message["tool_calls"]), 1)
        self.assertEqual(message["tool_calls"][0]["function"]["name"], "a")


class RequestAndLegacyTest(unittest.TestCase):
    def test_request_classification_requires_header_opt_in(self):
        plain = {"messages": [{"role": "user", "content": "hi"}]}
        native_cases = (
            {**plain, "tools": [{"type": "function"}]},
            {**plain, "response_format": {"type": "json_object"}},
            {"messages": [{"role": "tool", "content": "r"}]},
            {"messages": [{"role": "assistant", "content": "", "tool_calls": [{"id": "x"}]}]},
        )
        self.assertFalse(is_v15_request(plain, native=True))
        for query in native_cases:
            with self.subTest(query=query):
                self.assertFalse(is_v15_request(query))
                self.assertTrue(is_v15_request(query, native=True))

    def test_swarm_effort_default_and_explicit_override(self):
        self.assertEqual(request_effort({}, swarm=True), "low")
        self.assertEqual(request_effort({}, swarm=False), "high")
        self.assertEqual(request_effort({"reasoning_effort": "high"}, swarm=True), "high")

    def test_legacy_functions_match_production(self):
        production = load_module("nano_production_baseline", PRODUCTION)
        candidate = load_module("nano_vibe_candidate", ROOT / "nano_vibe.py")
        messages = [
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "Again"},
        ]
        for effort in ("low", "high", "max"):
            self.assertEqual(production.encode(TOK, messages, effort), candidate.encode(TOK, messages, effort))
        ids = output(S["[THINK]"], "think", S["[/THINK]"], "answer", TOK.eos)
        self.assertEqual(production.message(TOK, ids), candidate.message(TOK, ids))
        self.assertEqual(production.answer_parts(TOK, ids), candidate.answer_parts(TOK, ids))


if __name__ == "__main__":
    unittest.main(verbosity=2)
