"""Replay Nano-Vibe's exact SSE payloads through Mistral Vibe's installed adapter.

Run this module with Vibe's own runtime:
  $HOME/.local/share/uv/tools/mistral-vibe/bin/python -B -m unittest \
    discover -s tests -p 'test_vibe_stream.py' -v
Other Python runtimes report a module skip rather than pretending to check Vibe.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

try:
    from mistralai_vibe_local_harness.vibe.adapters.generic._openai_chat import OpenAIAdapter
    from mistralai_vibe_local_harness.vibe.adapters.generic._provider import ProviderView
except ImportError as error:
    raise unittest.SkipTest(f"run with Mistral Vibe's uv Python runtime: {error}")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from m5n_tok import Tekken
from nano_vibe import stream_chunks
from v15_protocol import message_v15

TOK = Tekken("/srv/dev-bulk/builds/m5n/engine/work/tekken.json")
S = TOK.special


def output(*parts):
    ids = []
    for part in parts:
        if isinstance(part, str):
            ids.extend(TOK.encode(part))
        else:
            ids.append(part)
    return ids


def replay(msg, finish):
    base = {"id": "nano-42", "model": "mistral-5-nano", "created": 0}
    usage = {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
    adapter = OpenAIAdapter()
    provider = ProviderView(name="nano-vibe", api_base="http://127.0.0.1:8137/v1")
    accumulated = None
    for payload in stream_chunks(base, msg, finish, usage):
        # Match the JSON types that arrive after SSE framing and decoding.
        data = json.loads(json.dumps(payload))
        chunk = adapter.parse_response(data, provider)
        accumulated = chunk if accumulated is None else accumulated + chunk
    return accumulated


class VibeStreamingAdapterTest(unittest.TestCase):
    def test_parallel_tool_calls_accumulate_without_missing_indices_or_duplicate_args(self):
        ids = output(
            S["[THINK]"], "need tools", S["[/THINK]"], "Let me look. ",
            S["[TOOL_CALLS]"], "a", S["[ARGS]"], '{"x": 1}',
            S["[TOOL_CALLS]"], "b", S["[ARGS]"], '{"y": {"z": [1, 2]}}',
            " done", TOK.eos,
        )
        msg, finish = message_v15(TOK, ids, 42, ["a", "b"], True)
        accumulated = replay(msg, finish)
        self.assertIsNotNone(accumulated)
        self.assertEqual(accumulated.stop.reason, "tool_calls")
        calls = accumulated.message.tool_calls or []
        self.assertEqual([call.index for call in calls], [0, 1])
        self.assertEqual([call.function.name for call in calls], ["a", "b"])
        self.assertEqual(
            [call.function.arguments for call in calls],
            ['{"x": 1}', '{"y": {"z": [1, 2]}}'],
        )
        self.assertEqual(accumulated.message.content, "Let me look.  done")
        self.assertEqual(accumulated.message.reasoning_content, "need tools")

    def test_plain_native_reply_accumulates_once(self):
        ids = output(S["[THINK]"], "think", S["[/THINK]"], "Final.", TOK.eos)
        msg, finish = message_v15(TOK, ids, 42, ["a"], True)
        accumulated = replay(msg, finish)
        self.assertIsNotNone(accumulated)
        self.assertEqual(accumulated.stop.reason, "stop")
        self.assertEqual(accumulated.message.content, "Final.")
        self.assertEqual(accumulated.message.reasoning_content, "think")
        self.assertFalse(accumulated.message.tool_calls)


if __name__ == "__main__":
    unittest.main(verbosity=2)
